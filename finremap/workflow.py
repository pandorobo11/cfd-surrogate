"""全遊動翼単体の「格子生成 → SU2 解析 → 表面 Cp（と摩擦係数 Cf）の補間と比較」を、設定 JSON 1 つから行う。

解析は Euler が既定。設定の flow.reynolds を与えると、層流の Navier-Stokes（断熱壁）になり、Cf も補間する。

  python -m finremap.workflow prepare <設定.json>      実行フォルダと各ケースの設定を作る（計算はしない）
  python -m finremap.workflow mesh <実行フォルダ>       格子を生成する（gmsh が必要）
  python -m finremap.workflow submit <実行フォルダ>     PBS に投入する（--backend local でその計算機で順に実行）
  python -m finremap.workflow status <実行フォルダ>     進み具合
  python -m finremap.workflow analyze <実行フォルダ>    surface_flow.vtu を読み、舵角を戻して補間・比較する

prepare の後は、実行フォルダの中の写し（<実行フォルダ>/scripts）を使う:
  PYTHONPATH=<実行フォルダ>/scripts python -m finremap.workflow submit <実行フォルダ>

SU2 は、execution.container.image があれば podman のイメージの中で、null ならホストで動かす。
1 ケース = 1 ジョブ。全ケースの後に analyze のジョブが走る。始まったケースは自動では再実行しない。
"""
import argparse
import copy
import csv
import hashlib
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODULES = ["__init__.py", "workflow.py", "mesh.py", "prism.py", "structured.py", "vtu.py", "remap.py", "analysis.py",
           "parts.py"]

DEFAULTS = dict(
    output_root="runs",
    geometry=dict(root_chord=1.0, tip_chord=0.5, span=0.8, tip_le_x=0.35, thickness_ratio=0.06,
                  edge_radius_ratio=0.005, edge_zone=0.03, hinge_x=0.45, trailing_edge="round"),
    domain=dict(x=[-2.0, 5.0], y_max=3.0, z=[-3.0, 3.0], h_far=0.5),
    flow=dict(mach=2.0, pressure=101325.0, temperature=288.15, reynolds=None),
    meshes=dict(threads=1, reference=dict(h_fin=0.012, h_edge=0.001, algo2d=6), deflections=[], boundary_layer=None,
                element="tet", rotated_reference=False),
    solver=dict(iter=3000, limiter_iter=400, residual_target=-8.0, cfl=[5.0, 50.0], volume_output=False, plateau=None,
                flux="ROE", output_freq=None),
    execution=dict(backend="pbs", ranks=8, su2_cfd="SU2_CFD", mpirun=["mpirun", "-np", "{ranks}"], python="python3",
                   setup=[], case_time_limit_s=None, campaign_time_limit_s=None, local_exclusive=True,
                   container=dict(engine="podman", image=None, options=[]),
                   pbs=dict(qsub="qsub", queue=None, resources=["select=1:ncpus=8:mpiprocs=8"], job_prefix="fin",
                            extra_directives=[], analysis_queue=None, analysis_resources=["select=1:ncpus=1"])),
    analysis=dict(quad_split="center"),  # 補間で元格子の四角形を三角形に分ける方法（analysis.QUAD_SPLITS）
)

# meshes.element="structured"（翼端なしの構造格子、structured.py）では、格子と計算領域の既定値をこれに替える
STRUCTURED_REFERENCE = dict(n_around=384, n_normal=81, n_span=65, wall_spacing=5e-4, normal_blend=0.5, tangent_scale=0.75)
STRUCTURED_DOMAIN = dict(radius=3.0, center_x=0.5)

# プリズム層の既定値（prism.py の説明を参照）。meshes.boundary_layer に dict を書くと、この値に上書きして使う
BL_DEFAULTS = dict(layers=15, ratio=1.2, thickness_coeff=7.0, t_min=0.003, t_te=0.005, te_zone=0.2,
                   root_blend=0.15, smooth_iter=30)


# solver.flux に書ける流れの流束。AUSM 系（SLAU2、AUSMPLUSUP2）は陰解法のヤコビアンを正確なものにする
# （SU2 の既定の近似ヤコビアンでは、AUSM 系への切り替えで非物理点が出ることがある）
FLUXES = ("ROE", "SLAU2", "AUSMPLUSUP2", "HLLC")
QUAD_SPLITS = ("center", "diag02", "diag13", "short")  # analysis.QUAD_SPLITS と同じ（ここでは numpy を読まない）
AUSM_FAMILY = ("SLAU2", "AUSMPLUSUP2")


class Cancelled(Exception):
    pass


def _cancel(signum, frame):
    raise Cancelled(signum)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def dump(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n")
    tmp.replace(path)


def load(path):
    return json.loads(Path(path).read_text())


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def merge(base, extra, where=""):
    out = dict(base)
    for k, v in extra.items():
        require(k in base or where == "", f"設定に未知の項目がある: {where}{k}")
        out[k] = merge(base[k], v, f"{where}{k}.") if isinstance(base.get(k), dict) and isinstance(v, dict) else v
    return out


def deg_tag(deg):
    return f"{deg:02.0f}" if float(deg).is_integer() else f"{deg:04.1f}".replace(".", "p")


# ----------------------------------------------------------------------------- prepare

GAMMA, GAS_CONSTANT = 1.4, 287.058


def laminar_viscosity(flow, length):
    """レイノルズ数 flow["reynolds"]（基準長 length）になる一定の粘性係数 [Pa s]。一様流の圧力と温度は変えない。"""
    density = flow["pressure"] / (GAS_CONSTANT * flow["temperature"])
    velocity = flow["mach"] * (GAMMA * GAS_CONSTANT * flow["temperature"]) ** 0.5
    return density * velocity * length / flow["reynolds"]


def physics_text(plan):
    """ソルバーの種類と翼面の境界条件。flow.reynolds がなければ Euler、あれば層流の Navier-Stokes（断熱壁）。"""
    flow, geo = plan["flow"], plan["geometry"]
    if flow.get("reynolds") is None:
        return "SOLVER= EULER\nMARKER_EULER= ( fin )"
    # 粘性係数を一定にして、一様流の圧力・温度（残差の大きさ）を Euler の計算と同じに保つ
    return f"""SOLVER= NAVIER_STOKES
KIND_TURB_MODEL= NONE
INIT_OPTION= TD_CONDITIONS
REYNOLDS_NUMBER= {flow['reynolds']}
REYNOLDS_LENGTH= {geo['root_chord']}
VISCOSITY_MODEL= CONSTANT_VISCOSITY
MU_CONSTANT= {laminar_viscosity(flow, geo['root_chord']):.9e}
CONDUCTIVITY_MODEL= CONSTANT_PRANDTL
PRANDTL_LAM= 0.72
MARKER_HEATFLUX= ( fin, 0.0 )
WRT_FORCES_BREAKDOWN= YES
BREAKDOWN_FILENAME= forces_breakdown.dat"""


def cfg_text(plan, aoa):
    flow, sol, geo = plan["flow"], plan["solver"], plan["geometry"]
    tipless = plan["meshes"]["ref"].get("element") == "structured"
    mount = (f"翼端なし（y=0 と y={geo['span']} の両方が対称面）" if tipless else "翼は対称面 (y=0) に取り付け")
    area = 0.5 * (geo["root_chord"] + geo["tip_chord"]) * geo["span"]
    files = "( RESTART, SURFACE_PARAVIEW" + (", PARAVIEW )" if sol["volume_output"] else " )")
    flux = sol.get("flux", "ROE")
    freq = sol.get("output_freq") or sol["iter"]
    # 途中の出力（output_freq < iter）では、体積の出力だけ反復ごとに別の名前で残す（flow_<反復>.vtu）。
    # restart と surface_flow.vtu は上書きして、最後のものを解析に使う
    extra = (["USE_ACCURATE_FLUX_JACOBIANS= YES"] if flux in AUSM_FAMILY else []) + \
        (["WRT_VOLUME_OVERWRITE= NO"] if sol["volume_output"] and freq < sol["iter"] else [])
    fields = "COORDINATES, SOLUTION, PRIMITIVE" + (", RESIDUAL, LIMITER" if sol["volume_output"] else "")
    kind = "Euler" if flow.get("reynolds") is None else f"層流 Navier-Stokes（Re={flow['reynolds']:g}、断熱壁）"
    return f"""% 全遊動翼単体 {kind}。{mount}。舵軸は y 軸に平行で x={geo['hinge_x']}。
{physics_text(plan)}
MATH_PROBLEM= DIRECT
RESTART_SOL= NO
MACH_NUMBER= {flow['mach']}
AOA= {aoa}
SIDESLIP_ANGLE= 0.0
FREESTREAM_PRESSURE= {flow['pressure']}
FREESTREAM_TEMPERATURE= {flow['temperature']}
GAMMA_VALUE= {GAMMA}
GAS_CONSTANT= {GAS_CONSTANT}
REF_DIMENSIONALIZATION= DIMENSIONAL
REF_ORIGIN_MOMENT_X= {geo['hinge_x']}
REF_ORIGIN_MOMENT_Y= 0.0
REF_ORIGIN_MOMENT_Z= 0.0
REF_LENGTH= 1.0
REF_AREA= {area}
MARKER_SYM= ( sym )
MARKER_FAR= ( far )
MARKER_PLOTTING= ( fin )
MARKER_MONITORING= ( fin )
NUM_METHOD_GRAD= WEIGHTED_LEAST_SQUARES
CONV_NUM_METHOD_FLOW= {flux}
MUSCL_FLOW= YES
SLOPE_LIMITER_FLOW= VENKATAKRISHNAN
VENKAT_LIMITER_COEFF= 0.05
LIMITER_ITER= {sol['limiter_iter']}
{chr(10).join(extra) + chr(10) if extra else ''}TIME_DISCRE_FLOW= EULER_IMPLICIT
CFL_NUMBER= {sol['cfl'][0]}
CFL_ADAPT= YES
CFL_ADAPT_PARAM= ( 0.5, 1.2, {sol['cfl'][0]}, {sol['cfl'][1]} )
LINEAR_SOLVER= FGMRES
LINEAR_SOLVER_PREC= ILU
LINEAR_SOLVER_ERROR= 1E-4
LINEAR_SOLVER_ITER= 10
MGLEVEL= 0
ITER= {sol['iter']}
CONV_FIELD= RMS_DENSITY
CONV_RESIDUAL_MINVAL= {sol['residual_target']}
CONV_STARTITER= 10
MESH_FILENAME= mesh.su2
MESH_FORMAT= SU2
TABULAR_FORMAT= CSV
CONV_FILENAME= history
RESTART_FILENAME= restart_flow
VOLUME_FILENAME= flow
SURFACE_FILENAME= surface_flow
OUTPUT_WRT_FREQ= {freq}
OUTPUT_FILES= {files}
VOLUME_OUTPUT= ( {fields} )
HISTORY_OUTPUT= ( ITER, RMS_RES, AERO_COEFF, CFL_NUMBER, LINEAR_SOLVER, NONPHYSICAL_POINTS )
SCREEN_OUTPUT= ( INNER_ITER, RMS_DENSITY, LIFT, DRAG, MOMENT_Y, AVG_CFL )
SCREEN_WRT_FREQ_INNER= 50
"""


def container_record(c):
    """ジョブが使うイメージを ID で固定する。"""
    if not c["image"]:
        return None
    try:
        out = subprocess.run([c["engine"], "image", "inspect", "--format", "{{json .}}", c["image"]],
                             capture_output=True, text=True, timeout=120)
    except OSError as ex:
        raise ValueError(f"コンテナエンジン {c['engine']!r} が見つからない: {ex}")
    require(out.returncode == 0, f"イメージ {c['image']} が {c['engine']} に無い: {out.stderr.strip()}")
    info = json.loads(out.stdout.strip().splitlines()[0])
    info = info[0] if isinstance(info, list) else info
    ver = subprocess.run([c["engine"], "--version"], capture_output=True, text=True, timeout=60).stdout.strip()
    return dict(engine=c["engine"], engine_version=ver, image=c["image"], image_id=info["Id"],
                repo_tags=info.get("RepoTags"), options=c["options"])


def prepare(config_path, skip_image_check=False):
    config_path = Path(config_path).resolve()
    raw = load(config_path)
    base = copy.deepcopy(DEFAULTS)  # 下で cfg の中を書き換えるので、既定値を写す
    if raw.get("meshes", {}).get("element") == "structured":
        base["meshes"]["reference"] = dict(STRUCTURED_REFERENCE)
        base["domain"] = dict(STRUCTURED_DOMAIN)
    cfg = merge(base, raw)
    name = cfg.get("name", "")
    require(name and all(z.isalnum() or z in "-_." for z in name), "name は英数字と - _ . だけにする")
    require(cfg["meshes"]["deflections"], "meshes.deflections に舵角を 1 つ以上書く")
    re = cfg["flow"]["reynolds"]
    require(re is None or (isinstance(re, (int, float)) and re > 0), "flow.reynolds は正の数、または null（Euler）")
    bl = cfg["meshes"]["boundary_layer"]
    if bl is not None:
        require(isinstance(bl, dict), "meshes.boundary_layer は項目の dict、または null（四面体だけ）")
        require(re is not None, "meshes.boundary_layer は粘性計算（flow.reynolds あり）でだけ使える")
        bl = merge(BL_DEFAULTS, bl, "meshes.boundary_layer.")
    element = cfg["meshes"]["element"]
    require(element in ("tet", "hex", "structured"), "meshes.element は tet、hex、structured のどれか")
    if element == "structured":
        require(re is None, "meshes.element=structured は Euler（flow.reynolds は null）でだけ使える")
    require(cfg["geometry"]["trailing_edge"] in ("round", "sharp"), "geometry.trailing_edge は round か sharp")
    require(cfg["geometry"]["trailing_edge"] == "round" or element == "structured",
            "geometry.trailing_edge=sharp は meshes.element=structured でだけ使える")
    require(cfg["analysis"]["quad_split"] in QUAD_SPLITS, f"analysis.quad_split は {', '.join(QUAD_SPLITS)} のどれか")
    sol = cfg["solver"]
    require(sol["flux"] in FLUXES, f"solver.flux は {', '.join(FLUXES)} のどれか")
    require(isinstance(sol["limiter_iter"], int) and sol["limiter_iter"] >= 0,
            "solver.limiter_iter は 0 以上の整数（iter 以上にすると制限関数を固定しない）")
    of = sol["output_freq"]
    require(of is None or (isinstance(of, int) and 0 < of <= sol["iter"]), "solver.output_freq は 1〜iter の整数、または null")
    plateau = cfg["solver"].get("plateau")
    if plateau is not None:
        keys = {"window", "max_rel_drift", "max_nonphysical", "max_rms_rho"}
        require(isinstance(plateau, dict) and set(plateau) == keys, f"solver.plateau のキーは {sorted(keys)}")
        require(0 < plateau["window"] < cfg["solver"]["iter"], "solver.plateau.window は 0 より大きく iter より小さい")
    require(element == "tet" or bl is None, "meshes.element=hex とプリズム層（meshes.boundary_layer）は一緒に使えない")
    run = (config_path.parent / cfg["output_root"] / name).resolve()
    require(not run.exists(), f"{run} は既にある。上書きしない（name を変えるか、フォルダを移す）")

    meshes = {"ref": dict(delta_deg=0.0, **cfg["meshes"]["reference"])}
    cases, order, pairs = {}, [], []
    for d in cfg["meshes"]["deflections"]:
        tag = deg_tag(d["deg"])
        require(d["deg"] != 0 and f"d{tag}" not in meshes, f"舵角 {d['deg']} は使えない（0 または重複）")
        extra = {k: v for k, v in d.items() if k != "deg"}
        unknown = set(extra) - set(cfg["meshes"]["reference"])
        require(not unknown, f"meshes.deflections に未知の項目がある: {sorted(unknown)}")
        meshes[f"d{tag}"] = dict(delta_deg=float(d["deg"]), **{**cfg["meshes"]["reference"], **extra})
        src, ref = f"d{tag}-a00", f"ref-a{tag}"
        cases[ref] = dict(mesh="ref", aoa_deg=float(d["deg"]), delta_deg=0.0)
        cases[src] = dict(mesh=f"d{tag}", aoa_deg=0.0, delta_deg=float(d["deg"]))
        order += [ref, src]
        pairs.append(dict(source=src, reference=ref, delta_deg=float(d["deg"])))
        if cfg["meshes"]["rotated_reference"]:  # 基準格子を箱ごと舵角だけ回した格子で、迎角 0 の解（座標系をそろえた比べる相手）
            rot = f"rot{tag}-a00"
            meshes[f"rot{tag}"] = dict(delta_deg=float(d["deg"]), rotate_from="ref")
            cases[rot] = dict(mesh=f"rot{tag}", aoa_deg=0.0, delta_deg=float(d["deg"]))
            order.append(rot)
            pairs[-1]["reference_rotated"] = rot
    for m in meshes.values():
        if element == "structured":
            require(m.get("rotate_from") or (m["n_around"] % 2 == 0 and min(m["n_normal"], m["n_span"]) >= 2),
                    "structured の n_around は偶数、n_normal と n_span は 2 以上")
        if "rotate_from" not in m:
            m["boundary_layer"] = bl
            m["element"] = element

    plan = dict(name=name, created=time.strftime("%Y-%m-%dT%H:%M:%S%z"), config=config_path.name,
                geometry=cfg["geometry"], domain=cfg["domain"], flow=cfg["flow"], solver=cfg["solver"],
                mesh_threads=cfg["meshes"]["threads"], meshes=meshes, cases=cases, order=order, pairs=pairs,
                execution=cfg["execution"], analysis=cfg["analysis"])
    c = cfg["execution"]["container"]
    if not c["image"]:
        plan["execution"]["container"] = None
    elif skip_image_check:  # イメージ名のまま実行する（ID での固定なし）
        plan["execution"]["container"] = dict(c, image_id=c["image"], unchecked=True)
    else:
        plan["execution"]["container"] = container_record(c)

    (run / "scripts" / "finremap").mkdir(parents=True)
    for m in MODULES:
        shutil.copy2(HERE / m, run / "scripts" / "finremap" / m)
    plan["scripts"] = {m: sha(run / "scripts" / "finremap" / m) for m in MODULES}
    shutil.copy2(config_path, run / "config.json")
    for cid, case in cases.items():
        (run / "cases" / cid).mkdir(parents=True)
        (run / "cases" / cid / "case.cfg").write_text(cfg_text(plan, case["aoa_deg"]))
    for sub in ("meshes", "pbs", "analysis"):
        (run / sub).mkdir()
    dump(run / "plan.json", plan)
    log(f"実行フォルダ: {run}")
    log(f"格子 {len(meshes)} 個、ケース {len(cases)} 個。次は mesh、その後 submit")
    return run


# ----------------------------------------------------------------------------- mesh

def make_meshes(run):
    from . import mesh as mesh_mod

    run = Path(run).resolve()
    plan = load(run / "plan.json")
    for mid, m in plan["meshes"].items():
        out = run / "meshes" / mid
        if (out / "mesh.json").exists():
            log(f"{mid}: 既にある（作り直さない）")
            continue
        t0 = time.time()
        if "rotate_from" in m:
            src = run / "meshes" / m["rotate_from"]
            require((src / "mesh.json").exists(), f"{mid}: 回す元の格子 {m['rotate_from']} がない")
            out.mkdir(parents=True)
            n, n_sym = mesh_mod.rotate_su2(src / "mesh.su2", out / "mesh.su2", m["delta_deg"], plan["geometry"]["hinge_x"])
            info = dict(load(src / "mesh.json"), delta_deg=m["delta_deg"], rotated_from=m["rotate_from"],
                        rotated_from_sha256=load(src / "mesh.json")["sha256"], sym_nodes=n_sym)
            info["sha256"] = sha(out / "mesh.su2")
            dump(out / "mesh.json", info)
            log(f"{mid}: {m['rotate_from']} の {n} 節点を箱ごと {m['delta_deg']:g} deg 回した ({time.time() - t0:.0f} s)")
            continue
        if m.get("element") == "structured":
            from . import structured

            spec = {k: m[k] for k in STRUCTURED_REFERENCE}
            info = structured.generate(out, m["delta_deg"], plan["geometry"], plan["domain"], spec)
        else:
            info = mesh_mod.generate(out, m["delta_deg"], plan["geometry"], plan["domain"], m["h_fin"], m["h_edge"],
                                     m["algo2d"], plan["mesh_threads"], m.get("boundary_layer"),
                                     plan["flow"]["reynolds"], m.get("element", "tet"))
        info["sha256"] = sha(out / "mesh.su2")
        dump(out / "mesh.json", info)
        log(f"{mid}: 舵角 {m['delta_deg']:g} deg, 翼面 {info['fin_nodes']} 節点, 全体 {info['nodes']} 節点"
            + (f"（プリズム {info['prisms']}、四面体 {info['tets']}）" if "prisms" in info else "")
            + (f"（6 面体 {info['hexes']}、最小 SICN {info['min_sicn']:.3f}）" if "min_sicn" in info and "hexes" in info
               else "")
            + (f"（構造格子の 6 面体 {info['hexes']}、規格化ヤコビアンの最小 {info['min_scaled_jacobian']:.3f}）"
               if "min_scaled_jacobian" in info else "") + " "
            f"({time.time() - t0:.0f} s)")


# ----------------------------------------------------------------------------- submit

def solver_command(ex, cwd, run, tag):
    """mpirun + SU2_CFD。イメージがあればその中で動かす。(コマンド, コンテナ名) を返す。"""
    inner = [z.replace("{ranks}", str(ex["ranks"])) for z in ex["mpirun"]] + [ex["su2_cfd"], "case.cfg"]
    c = ex.get("container")
    if not c:
        return inner, None
    name = "".join(z if z.isalnum() or z in "_.-" else "_" for z in f"su2-{tag}-{os.getpid()}")
    env = [z for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS") for z in ("-e", f"{k}=1")]
    return [c["engine"], "run", "--rm", "--init", "--name", name, "-v", f"{run}:{run}", "-w", str(cwd), *env,
            *c["options"], c["image_id"], *inner], name


def job_script(plan, run, cid):
    ex = plan["execution"]
    pbs = ex["pbs"]
    analysis = cid is None
    name = pbs["job_prefix"] + ("ANA" if analysis else f"{plan['order'].index(cid) + 1:03d}")
    lines = ["#!/bin/bash", f"#PBS -N {name}", "#PBS -j oe", f"#PBS -o {run / 'pbs' / ((cid or 'analyze') + '.out')}"]
    queue = pbs["analysis_queue"] if analysis and pbs["analysis_queue"] else pbs["queue"]
    if queue:
        lines.append(f"#PBS -q {queue}")
    lines += [f"#PBS -l {r}" for r in (pbs["analysis_resources"] if analysis else pbs["resources"]) or []]
    lines += [f"#PBS {d}" for d in pbs["extra_directives"]]
    lines += [*ex["setup"], "export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1",
              f"export MPLCONFIGDIR={run}/pbs/mpl", f"export PYTHONPATH={run}/scripts", f"cd {run}"]
    cmd = "analyze" if analysis else "run-case"
    lines.append(f"exec {ex['python']} -m finremap.workflow {cmd} {run}" + ("" if analysis else f" {cid}"))
    return "\n".join(lines) + "\n"


def solver_processes():
    try:
        ps = subprocess.check_output(["ps", "-axo", "pid,comm"], text=True).splitlines()[1:]
    except (OSError, subprocess.SubprocessError):
        return []
    return [int(z.split()[0]) for z in ps if z.split()[-1].rsplit("/", 1)[-1] in ("SU2_CFD", "mpirun", "prterun")]


def submit(run, backend=None, only=None, dry_run=False):
    run = Path(run).resolve()
    plan = load(run / "plan.json")
    backend = backend or plan["execution"]["backend"]
    cases = only or plan["order"]
    require(all(c in plan["cases"] for c in cases), "--only に未知のケースがある")
    for c in cases:
        require((run / "meshes" / plan["cases"][c]["mesh"] / "mesh.json").exists(),
                f"{c}: 格子がない。先に mesh を実行する")
        require(not (run / "cases" / c / "state.json").exists(),
                f"{c} は既に始まっている。自動では再投入しない（archive-case で記録を移してからやり直す）")
    ledger_path = run / "pbs" / "jobs.json"
    ledger = load(ledger_path) if ledger_path.exists() else dict(cases={}, analyze=[])
    (run / "pbs" / "mpl").mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=str(run / "scripts"))

    if backend == "local":
        require(not dry_run, "--dry-run は pbs 用")
        # run-case の判定（plateau）と analyze は、この Python で numpy と scipy を使う。計算の後で止まらないよう先に確かめる
        missing = [m for m in ("numpy", "scipy") if importlib.util.find_spec(m) is None]
        require(not missing, f"この Python（{sys.executable}）に {', '.join(missing)} がない。入っている環境の Python で実行する")
        if plan["execution"]["local_exclusive"]:
            require(not solver_processes(), "この計算機で別の SU2 / mpirun が動いている。終わってから実行する")
        limit, t_start = plan["execution"].get("campaign_time_limit_s"), time.time()
        for c in cases:
            if limit is not None and time.time() - t_start >= limit:  # 全体の上限を過ぎたら、残りのケースは始めない
                log(f"{c}: 全体の上限 {limit} s を過ぎたので始めない")
                with (run / "status.jsonl").open("a") as f:
                    f.write(json.dumps(dict(case=c, status="skipped_campaign_limit", time=time.strftime("%Y-%m-%dT%H:%M:%S%z")),
                                       ensure_ascii=False) + "\n")
                continue
            ledger["cases"][c] = dict(backend="local", submitted_unix=time.time())
            dump(ledger_path, ledger)
            with (run / "pbs" / f"{c}.out").open("w") as out:
                rc = subprocess.run([sys.executable, "-m", "finremap.workflow", "run-case", str(run), c],
                                    stdout=out, stderr=subprocess.STDOUT, cwd=run, env=env).returncode
            ledger["cases"][c]["returncode"] = rc
            dump(ledger_path, ledger)
            sp, rp = run / "cases" / c / "state.json", run / "cases" / c / "run.json"
            log(f"{c}: 終了コード {rc}, {load(sp).get('outcome') if sp.exists() else '未開始（pbs/' + c + '.out を見る）'}")
            r = load(rp) if rp.exists() else {}
            fin = r.get("final", {})
            with (run / "status.jsonl").open("a") as f:  # 1 ケース 1 行の状態（計算中に読むのはこれだけにする）
                f.write(json.dumps(dict(case=c, status=r.get("outcome", "not_started"), returncode=rc,
                                        exit_code=r.get("exit_code"), iter=fin.get("iter"), rms_rho=fin.get("rms_rho"),
                                        wall_s=r.get("wall_s"), time=time.strftime("%Y-%m-%dT%H:%M:%S%z")),
                                   ensure_ascii=False) + "\n")
        if only:  # 一部のケースだけ流したときは、組がそろわないので analyze を走らせない
            log("--only なので analyze は走らせない")
            return
        with (run / "pbs" / "analyze.out").open("w") as out:
            rc = subprocess.run([sys.executable, "-m", "finremap.workflow", "analyze", str(run)],
                                stdout=out, stderr=subprocess.STDOUT, cwd=run, env=env).returncode
        log(f"analyze: 終了コード {rc}（出力は analysis/、ログは pbs/analyze.out）")
        return

    qsub = plan["execution"]["pbs"]["qsub"]
    for c in cases:
        script = run / "pbs" / f"{c}.sh"
        script.write_text(job_script(plan, run, c))
        if dry_run:
            print(script.read_text())
            cmd, _ = solver_command(plan["execution"], run / "cases" / c, run, f"{plan['name']}-{c}")
            print("# このジョブが実行するソルバーのコマンド:\n# " + " ".join(cmd) + "\n")
            continue
        out = subprocess.run([qsub, str(script)], capture_output=True, text=True, cwd=run)
        require(out.returncode == 0, f"{c}: qsub に失敗: {out.stderr.strip()}")
        jid = out.stdout.strip().splitlines()[-1]
        ledger["cases"][c] = dict(backend="pbs", job_id=jid, script=script.name, submitted_unix=time.time())
        dump(ledger_path, ledger)
        log(f"{c}: {jid}")
    script = run / "pbs" / "analyze.sh"
    script.write_text(job_script(plan, run, None))
    if dry_run:
        print(script.read_text())
        return
    ids = [v["job_id"] for v in ledger["cases"].values() if v.get("job_id")]
    out = subprocess.run([qsub, "-W", "depend=afterany:" + ":".join(ids), str(script)],
                         capture_output=True, text=True, cwd=run)
    require(out.returncode == 0, f"analyze のジョブの qsub に失敗: {out.stderr.strip()}")
    ledger["analyze"].append(dict(job_id=out.stdout.strip().splitlines()[-1], depends_on=ids, submitted_unix=time.time()))
    dump(ledger_path, ledger)
    log(f"analyze のジョブ {ledger['analyze'][-1]['job_id']}（{len(ids)} ケースの後）")


# ----------------------------------------------------------------------------- run-case

USABLE_OUTCOMES = ("converged", "unconverged", "plateau")


def plateau_check(path, final, crit):
    """残差が目標に届かないまま止まった解を、力の定常で判定する（solver.plateau）。

    crit: window（最後の何反復を見るか）、max_rel_drift（その間の CL と CD の、最終値からの相対変化の最大の上限）、
    max_nonphysical（最終反復の非物理点の数の上限）、max_rms_rho（最終反復の log10 rms[Rho] の上限）。
    CMy は値が小さく相対変化が大きく出るので、判定に使わず記録だけする。
    """
    import numpy as np

    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    keys = [k.strip().strip('"') for k in rows[0]]
    tail = rows[1:][-int(crit["window"]):]
    drift = {}
    for k in ("CL", "CD", "CMy"):
        v = np.array([float(r[keys.index(k)]) for r in tail])
        drift[k] = float(np.max(np.abs(v - v[-1])) / max(abs(v[-1]), 1e-30))
    passed = (len(tail) == int(crit["window"]) and max(drift["CL"], drift["CD"]) <= crit["max_rel_drift"]
              and (final.get("nonphysical") or 0) <= crit["max_nonphysical"]
              and final.get("rms_rho", 0.0) <= crit["max_rms_rho"])
    return dict(criteria=crit, window_iters=len(tail), rel_drift=drift, nonphysical=final.get("nonphysical"),
                rms_rho=final.get("rms_rho"), passed=bool(passed))


def last_history(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    keys = [k.strip().strip('"') for k in rows[0]]
    row = dict(zip(keys, (v.strip() for v in rows[-1])))
    pick = lambda k: float(row[k]) if k in row else None
    return dict(iter=int(float(row["Inner_Iter"])), rms_rho=pick("rms[Rho]"), nonphysical=pick("Nonphysical_Points"),
                CL=pick("CL"), CD=pick("CD"), CFx=pick("CFx"), CFy=pick("CFy"), CFz=pick("CFz"),
                CMx=pick("CMx"), CMy=pick("CMy"), CMz=pick("CMz"))


def forces_breakdown(path):
    """SU2 の forces_breakdown.dat から、全体の係数ごとの (合計, 圧力分, 摩擦分) を読む。表面ごとの内訳は読まない。"""
    out = {}
    for line in Path(path).read_text().splitlines():
        if line.startswith("Surface name:"):
            break
        cells = [c.strip() for c in line.split("|")]
        if len(cells) < 3 or not cells[0].startswith("Total C") or ":" not in cells[0]:
            continue
        name, total = cells[0][len("Total "):].split(":")
        parts = {c.split("(")[0].strip().lower(): float(c.rsplit(":", 1)[1]) for c in cells[1:]}
        if "pressure" in parts and "friction" in parts:
            out[name.strip()] = dict(total=float(total), pressure=parts["pressure"], friction=parts["friction"])
    return out


def link_mesh(source, target):
    try:
        os.link(source, target)
        return "hardlink"
    except OSError:
        os.symlink(os.path.relpath(source, target.parent), target)
        return "symlink"


def run_case(run, cid):
    run = Path(run).resolve()
    plan = load(run / "plan.json")
    require(cid in plan["cases"], f"未知のケース: {cid}")
    ex, case, cwd = plan["execution"], plan["cases"][cid], run / "cases" / cid
    state_path = cwd / "state.json"
    require(not state_path.exists(), f"{cid} は既に始まっている。自動では再実行しない")
    mesh = run / "meshes" / case["mesh"] / "mesh.su2"
    require(mesh.exists(), f"格子がない: {mesh}")
    c = ex.get("container")
    if c:
        ok = subprocess.run([c["engine"], "image", "inspect", c["image_id"]], capture_output=True).returncode == 0
        require(ok, f"イメージ {c['image_id']} がこのホストに無い（未開始のまま終わる）")

    signal.signal(signal.SIGTERM, _cancel)
    signal.signal(signal.SIGINT, _cancel)
    cmd, cname = solver_command(ex, cwd, run, f"{plan['name']}-{cid}")
    record = dict(case=cid, mesh=case["mesh"], aoa_deg=case["aoa_deg"], delta_deg=case["delta_deg"], command=cmd,
                  container=cname, image_id=c["image_id"] if c else None, ranks=ex["ranks"],
                  mesh_sha256=sha(mesh), cfg_sha256=sha(cwd / "case.cfg"), pbs_job_id=os.environ.get("PBS_JOBID"),
                  started=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    if not (cwd / "mesh.su2").exists():
        record["mesh_link"] = link_mesh(mesh, cwd / "mesh.su2")
    dump(state_path, dict(status="running", started=record["started"], pbs_job_id=record["pbs_job_id"]))
    t0, rc, status = time.time(), None, "finished"
    with open(cwd / "su2.log", "w") as logf:
        proc = subprocess.Popen(cmd, cwd=cwd, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            rc = proc.wait(timeout=ex["case_time_limit_s"])
        except (Cancelled, subprocess.TimeoutExpired) as stop:
            status = "cancelled" if isinstance(stop, Cancelled) else "timeout"
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
    if cname:  # クライアントが止まってもコンテナが残ることがあるので、必ず消す
        subprocess.run([c["engine"], "rm", "-f", cname], capture_output=True)
    final = last_history(cwd / "history.csv") if (cwd / "history.csv").exists() else {}
    if status != "finished":
        outcome = status
    elif rc != 0 or not (cwd / "surface_flow.vtu").exists():
        outcome = "failed"
    elif not final.get("nonphysical") and final.get("rms_rho", 0.0) <= plan["solver"]["residual_target"] + 1e-9:
        outcome = "converged"
    elif plan["solver"].get("plateau"):
        record["plateau_check"] = check = plateau_check(cwd / "history.csv", final, plan["solver"]["plateau"])
        outcome = "plateau" if check["passed"] else "failed"
    else:
        outcome = "failed" if final.get("nonphysical") else "unconverged"
    record.update(exit_code=rc, wall_s=round(time.time() - t0, 1), final=final, outcome=outcome)
    if (cwd / "forces_breakdown.dat").exists():  # 粘性計算のときだけ出力させている
        record["forces_breakdown"] = forces_breakdown(cwd / "forces_breakdown.dat")
    dump(cwd / "run.json", record)
    dump(state_path, dict(status="done", outcome=outcome, exit_code=rc, finished=time.strftime("%Y-%m-%dT%H:%M:%S%z")))
    log(f"{cid}: {outcome}（終了コード {rc}, {record['wall_s']} s, 反復 {final.get('iter')}, "
        f"log10 rms[Rho] {final.get('rms_rho')}）")
    return 0 if outcome in USABLE_OUTCOMES else 1


def archive_case(run, cid, confirm_not_running=False):
    """やり直すために、ケースの記録を cases/<case>/archive-<n>/ へ移す。case.cfg は残す。"""
    run = Path(run).resolve()
    cwd = run / "cases" / cid
    require((cwd / "state.json").exists(), f"{cid} には記録がない")
    require(load(cwd / "state.json").get("status") != "running" or confirm_not_running,
            f"{cid} は running のまま。ジョブが無いことを確かめてから --confirm-not-running を付ける")
    n = 1 + len(list(cwd.glob("archive-*")))
    dest = cwd / f"archive-{n}"
    dest.mkdir()
    for p in cwd.iterdir():
        if p.name.startswith("archive-") or p.name == "case.cfg":
            continue
        p.rename(dest / p.name)
    shutil.copy2(cwd / "case.cfg", dest / "case.cfg")
    ledger_path = run / "pbs" / "jobs.json"
    if ledger_path.exists():
        ledger = load(ledger_path)
        if cid in ledger["cases"]:
            ledger.setdefault("history", []).append(dict(case=cid, **ledger["cases"].pop(cid)))
            dump(ledger_path, ledger)
    log(f"{cid}: 記録を {dest.name} へ移した")


def status(run):
    run = Path(run).resolve()
    plan = load(run / "plan.json")
    for mid in plan["meshes"]:
        p = run / "meshes" / mid / "mesh.json"
        print(f"格子 {mid:<8}" + (f"翼面 {load(p)['fin_nodes']} 節点" if p.exists() else "未生成"))
    for cid in plan["order"]:
        sp, rp = run / "cases" / cid / "state.json", run / "cases" / cid / "run.json"
        if not sp.exists():
            print(f"{cid:<12}未開始")
            continue
        st = load(sp)
        fin = load(rp).get("final", {}) if rp.exists() else {}
        print(f"{cid:<12}{st.get('outcome', st['status']):<12}反復 {fin.get('iter')}  log10 rms[Rho] {fin.get('rms_rho')}"
              f"  CL {fin.get('CL')}  CD {fin.get('CD')}")
    print("analysis/summary.json: " + ("あり" if (run / "analysis" / "summary.json").exists() else "なし"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("config")
    p.add_argument("--skip-image-check", action="store_true",
                   help="イメージを調べずに計画を作る（別の計算機で prepare するとき。ID での固定はされない）")
    sub.add_parser("mesh").add_argument("run")
    p = sub.add_parser("submit")
    p.add_argument("run")
    p.add_argument("--backend", choices=["pbs", "local"])
    p.add_argument("--only", nargs="+")
    p.add_argument("--dry-run", action="store_true")
    p = sub.add_parser("run-case")
    p.add_argument("run")
    p.add_argument("case")
    p = sub.add_parser("archive-case")
    p.add_argument("run")
    p.add_argument("case")
    p.add_argument("--confirm-not-running", action="store_true")
    sub.add_parser("status").add_argument("run")
    sub.add_parser("analyze").add_argument("run")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "prepare":
            prepare(a.config, a.skip_image_check)
        elif a.cmd == "mesh":
            make_meshes(a.run)
        elif a.cmd == "submit":
            submit(a.run, a.backend, a.only, a.dry_run)
        elif a.cmd == "run-case":
            return run_case(a.run, a.case)
        elif a.cmd == "archive-case":
            archive_case(a.run, a.case, a.confirm_not_running)
        elif a.cmd == "status":
            status(a.run)
        elif a.cmd == "analyze":
            from .analysis import analyze
            analyze(a.run)
    except ValueError as ex:
        print(f"エラー: {ex}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
