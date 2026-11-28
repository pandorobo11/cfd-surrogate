"""ヘキサ格子（翼面は四角形）の SU2 Euler 解析の Cp を、四角形の補間の各手法で基準格子へ補間して比べる。

組（plan.json の pairs）ごとに:
  元格子   d<δ>-a00   舵角 δ の格子、迎角 0
  基準     ref-a<δ>   舵角 0 の基準格子、迎角 δ
  回した基準 rot<δ>-a00 基準格子を箱ごと δ 回した格子、迎角 0（翼から見た流れは基準と同じ。SU2 の解の座標系への
           依存（11 月 19 日の記録）を除いて比べる相手）

手法（元格子の節点の Cp を、基準格子の節点へ運ぶ）:
  D02、D13、SHORT、CENTER   四角形を三角形に分けて map_barycentric（split_quads の mode）
  BILIN                      双一次の面に投影して map_bilinear

力は、四角形ごとに中心を足した 4 枚の三角形（中心の Cp は 4 頂点の平均）で Cp を面積分する。対角線に依存しない。

--previous には、同じ表面格子で解き直す前の作業（体積格子の作り直し・反復数の違い）を渡す。両方にあるケースについて、
同じ節点どうしの Cp の差を出す（補間を通さない、解の差の目安）。

使い方（リポジトリの直下で）:
  python3 docs/reports/20261127-fin-hex-remap/hex_remap.py results/finremap/fin-hex-m2-20261127b \
      --arrays results/finremap/fin-hex-m2-20261127b/analysis/hex_remap \
      --previous results/finremap/fin-hex-m2-20261127 \
      > docs/reports/20261127-fin-hex-remap/summary.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from finremap import remap  # noqa: E402
from finremap.mesh import planform, ref_area  # noqa: E402
from finremap.vtu import read_vtu  # noqa: E402

HINGE_AXIS = [0.0, 1.0, 0.0]
METHODS = ["D02", "D13", "SHORT", "CENTER", "BILIN"]
SPLIT = dict(D02="diag02", D13="diag13", SHORT="short", CENTER="center")
CP = "Pressure_Coefficient"


def load_case(run, cid, delta_deg, geom):
    """surface_flow.vtu を読み、舵角を戻した翼固定座標・外向きの四角形・Cp を返す。"""
    mesh = read_vtu(run / "cases" / cid / "surface_flow.vtu")
    quads, _ = mesh.quads()
    tri, _ = mesh.triangles()
    if len(tri) != 2 * len(quads):
        raise ValueError(f"{cid}: 翼面に四角形以外の面がある")
    xyz = remap.rotate(mesh.points, [geom["hinge_x"], 0.0, 0.0], HINGE_AXIS, -delta_deg)
    P = xyz[quads]
    cen = P.mean(axis=1)
    n = np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1])
    x_le, chord = planform(geom, cen[:, 1])
    interior = np.stack([x_le + 0.4 * chord, cen[:, 1], np.zeros(len(cen))], axis=1)
    tip = np.all(P[:, :, 1] > geom["span"] * (1 - 1e-6), axis=1)
    interior[tip] = cen[tip] - [0.0, 1.0, 0.0]
    flip = np.sum(n * (cen - interior), axis=1) < 0
    quads = quads.copy()
    quads[flip] = quads[flip][:, ::-1]
    run_json = json.loads((run / "cases" / cid / "run.json").read_text())
    return dict(xyz=xyz, quads=quads, cp=mesh.point_data[CP].astype(float), run=run_json)


def forces(xyz, quads, cp, geom):
    """中心を足して 4 枚に分けた三角形で Cp を面積分した、翼固定軸の (CN, CA, CMy)。"""
    p2, tri, v2, _ = remap.split_quads(xyz, quads, "center", cp)
    f, m = remap.integrate_forces(p2, tri, v2, ref_area(geom), [geom["hinge_x"], 0.0, 0.0])
    return dict(CN=float(f[2]), CA=float(f[0]), CMy=float(m[1]))


def quad_shape(xyz, quads):
    P = xyz[quads]
    d1, d2 = P[:, 2] - P[:, 0], P[:, 3] - P[:, 1]
    n = np.cross(d1, d2)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    edges = np.linalg.norm(P - np.roll(P, -1, axis=1), axis=2)
    warp = np.abs(np.sum((P[:, 1] - P[:, 0]) * n, axis=1)) / edges.mean(axis=1)
    aspect = edges.max(axis=1) / edges.min(axis=1)
    diag = np.maximum(np.linalg.norm(d1, axis=1), np.linalg.norm(d2, axis=1)) / np.minimum(
        np.linalg.norm(d1, axis=1), np.linalg.norm(d2, axis=1))
    q = lambda a: dict(median=float(np.median(a)), p99=float(np.percentile(a, 99)), max=float(a.max()))
    return dict(quads=len(quads), warp=q(warp), aspect=q(aspect), diagonal_ratio=q(diag))


def regions(geom, xyz):
    x_le, chord = planform(geom, xyz[:, 1])
    xi = (xyz[:, 0] - x_le) / chord
    tip = xyz[:, 1] > geom["span"] * (1 - 1e-6)
    edge = ((xi < geom["edge_zone"]) | (xi > 1 - geom["edge_zone"])) & ~tip
    return dict(rest=~edge & ~tip, edge=edge, tip=tip, all=np.ones(len(xyz), bool))


def stats(d):
    d = d[np.isfinite(d)]
    return dict(rms=float(np.sqrt(np.mean(d ** 2))), max=float(np.abs(d).max()))


def analyze_pair(run, plan, pair, arrays):
    geom, delta = plan["geometry"], pair["delta_deg"]
    src = load_case(run, pair["source"], delta, geom)
    ref = load_case(run, pair["reference"], 0.0, geom)
    rot = load_case(run, pair["reference_rotated"], delta, geom)
    # 回した基準格子の節点は、回し戻すと基準格子の節点と一致するはず（同じ格子を箱ごと回しただけ）
    d, idx = cKDTree(rot["xyz"]).query(ref["xyz"])
    rot_cp = rot["cp"][idx]
    q, qquads = ref["xyz"], ref["quads"]
    _, qtri, _, _ = remap.split_quads(q, qquads, "diag02")
    qn = remap.node_normals(q, qtri)
    reg = regions(geom, q)
    out = dict(pair=pair, source_nodes=len(src["xyz"]), reference_nodes=len(q),
               rot_node_match_max=float(d.max()), rot_order_identical=bool(np.array_equal(idx, np.arange(len(q)))),
               source_shape=quad_shape(src["xyz"], src["quads"]), reference_shape=quad_shape(q, qquads),
               region_nodes={k: int(v.sum()) for k, v in reg.items()},
               su2={c: dict(outcome=r["run"]["outcome"], iter=r["run"]["final"]["iter"],
                            rms_rho=r["run"]["final"]["rms_rho"], wall_s=r["run"]["wall_s"],
                            CFz=r["run"]["final"]["CFz"], CFx=r["run"]["final"]["CFx"], CMy=r["run"]["final"]["CMy"])
                    for c, r in [(pair["source"], src), (pair["reference"], ref), (pair["reference_rotated"], rot)]})
    out["forces"] = {"source": forces(src["xyz"], src["quads"], src["cp"], geom),
                     "reference": forces(q, qquads, ref["cp"], geom),
                     "reference_rotated": forces(q, qquads, rot_cp, geom)}
    out["reference_vs_rotated"] = {k: stats((ref["cp"] - rot_cp)[m]) for k, m in reg.items()}
    maps, out["methods"] = {}, {}
    for m in METHODS:
        t0 = time.perf_counter()
        if m == "BILIN":
            val, dist = remap.map_bilinear(src["xyz"], src["quads"], src["cp"], q, qn)
        else:
            p2, tri, v2, _ = remap.split_quads(src["xyz"], src["quads"], SPLIT[m], src["cp"])
            val, dist = remap.map_barycentric(p2, tri, v2, q, qn)
        sec = time.perf_counter() - t0
        maps[m] = val
        r = dict(time_s=sec, dist_median=float(np.median(dist)), dist_max=float(dist[np.isfinite(dist)].max()),
                 not_found=int(np.sum(~np.isfinite(dist))), forces=forces(q, qquads, val, geom))
        r["vs_reference"] = {k: stats((val - ref["cp"])[mk]) for k, mk in reg.items()}
        r["vs_rotated"] = {k: stats((val - rot_cp)[mk]) for k, mk in reg.items()}
        out["methods"][m] = r
    out["D02_minus_D13"] = {k: stats((maps["D02"] - maps["D13"])[mk]) for k, mk in reg.items()}
    out["CENTER_minus_BILIN"] = {k: stats((maps["CENTER"] - maps["BILIN"])[mk]) for k, mk in reg.items()}
    if arrays is not None:
        arrays.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(arrays / f"{pair['source']}.npz", q=q, quads=qquads, ref_cp=ref["cp"], rot_cp=rot_cp,
                            src_xyz=src["xyz"], src_quads=src["quads"], src_cp=src["cp"],
                            **{f"map_{m}": v for m, v in maps.items()})
    return out


def compare_previous(run, prev, plan, geom):
    """同じ表面格子のケースを、前の作業の解と節点ごとに比べる。"""
    deltas = {p["source"]: p["delta_deg"] for p in plan["pairs"]}
    deltas.update({p["reference_rotated"]: p["delta_deg"] for p in plan["pairs"]})
    out = []
    for cid in plan["cases"]:
        cid = cid["id"] if isinstance(cid, dict) else cid
        if not (prev / "cases" / cid / "surface_flow.vtu").exists():
            continue
        a, b = load_case(prev, cid, deltas.get(cid, 0.0), geom), load_case(run, cid, deltas.get(cid, 0.0), geom)
        d, idx = cKDTree(a["xyz"]).query(b["xyz"])
        diff = b["cp"] - a["cp"][idx]
        mesh_nodes = {}
        for name, r in (("previous", prev), ("current", run)):
            case = json.loads((r / "cases" / cid / "run.json").read_text())
            mid = case.get("mesh") or cid.split("-")[0]
            mj = r / "meshes" / mid / "mesh.json"
            mesh_nodes[name] = json.loads(mj.read_text()).get("nodes") if mj.exists() else None
        out.append(dict(case=cid, surface_nodes=len(b["xyz"]), node_match_max=float(d.max()), volume_nodes=mesh_nodes,
                        su2={n: dict(outcome=r["run"]["outcome"], iter=r["run"]["final"]["iter"],
                                     rms_rho=r["run"]["final"]["rms_rho"], nonphysical=r["run"]["final"]["nonphysical"],
                                     CFz=r["run"]["final"]["CFz"], CFx=r["run"]["final"]["CFx"],
                                     CMy=r["run"]["final"]["CMy"]) for n, r in (("previous", a), ("current", b))},
                        forces={"previous": forces(a["xyz"], a["quads"], a["cp"], geom),
                                "current": forces(b["xyz"], b["quads"], b["cp"], geom)},
                        cp_diff={k: stats(diff[m]) for k, m in regions(geom, b["xyz"]).items()}))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--arrays", help="図に使う配列を書くフォルダ（Git の管理外に置く）")
    ap.add_argument("--previous", help="同じ表面格子で解いた前の作業のフォルダ")
    args = ap.parse_args()
    run = Path(args.run).resolve()
    plan = json.loads((run / "plan.json").read_text())
    meshes = {mid: json.loads((run / "meshes" / mid / "mesh.json").read_text()) for mid in plan["meshes"]}
    out = dict(run=run.name, geometry=plan["geometry"], flow=plan["flow"], solver=plan["solver"],
               ranks=plan["execution"]["ranks"],
               meshes={k: {f: v.get(f) for f in ("delta_deg", "h_fin", "h_edge", "nodes", "hexes", "fin_nodes",
                                                  "fin_quads", "min_sicn", "sicn_p01", "rotated_from")}
                       for k, v in meshes.items()},
               compute="numpy/scipy on CPU, single process (no PyTorch, no MPS)",
               pairs=[analyze_pair(run, plan, p, Path(args.arrays) / "" if args.arrays else None)
                      for p in plan["pairs"]])
    if args.previous:
        prev = Path(args.previous).resolve()
        out["previous"] = dict(run=prev.name, solver=json.loads((prev / "plan.json").read_text())["solver"],
                               cases=compare_previous(run, prev, plan, plan["geometry"]))
    json.dump(out, sys.stdout, ensure_ascii=False, indent=1)
    print()


if __name__ == "__main__":
    main()
