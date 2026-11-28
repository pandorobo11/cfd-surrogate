"""後縁のまわりの膨張（真空に近い圧力）と残差の履歴を、実行フォルダの restart_flow.dat と history.csv から要約する。

各ケースの最終解（SU2 の 2 進の restart、保存量）から圧力とマッハ数を求め、次を出す。
  p_min_te    後縁の近く（翼型に沿う位置 |xi - 1| < 0.03、|z| < 0.03、両端の面から 2% 以上離れた範囲）の最小の p / p∞
  mach_max_te 同じ範囲の最大のマッハ数
  p_min       計算領域全体の最小の p / p∞
p∞ は遠方（|z| > 2.5 または x < -1.5）の圧力の中央値。
残差は history.csv の rms[Rho] の最小値とその反復、最後の 200 反復の範囲、非物理点の数の最大値（全体と最後の 200 反復）。

使い方（リポジトリの直下で）:
  python3 docs/reports/20261127-fin-tipless-hex-remap/te_check.py results/finremap/<実行フォルダ> ... \
      > docs/reports/20261127-fin-tipless-hex-remap/te_check.json
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from finremap.mesh import planform  # noqa: E402

GAMMA = 1.4


def restart(path):
    raw = Path(path).read_bytes()
    head = np.frombuffer(raw[:20], np.int32)
    nv, npnt = int(head[1]), int(head[2])
    names = [raw[20 + 33 * i:20 + 33 * (i + 1)].split(b"\0")[0].decode() for i in range(nv)]
    data = np.frombuffer(raw[20 + 33 * nv:20 + 33 * nv + 8 * nv * npnt], np.float64).reshape(npnt, nv)
    return {n: data[:, i] for i, n in enumerate(names)}


def history(path):
    rows = list(csv.reader(open(path, newline="")))
    keys = [k.strip().strip('"') for k in rows[0]]
    a = np.array([[float(v) for v in r] for r in rows[1:]])
    return {k: a[:, i] for i, k in enumerate(keys)}


def case_summary(run, cid, geom):
    d = restart(run / "cases" / cid / "restart_flow.dat")
    x, y, z, rho = d["x"], d["y"], d["z"], d["Density"]
    m2 = d["Momentum_x"] ** 2 + d["Momentum_y"] ** 2 + d["Momentum_z"] ** 2
    p = (GAMMA - 1) * (d["Energy"] - 0.5 * m2 / rho)
    pinf = float(np.median(p[(np.abs(z) > 2.5) | (x < -1.5)]))
    mach = np.sqrt(m2 / rho ** 2 / (GAMMA * np.maximum(p, 1e-30) / rho))
    plan = json.loads((run / "plan.json").read_text())
    case = plan["cases"][cid]
    # 舵角の格子は翼が回っているので、翼固定座標に戻す（迎角のケースは翼が動かない）
    a = np.radians(case["delta_deg"])
    dx, dz = x - geom["hinge_x"], z
    xw, zw = geom["hinge_x"] + np.cos(a) * dx - np.sin(a) * dz, np.sin(a) * dx + np.cos(a) * dz
    span = geom["span"]
    x_le, chord = planform(geom, np.clip(y, 0, span))
    xi = (xw - x_le) / chord
    te = (y > 0.02 * span) & (y < 0.98 * span) & (np.abs(xi - 1) < 0.03) & (np.abs(zw) < 0.03)
    h = history(run / "cases" / cid / "history.csv")
    r, npts = h["rms[Rho]"], h["Nonphysical_Points"]
    rj = json.loads((run / "cases" / cid / "run.json").read_text())
    return dict(case=cid, outcome=rj.get("outcome"), iter=int(h["Inner_Iter"][-1]),
                p_min_te=float(p[te].min() / pinf), mach_max_te=float(mach[te].max()), p_min=float(p.min() / pinf),
                rms_rho_min=float(r.min()), rms_rho_min_iter=int(h["Inner_Iter"][r.argmin()]),
                rms_rho_last=float(r[-1]), rms_rho_last200=[float(r[-200:].min()), float(r[-200:].max())],
                nonphysical_max=int(npts.max()), nonphysical_max_last200=int(npts[-200:].max()))


def main():
    out = []
    for arg in sys.argv[1:]:
        run = Path(arg).resolve()
        plan = json.loads((run / "plan.json").read_text())
        geom = plan["geometry"]
        cases = [c for c in plan["order"] if (run / "cases" / c / "restart_flow.dat").exists()]
        out.append(dict(run=run.name, element=plan["meshes"]["ref"].get("element", "tet"),
                        trailing_edge=geom.get("trailing_edge", "round"),
                        cases=[case_summary(run, c, geom) for c in cases]))
    json.dump(out, sys.stdout, ensure_ascii=False, indent=1)
    print()


if __name__ == "__main__":
    main()
