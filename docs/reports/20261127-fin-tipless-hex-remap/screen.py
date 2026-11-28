"""制限関数を固定しない短い試し（ref-a10、後縁 2 種 × 流束 2 種）の要約。

各実行フォルダの history.csv から残差・CFL・非物理点の経過を、体積の出力（flow_<反復>.vtu、RESIDUAL を含むもの）が
あれば、密度の残差の大きい節点がどこにあるかを出す。節点は構造格子の番号 (k, j, i)（翼幅、壁からの層、翼型に沿う番号）に
座標で対応させ、翼型に沿う位置 xi と壁からの層 j で分ける。

使い方（リポジトリの直下で）:
  python3 docs/reports/20261127-fin-tipless-hex-remap/screen.py results/finremap/fin-tipless-screen-*-20261127 \
      > docs/reports/20261127-fin-tipless-hex-remap/screen.json
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from finremap import structured  # noqa: E402
from finremap.vtu import read_vtu  # noqa: E402

CASE = "ref-a10"


def history(path):
    rows = list(csv.reader(open(path, newline="")))
    keys = [k.strip().strip('"') for k in rows[0]]
    a = np.array([[float(v) for v in r] for r in rows[1:]])
    return {k: a[:, i] for i, k in enumerate(keys)}


def history_summary(h):
    it, r, n, cfl = h["Inner_Iter"], h["rms[Rho]"], h["Nonphysical_Points"], h["Avg CFL"]
    at = {int(i): round(float(r[np.searchsorted(it, i)]), 3) for i in (100, 200, 400, 600, 800) if i <= it[-1]}
    return dict(iter=int(it[-1]), rms_rho_last=round(float(r[-1]), 3), rms_rho_min=round(float(r.min()), 3),
                rms_rho_min_iter=int(it[r.argmin()]), rms_rho_at=at,
                rms_rho_last200=[round(float(r[-200:].min()), 3), round(float(r[-200:].max()), 3)],
                cfl_avg_last200_median=round(float(np.median(cfl[-200:])), 2),
                cfl_avg_iters_at_floor=int((cfl <= cfl.min() + 1e-9).sum()),
                nonphysical_max=int(n.max()), nonphysical_first_iter=int(it[np.argmax(n > 0)]) if (n > 0).any() else None,
                nonphysical_last=int(n[-1]))


def residual_location(vtu, plan, grid_tree, shape):
    m = read_vtu(vtu)
    key = next(k for k in m.point_data if k.lower().startswith("residual") and "density" in k.lower())
    res = np.abs(np.asarray(m.point_data[key], float))
    dist, idx = grid_tree.query(m.points)
    ns, nn, na = shape
    k, j, i = np.unravel_index(idx, shape)
    xi = 0.5 * (1 - np.cos(2 * np.pi * i / na))
    edge = np.where(xi < 0.05, "le", np.where(xi > 0.95, "te", "mid"))
    layer = np.where(j <= 2, "wall0-2", np.where(j <= 20, "wall3-20", "outer"))
    end = (k == 0) | (k == ns - 1)
    top = res >= np.quantile(res, 0.999)
    share = {}
    for e in ("le", "mid", "te"):
        for lay in ("wall0-2", "wall3-20", "outer"):
            sel = (edge == e) & (layer == lay)
            share[f"{e}/{lay}"] = dict(nodes=int(sel.sum()), top01pct=int((top & sel).sum()),
                                       res2_share=round(float((res[sel] ** 2).sum() / (res ** 2).sum()), 4))
    b = int(res.argmax())
    out = dict(file=vtu.name, field=key, match_dist_max=float(dist.max()), regions=share,
               top01pct_on_end_planes=int((top & end).sum()), top01pct_total=int(top.sum()),
               max_node=dict(i=int(i[b]), j=int(j[b]), k=int(k[b]), xi=round(float(xi[b]), 4), residual=float(res[b])))
    lim = next((k_ for k_ in m.point_data if k_.lower().startswith("limiter") and "density" in k_.lower()), None)
    if lim is not None:
        phi = np.asarray(m.point_data[lim], float)
        out["limiter"] = dict(field=lim, **{f"{e}": round(float((phi[edge == e] < 0.5).mean()), 4) for e in ("le", "mid", "te")},
                              note="fraction of nodes with limiter < 0.5")
    return out


def main():
    out = []
    for arg in sys.argv[1:]:
        run = Path(arg).resolve()
        plan = json.loads((run / "plan.json").read_text())
        cwd = run / "cases" / CASE
        if not (cwd / "history.csv").exists():
            out.append(dict(run=run.name, status="no history"))
            continue
        rj = json.loads((cwd / "run.json").read_text()) if (cwd / "run.json").exists() else {}
        h = history(cwd / "history.csv")
        rec = dict(run=run.name, trailing_edge=plan["geometry"].get("trailing_edge", "round"), flux=plan["solver"].get("flux", "ROE"),
                   limiter_iter=plan["solver"]["limiter_iter"], outcome=rj.get("outcome"), exit_code=rj.get("exit_code"),
                   wall_s=rj.get("wall_s"), final=rj.get("final"), plateau_check=rj.get("plateau_check"),
                   history=history_summary(h))
        vtus = sorted(cwd.glob("flow_*.vtu"))
        if vtus:
            m = plan["meshes"]["ref"]
            spec = {k: m[k] for k in structured.SPEC}
            grid, _ = structured.points(plan["geometry"], {**structured.DOMAIN, **plan["domain"]}, spec, 0.0)
            tree = cKDTree(grid.reshape(-1, 3))
            rec["residual_location"] = [residual_location(v, plan, tree, grid.shape[:3]) for v in vtus]
        out.append(rec)
    json.dump(out, sys.stdout, ensure_ascii=False, indent=1)
    print()


if __name__ == "__main__":
    main()
