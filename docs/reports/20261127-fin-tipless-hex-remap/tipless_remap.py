"""翼端なしの構造格子（6 面体だけ、翼面は四角形）の SU2 Euler 解析の Cp を、四角形の補間の各手法で基準格子へ補間して比べる。

組と手法は 20261127-fin-hex-remap/hex_remap.py と同じ（analyze_pair をそのまま使う）。違いは 2 つ:
  領域   翼端の面がないので、「前縁・後縁の帯」（翼型に沿う位置 xi < edge_zone または > 1 - edge_zone）と「その他」だけ。
         y=span の節点（対称面の上）も翼面の節点として数える。
  補間だけの誤差（spline）
         元格子の Cp は (θ, y) の格子の上の値なので、θ に周期的な双三次スプラインで滑らかな場を作り、それを「真の値」と
         みなす。元格子の節点ではスプラインは Cp そのものなので、各手法で基準格子の節点へ運んだ値とスプラインの値の差は、
         同じデータを 1 次（または双一次）でつなぐか 3 次でつなぐかの差になる。解の差（格子の違いによる離散化の差）を
         含まない、補間だけの誤差の目安。

使い方（リポジトリの直下で）:
  python3 docs/reports/20261127-fin-tipless-hex-remap/tipless_remap.py results/finremap/fin-tipless-m2-20261127 \
      --arrays results/finremap/fin-tipless-m2-20261127/analysis/tipless_remap \
      > docs/reports/20261127-fin-tipless-hex-remap/summary.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import RectBivariateSpline

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261127-fin-hex-remap"))
import hex_remap as H  # noqa: E402
from finremap import remap  # noqa: E402
from finremap.mesh import planform, thickness_coeffs, trailing_edge  # noqa: E402


def regions(geom, xyz):
    x_le, chord = planform(geom, xyz[:, 1])
    xi = (xyz[:, 0] - x_le) / chord
    edge = (xi < geom["edge_zone"]) | (xi > 1 - geom["edge_zone"])
    return dict(rest=~edge, edge=edge, all=np.ones(len(xyz), bool))


H.regions = regions  # analyze_pair が使う領域を、翼端の面のないものに替える


def theta_y(geom, xyz):
    """翼固定座標の翼面の点の (θ, y)。θ は structured.py の翼型の媒介変数（前縁 0、上面 0〜π）。"""
    x_le, chord = planform(geom, xyz[:, 1])
    xi = (xyz[:, 0] - x_le) / chord
    if trailing_edge(geom) == "sharp":
        # xi = sin^2(θ/2)。θ/2 を sin と cos の両方から求める（単精度の座標でも前縁と後縁で θ が定まる）
        h = np.arctan2(np.sqrt(np.clip(xi, 0.0, None)), np.sqrt(np.clip(1.0 - xi, 0.0, None)))
        t = np.where(xyz[:, 2] < 0, 2 * np.pi - 2 * h, 2 * h)
        return np.mod(t, 2 * np.pi), xyz[:, 1]
    # cos θ は x から、sin θ は z から求める（VTU の座標は単精度なので、前縁と後縁では x だけでは θ が定まらない）
    a0, b = thickness_coeffs(geom)
    zc = np.abs(xyz[:, 2]) / chord
    s = 2.0 * zc / (0.5 * a0 + np.sqrt(np.clip(0.25 * a0 ** 2 + b * zc, 0.0, None)))
    t = np.arctan2(np.where(xyz[:, 2] < 0, -s, s), 1.0 - 2.0 * xi)
    return np.mod(t, 2 * np.pi), xyz[:, 1]


def spline_field(geom, xyz, cp, n_around, n_span, pad=6):
    """元格子の翼面の節点の Cp から、θ に周期的な双三次スプラインを作る。(関数, 格子への当てはめの最大の誤差) を返す。"""
    t, y = theta_y(geom, xyz)
    dt, dy = 2 * np.pi / n_around, geom["span"] / (n_span - 1)
    i = np.rint(t / dt).astype(int) % n_around
    k = np.rint(y / dy).astype(int)
    fit = max(float(np.abs(np.angle(np.exp(1j * (t - i * dt)))).max() / dt), float(np.abs(y - k * dy).max() / dy))
    grid = np.full((n_around, n_span), np.nan)
    grid[i, k] = cp
    if np.isnan(grid).any() or len(cp) != n_around * n_span:
        raise ValueError("翼面の節点が (θ, y) の格子に 1 対 1 で並ばない")
    tt = dt * np.arange(-pad, n_around + pad)
    spl = RectBivariateSpline(tt, dy * np.arange(n_span), np.concatenate([grid[-pad:], grid, grid[:pad]]), kx=3, ky=3, s=0)

    def f(points):
        tq, yq = theta_y(geom, points)
        return spl.ev(np.mod(tq, 2 * np.pi), yq)

    return f, fit


def spline_test(run, plan, pair):
    """各手法で、元格子の Cp を基準格子へ運んだ値と、元格子の Cp のスプラインの値を比べる。"""
    geom, delta = plan["geometry"], pair["delta_deg"]
    src = H.load_case(run, pair["source"], delta, geom)
    ref = H.load_case(run, pair["reference"], 0.0, geom)
    m = plan["meshes"][plan["cases"][pair["source"]]["mesh"]]
    f, fit = spline_field(geom, src["xyz"], src["cp"], m["n_around"], m["n_span"])
    q = ref["xyz"]
    truth = f(q)
    _, qtri, _, _ = remap.split_quads(q, ref["quads"], "diag02")
    qn = remap.node_normals(q, qtri)
    reg = regions(geom, q)
    out = dict(grid_fit_max=fit, source_reproduced_max=float(np.abs(f(src["xyz"]) - src["cp"]).max()),
               spline_vs_reference={k: H.stats((truth - ref["cp"])[mk]) for k, mk in reg.items()}, methods={})
    maps = {}
    for name in H.METHODS:
        t0 = time.perf_counter()
        if name == "BILIN":
            val, _ = remap.map_bilinear(src["xyz"], src["quads"], src["cp"], q, qn)
        else:
            p2, tri, v2, _ = remap.split_quads(src["xyz"], src["quads"], H.SPLIT[name], src["cp"])
            val, _ = remap.map_barycentric(p2, tri, v2, q, qn)
        maps[name] = val
        out["methods"][name] = dict(time_s=time.perf_counter() - t0,
                                    vs_spline={k: H.stats((val - truth)[mk]) for k, mk in reg.items()})
    return out, truth, maps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--arrays", help="図に使う配列を書くフォルダ（Git の管理外に置く）")
    args = ap.parse_args()
    run = Path(args.run).resolve()
    plan = json.loads((run / "plan.json").read_text())
    arrays = Path(args.arrays) if args.arrays else None
    meshes = {mid: json.loads((run / "meshes" / mid / "mesh.json").read_text()) for mid in plan["meshes"]}
    keys = ("delta_deg", "n_around", "n_normal", "n_span", "wall_spacing", "nodes", "hexes", "fin_nodes", "fin_quads",
            "min_scaled_jacobian", "first_spacing", "rotated_from")
    out = dict(run=run.name, geometry=plan["geometry"], domain=plan["domain"], flow=plan["flow"], solver=plan["solver"],
               ranks=plan["execution"]["ranks"], meshes={k: {f: v.get(f) for f in keys} for k, v in meshes.items()},
               compute="numpy/scipy on CPU, single process (no PyTorch, no MPS)", pairs=[])
    for p in plan["pairs"]:
        r = H.analyze_pair(run, plan, p, arrays)
        r["spline_test"], truth, maps = spline_test(run, plan, p)
        if arrays is not None:
            np.savez_compressed(arrays / f"{p['source']}-spline.npz", truth=truth,
                                **{f"map_{m}": v for m, v in maps.items()})
        out["pairs"].append(r)
    json.dump(out, sys.stdout, ensure_ascii=False, indent=1)
    print()


if __name__ == "__main__":
    main()
