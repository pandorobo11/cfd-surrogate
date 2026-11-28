"""四角形の表面格子（ヘキサ格子の壁面）の節点値の補間を、解析的な場で比べる。

比べる手法（どれも節点値を補間先の点へ運ぶ）:
  D02     対角線 0-2 で 2 枚の三角形に分け、三角形への最近接点の重心座標で補間する（vtu.Mesh.triangles と同じ）
  D13     対角線 1-3 で分ける
  SHORT   四角形ごとに短いほうの対角線で分ける
  CENTER  中心に 4 頂点の平均の位置と値を持つ点を足し、4 枚の三角形に分ける
  BILIN   双一次の面への最近接点を求め、双一次の形状関数で補間する（remap.map_bilinear）

試験:
  A. 平面 [0,1]^2 の四角形格子（規則的、面内で乱した、細長い）。投影距離は 0 なので、補間の誤差だけが出る。
  C. 二重に曲がった面 z = 0.4 sin(2x+1) sin(2y+0.5) に節点を置いた四角形格子（ねじれた四角形）。問い合わせる点は
     本当の面の上に置くので、誤差には面の表し方の違い（三角形 2 枚か双一次の面か）も入る。
  B. 全遊動翼（11 月 14 日と同じ形状）の側面を、翼弦方向に一周・翼幅方向に並べた構造格子で覆った四角形格子。
     元格子 3 種類から、節点の位置をずらした別の格子（補間先）の節点へ補間する。

使い方（リポジトリの直下で）:
  python3 docs/reports/20261126-quad-node-remap/quad_remap.py docs/reports/20261126-quad-node-remap \
      > docs/reports/20261126-quad-node-remap/summary.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from finremap import remap  # noqa: E402
from finremap.mesh import GEOMETRY, half_thickness, planform  # noqa: E402

METHODS = ["D02", "D13", "SHORT", "CENTER", "BILIN"]
SPLIT = dict(D02="diag02", D13="diag13", SHORT="short", CENTER="center")


def map_all(pts, quads, values, query, qn=None):
    """全手法で補間する。{手法: (値, 投影距離, 足の位置, 時間)}。"""
    out = {}
    for m in METHODS:
        t0 = time.perf_counter()
        if m == "BILIN":
            val, dist, idx, w = remap.map_bilinear(pts, quads, values, query, qn, return_index=True)
            foot = np.einsum("nj,njd->nd", w, pts[quads[idx]])
        else:
            p2, tri, v2, _ = remap.split_quads(pts, quads, SPLIT[m], values)
            val, dist, idx, w = remap.map_barycentric(p2, tri, v2, query, qn, return_index=True)
            foot = np.einsum("nj,njd->nd", w, p2[tri[idx]])
        out[m] = (val, dist, foot, time.perf_counter() - t0)
    return out


def stats(err):
    err = err[np.isfinite(err)]
    return dict(rms=float(np.sqrt(np.mean(err ** 2))), max=float(np.abs(err).max()))


# ---------------------------------------------------------------- A. 平面

def plane_grid(nx, ny, seed=None, jitter=0.3):
    x, y = np.meshgrid(np.linspace(0, 1, nx), np.linspace(0, 1, ny), indexing="ij")
    if seed is not None:
        rng = np.random.default_rng(seed)
        x[1:-1, 1:-1] += rng.uniform(-jitter, jitter, (nx - 2, ny - 2)) / (nx - 1)
        y[1:-1, 1:-1] += rng.uniform(-jitter, jitter, (nx - 2, ny - 2)) / (ny - 1)
    pts = np.stack([x.ravel(), y.ravel(), np.zeros(x.size)], axis=1)
    i = np.arange(nx * ny).reshape(nx, ny)
    return pts, np.stack([i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel()], 1)


def plane_field(p):
    """平面の試験の場。混合微分 f_xy を持つ。"""
    return np.sin(6.0 * p[:, 0] + 1.0) * np.cos(5.0 * p[:, 1])


PLANE_CASES = [
    dict(id="A-r10", kind="規則的", nx=11, ny=11),
    dict(id="A-r20", kind="規則的", nx=21, ny=21),
    dict(id="A-r40", kind="規則的", nx=41, ny=41),
    dict(id="A-r80", kind="規則的", nx=81, ny=81),
    dict(id="A-j20", kind="面内で乱した", nx=21, ny=21, seed=1),
    dict(id="A-j40", kind="面内で乱した", nx=41, ny=41, seed=2),
    dict(id="A-j80", kind="面内で乱した", nx=81, ny=81, seed=3),
    dict(id="A-a8", kind="細長い（縦横比 8）", nx=81, ny=11),
]


def plane_tests(n_query=200000):
    q = np.random.default_rng(0).uniform(0, 1, (n_query, 3)) * [1, 1, 0]
    exact = plane_field(q)
    rows, curves = [], {}
    for c in PLANE_CASES:
        pts, quads = plane_grid(c["nx"], c["ny"], c.get("seed"))
        res = map_all(pts, quads, plane_field(pts), q)
        row = dict(case=c["id"], kind=c["kind"], nx=c["nx"] - 1, ny=c["ny"] - 1, quads=len(quads))
        for m in METHODS:
            row[m] = stats(res[m][0] - exact)
        row["D02_minus_D13"] = stats(res["D02"][0] - res["D13"][0])
        rows.append(row)
    return rows


# ---------------------------------------------------------------- C. 曲がった面（ねじれた四角形）

def curved_z(x, y):
    return 0.4 * np.sin(2.0 * x + 1.0) * np.sin(2.0 * y + 0.5)


def curved_field(p):
    """曲がった面の試験の場。4z の項で、面の表し方の違い（法線方向のずれ）も誤差に出る。"""
    return np.sin(6.0 * p[:, 0] + 1.0) * np.cos(5.0 * p[:, 1]) + 4.0 * p[:, 2]


CURVED_CASES = [
    dict(id="C-r10", kind="規則的", n=11), dict(id="C-r20", kind="規則的", n=21), dict(id="C-r40", kind="規則的", n=41),
    dict(id="C-j10", kind="面内で乱した", n=11, seed=11), dict(id="C-j20", kind="面内で乱した", n=21, seed=12),
    dict(id="C-j40", kind="面内で乱した", n=41, seed=13),
]


def curved_tests(n_query=200000):
    rng = np.random.default_rng(0)
    q = rng.uniform(0.02, 0.98, (n_query, 3))
    q[:, 2] = curved_z(q[:, 0], q[:, 1])
    exact = curved_field(q)
    rows = []
    for c in CURVED_CASES:
        pts, quads = plane_grid(c["n"], c["n"], c.get("seed"))
        pts[:, 2] = curved_z(pts[:, 0], pts[:, 1])
        res = map_all(pts, quads, curved_field(pts), q)
        row = dict(case=c["id"], kind=c["kind"], n=c["n"] - 1, quads=len(quads), shape=quad_shape(pts, quads))
        for m in METHODS:
            val, dist, foot, sec = res[m]
            row[m] = dict(stats(val - exact), foot=stats(val - curved_field(foot)),
                          dist_median=float(np.median(dist)), dist_max=float(dist.max()))
        row["D02_minus_D13"] = stats(res["D02"][0] - res["D13"][0])
        rows.append(row)
    return rows


# ---------------------------------------------------------------- B. 翼の側面

def fin_quad_surface(geom, n_theta, n_span, shift=0.0, jitter=0.0, seed=0):
    """翼の側面の四角形格子。翼弦方向は θ で一周（xi = (1+cos θ)/2、前縁・後縁に集まる）、翼幅方向は等間隔。

    jitter を与えると、内部の行の節点を θ と翼幅方向に、間隔の ±jitter 倍だけ乱す（ゆがんだ・ねじれた四角形）。
    翼根 (y=0) と翼端 (y=span) で開いた面になる。四角形の向きは外向き。
    """
    dth = 2 * np.pi / n_theta
    th = (np.arange(n_theta) + shift) * dth
    eta = np.linspace(0, 1, n_span)
    TH, ETA = np.meshgrid(th, eta, indexing="ij")
    if jitter:
        rng = np.random.default_rng(seed)
        TH = TH + rng.uniform(-jitter, jitter, TH.shape) * dth
        ETA[:, 1:-1] += rng.uniform(-jitter, jitter, (n_theta, n_span - 2)) / (n_span - 1)
    y = ETA * geom["span"]
    x_le, chord = planform(geom, y)
    xi = 0.5 * (1 + np.cos(TH))
    z = np.sign(np.sin(TH)) * half_thickness(geom, xi) * chord
    pts = np.stack([(x_le + xi * chord).ravel(), y.ravel(), z.ravel()], axis=1)
    i = np.arange(n_theta * n_span).reshape(n_theta, n_span)
    ip = np.roll(i, -1, axis=0)
    quads = np.stack([i[:, :-1].ravel(), i[:, 1:].ravel(), ip[:, 1:].ravel(), ip[:, :-1].ravel()], 1)
    cen = pts[quads].mean(axis=1)
    nrm = np.cross(pts[quads[:, 2]] - pts[quads[:, 0]], pts[quads[:, 3]] - pts[quads[:, 1]])
    xl, ch = planform(geom, cen[:, 1])
    inward = np.sum(nrm * (cen - np.stack([xl + 0.5 * ch, cen[:, 1], 0 * ch], 1)), axis=1) < 0
    if inward.mean() > 0.5:
        quads = quads[:, ::-1]
    return pts, quads, xi.ravel()


def fin_fields():
    return {"phi1": lambda p: np.sin(5.0 * p[:, 0]) * np.cos(3.0 * p[:, 1]) + 8.0 * p[:, 2],
            "phi2": lambda p: np.sin(15.0 * p[:, 0]) * np.cos(12.0 * p[:, 1])}


FIN_TARGET = dict(id="T", n_theta=331, n_span=53, shift=0.37)
FIN_SOURCES = [
    dict(id="B-iso", kind="翼弦方向 400・翼幅方向 100", n_theta=400, n_span=100),
    dict(id="B-span20", kind="翼幅方向を 20 に粗くした（細長い四角形）", n_theta=400, n_span=20),
    dict(id="B-jit", kind="B-iso の節点を間隔の ±25% 乱した", n_theta=400, n_span=100, jitter=0.25, seed=5),
]


def quad_shape(pts, quads):
    """四角形のねじれ（対角線どうしの距離 / 平均の辺の長さ）と縦横比（長い辺 / 短い辺）。"""
    P = pts[quads]
    d1, d2 = P[:, 2] - P[:, 0], P[:, 3] - P[:, 1]
    n = np.cross(d1, d2)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    warp = np.abs(np.sum((P[:, 1] - P[:, 0]) * n, axis=1))
    edges = np.linalg.norm(P - np.roll(P, -1, axis=1), axis=2)
    warp /= edges.mean(axis=1)
    aspect = edges.max(axis=1) / edges.min(axis=1)
    return dict(warp_median=float(np.median(warp)), warp_max=float(warp.max()),
                aspect_median=float(np.median(aspect)), aspect_max=float(aspect.max()))


def fin_tests(geom, save=None):
    tp, tq, txi = fin_quad_surface(geom, FIN_TARGET["n_theta"], FIN_TARGET["n_span"], FIN_TARGET["shift"])
    _, ttri, _, _ = remap.split_quads(tp, tq, "diag02")
    qn = remap.node_normals(tp, ttri)
    edge = (txi < geom["edge_zone"]) | (txi > 1 - geom["edge_zone"])
    regions = dict(all=np.ones(len(tp), bool), edge=edge, rest=~edge)
    target = dict(nodes=len(tp), quads=len(tq), **quad_shape(tp, tq))
    rows, saved = [], {}
    for c in FIN_SOURCES:
        sp, sq, _ = fin_quad_surface(geom, c["n_theta"], c["n_span"], jitter=c.get("jitter", 0.0),
                                     seed=c.get("seed", 0))
        row = dict(case=c["id"], kind=c["kind"], nodes=len(sp), quads=len(sq), shape=quad_shape(sp, sq))
        for fname, f in fin_fields().items():
            res = map_all(sp, sq, f(sp), tp, qn)
            for m in METHODS:
                val, dist, foot, sec = res[m]
                r = row.setdefault(m, {})
                r["time_s"] = r.get("time_s", 0.0) + sec
                r["dist_median"], r["dist_max"] = float(np.median(dist)), float(dist.max())
                r["not_found"] = int(np.sum(~np.isfinite(dist)))
                for reg, mask in regions.items():
                    r[f"{fname}_{reg}"] = stats((val - f(tp))[mask])  # 補間先の節点の値との差（形の違いを含む）
                    r[f"{fname}_{reg}_foot"] = stats((val - f(foot))[mask])  # 投影した点の値との差（補間だけ）
                if fname == "phi1" and c["id"] == "B-span20":
                    saved[m] = val - f(tp)
            for reg, mask in regions.items():
                row.setdefault("D02_minus_D13", {})[f"{fname}_{reg}"] = stats((res["D02"][0] - res["D13"][0])[mask])
        # Gauss-Newton の反復回数による差（8 回と 30 回）
        f = fin_fields()["phi1"]
        v8, _ = remap.map_bilinear(sp, sq, f(sp), tp, qn, iters=8)
        v30, _ = remap.map_bilinear(sp, sq, f(sp), tp, qn, iters=30)
        row["BILIN_iter8_vs_30_max"] = float(np.abs(v8 - v30).max())
        # 候補を中心が近い 24 個に固定した場合（11 月 25 日までの map_barycentric）に見落とす点の数
        _, tri02, _, _ = remap.split_quads(sp, sq, "diag02")
        miss = {}
        for m, fn, cells in [("D02", remap.map_barycentric, tri02), ("BILIN", remap.map_bilinear, sq)]:
            _, d_full = fn(sp, cells, f(sp), tp, qn)
            _, d_24 = fn(sp, cells, f(sp), tp, qn, k_max=24)
            miss[m] = dict(nodes=int(np.sum(d_24 > d_full + 1e-12)), dist_max_k24=float(d_24.max()),
                           dist_max=float(d_full.max()))
        row["fixed_k24_misses"] = miss
        rows.append(row)
    if save is not None:
        np.savez_compressed(save, tp=tp, tq=tq, txi=txi, **saved)
    return target, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("figdir", nargs="?", help="図を書くフォルダ（省略すると図を書かない）")
    args = ap.parse_args()
    geom = dict(GEOMETRY)
    t0 = time.perf_counter()
    plane = plane_tests()
    curved = curved_tests()
    target, fin = fin_tests(geom, save=None)
    out = dict(
        conditions=dict(
            plane=dict(field="sin(6x+1) cos(5y)", queries=200000, query_seed=0, jitter="interior nodes ±0.3 spacing"),
            curved=dict(surface="z = 0.4 sin(2x+1) sin(2y+0.5)", field="sin(6x+1) cos(5y) + 4z", queries=200000,
                        query_region="x, y in [0.02, 0.98], on the true surface", query_seed=0),
            fin=dict(geometry=geom, target=dict(FIN_TARGET, **target), sources=FIN_SOURCES,
                     fields={"phi1": "sin(5x) cos(3y) + 8z", "phi2": "sin(15x) cos(12y)"},
                     edge_zone=geom["edge_zone"], k=24, min_cos=0.0, bilinear_iters=8,
                     query_normals="target node normals (area-weighted, diag02 split)"),
            compute="numpy/scipy on CPU, single process (no PyTorch, no MPS)"),
        plane=plane, curved=curved, fin=fin, total_time_s=time.perf_counter() - t0)
    if args.figdir:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import figures
        figures.make(Path(args.figdir), plane, curved, geom)
    json.dump(out, sys.stdout, ensure_ascii=False, indent=1)
    print()


if __name__ == "__main__":
    main()
