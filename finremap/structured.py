"""翼端のない全遊動翼の構造格子（6 面体だけ、Euler 用）を、舵角を指定して生成する。

翼は y=0 から y=span まで通し、両端の面（y=0 と y=span）をどちらも対称面 sym にする。翼端はない
（翼を y=span の面で鏡に映して並べた、ジグザグの平面形が翼幅方向に無限に続く翼と同じ流れになる）。
翼型・平面形・舵軸は mesh.py と同じ。

各翼幅位置の断面 (x, z) で、翼型から円の遠方境界までを O 型の格子で埋め、翼幅方向に積み重ねる。
  翼型の点   θ を 0〜2π で等間隔に n_around 個取り、xi = (1 - cos θ)/2、
             z/c = a0 sin θ / 2 + b sin θ |sin θ| / 4（mesh.py の翼型を θ で書いたもの。前縁 θ=0、上面 0<θ<π、
             後縁 θ=π）。前縁と後縁の付近に点が集まる（翼面に沿う間隔は、縁で翼弦中央の約 a0 倍）。
             geometry.trailing_edge="sharp" では mesh.sharp_coeffs の翼型を同じ θ で書く（xi = sin^2(θ/2)）。
             後縁の 1 点で翼面が折れ、後縁の点からの格子線は上面と下面の二等分線（+x 向き）に出る。
             後縁の点に接する 6 面体は、翼面と格子線の角が 180° から後縁の半頂角を引いた角になる。
  遠方の点   中心 (center_x, 0)、半径 radius の円の上の点。向きは、円の (-cos θ, sin θ) と翼型の外向き法線を
             normal_blend : 1 - normal_blend で混ぜた向き。翼幅方向に一定（円柱）。翼型の法線は翼幅位置によらない
             （断面は翼弦で一様に拡大・縮小するだけ）。
  その間     2 境界のエルミート補間。翼面と円の両方で境界に直交し、壁からの間隔は等比（最初の間隔 wall_spacing）。
             両端の接線の大きさは、翼型の点と円の点の距離の tangent_scale 倍。
  翼幅方向   y を等間隔に n_span 個。翼面の点は前縁の後退とテーパーに沿い、遠方の点は y 方向にまっすぐ。

舵角 δ の格子は、翼固定で作った格子を、遠方の円ごと舵軸（y 軸に平行、x=hinge_x、z=0）まわりに δ 回す。
y 座標は変えないので、両端の対称面はそのまま平面に残る。

境界の名前は fin（翼面）、sym（y=0 と y=span）、far（遠方の円柱）。
"""
import json
from pathlib import Path

import numpy as np

from .mesh import planform, sharp_coeffs, thickness_coeffs, trailing_edge

DOMAIN = dict(radius=3.0, center_x=0.5)
SPEC = dict(n_around=384, n_normal=81, n_span=65, wall_spacing=5e-4, normal_blend=0.5, tangent_scale=0.75)


def airfoil(geom, n_around):
    """翼弦 1 の翼型の (X, Z, 外向き単位法線 (n, 2))。θ は 0 から等間隔。"""
    t = 2.0 * np.pi * np.arange(n_around) / n_around
    s = np.sin(t)
    X = 0.5 * (1.0 - np.cos(t))
    if trailing_edge(geom) == "sharp":
        # xi = sin^2(θ/2)、1 - xi = cos^2(θ/2)。上面（0<θ<π）で z>0、下面で z<0
        a0, b, c = sharp_coeffs(geom)
        sh, ch = np.sin(0.5 * t), np.cos(0.5 * t)
        Z = np.sign(s) * (a0 * sh * ch ** 2 + (b + c * sh ** 2) * sh ** 2 * ch ** 2)
        if not np.all(Z[1:n_around // 2] > 0):
            raise ValueError("尖った後縁の翼型の厚さが負になる（thickness_ratio と edge_radius_ratio を見直す）")
        # 後縁で接線が不連続なので、法線は前後の点の差から求める（後縁では上面と下面の二等分線の +x 向きになる）
        dX, dZ = np.roll(X, -1) - np.roll(X, 1), np.roll(Z, -1) - np.roll(Z, 1)
    else:
        a0, b = thickness_coeffs(geom)
        Z = 0.5 * a0 * s + 0.25 * b * s * np.abs(s)
        dX = 0.5 * s
        dZ = 0.5 * a0 * np.cos(t) + 0.5 * b * np.abs(s) * np.cos(t)
    n = np.stack([-dZ, dX], axis=1)  # θ が増える向きは時計回り（前縁 → 上面 → 後縁）なので、これが外向き
    return X, Z, n / np.linalg.norm(n, axis=1, keepdims=True), t


def normal_distribution(n_normal, first, length):
    """0 から 1 までの等比の分布（最初の間隔が first / length）。"""
    target = first / length
    lo, hi = 1.0 + 1e-9, 2.0
    for _ in range(200):
        r = 0.5 * (lo + hi)
        if (r - 1.0) / (r ** (n_normal - 1) - 1.0) > target:
            lo = r
        else:
            hi = r
    r = 0.5 * (lo + hi)
    return (r ** np.arange(n_normal) - 1.0) / (r ** (n_normal - 1) - 1.0), r


def points(geom, domain, spec, delta_deg):
    """節点の座標 (n_span, n_normal, n_around, 3) と等比の公比。"""
    na, nn, ns = spec["n_around"], spec["n_normal"], spec["n_span"]
    X, Z, nrm, t = airfoil(geom, na)
    eta, ratio = normal_distribution(nn, spec["wall_spacing"], domain["radius"])
    R, xc = domain["radius"], domain["center_x"]
    w = spec["normal_blend"]
    d = (1.0 - w) * np.stack([-np.cos(t), np.sin(t)], axis=1) + w * nrm
    phi = np.arctan2(d[:, 1], d[:, 0])
    if not np.all(np.diff(np.unwrap(phi)) < 0):
        raise RuntimeError("遠方の円の点が翼型の点と同じ順に並ばない（normal_blend を見直す）")
    nC = np.stack([np.cos(phi), np.sin(phi)], axis=1)
    C = np.array([xc, 0.0]) + R * nC
    h1 = 2 * eta ** 3 - 3 * eta ** 2 + 1
    h2 = 1 - h1
    h3 = eta ** 3 - 2 * eta ** 2 + eta
    h4 = eta ** 3 - eta ** 2
    y = geom["span"] * np.arange(ns) / (ns - 1)
    out = np.empty((ns, nn, na, 3))
    for k, yk in enumerate(y):
        x_le, chord = (float(v) for v in planform(geom, yk))
        S = np.stack([x_le + chord * X, chord * Z], axis=1)
        T = spec["tangent_scale"] * np.linalg.norm(C - S, axis=1)[:, None]
        P = (h1[:, None, None] * S + h2[:, None, None] * C
             + h3[:, None, None] * T * nrm + h4[:, None, None] * T * nC)  # (nn, na, 2)
        out[k, :, :, 0] = P[..., 0]
        out[k, :, :, 1] = yk
        out[k, :, :, 2] = P[..., 1]
    if delta_deg:
        rad = np.radians(delta_deg)
        dx, dz = out[..., 0] - geom["hinge_x"], out[..., 2].copy()
        # y 軸まわりの右ねじ回転（正で前縁が +z 側に上がる）
        out[..., 0] = geom["hinge_x"] + np.cos(rad) * dx + np.sin(rad) * dz
        out[..., 2] = -np.sin(rad) * dx + np.cos(rad) * dz
    return out, ratio


def connectivity(spec):
    """6 面体と境界の四角形の節点番号。節点番号は (k, j, i) = (翼幅, 壁からの番号, 翼型に沿う番号) の順。"""
    na, nn, ns = spec["n_around"], spec["n_normal"], spec["n_span"]
    idx = np.arange(ns * nn * na).reshape(ns, nn, na)
    ip = np.roll(idx, -1, axis=2)  # i+1（翼型に沿って一周でつながる）

    def quad(a, b):  # 面 (a の i, a の i+1, b の i+1, b の i)
        return np.stack([a, np.roll(a, -1, axis=-1), np.roll(b, -1, axis=-1), b], axis=-1).reshape(-1, 4)

    lo = np.stack([idx[:-1, :-1], idx[:-1, 1:], ip[:-1, 1:], ip[:-1, :-1]], axis=-1)  # 体積が正になる順
    hexes = np.concatenate([lo, lo + nn * na], axis=-1).reshape(-1, 8)
    fin = quad(idx[:-1, 0], idx[1:, 0])
    far = quad(idx[:-1, -1], idx[1:, -1])[:, ::-1]
    sym = np.concatenate([quad(idx[0, :-1], idx[0, 1:]), quad(idx[-1, :-1], idx[-1, 1:])[:, ::-1]])
    return hexes, dict(fin=fin, sym=sym, far=far)


HEX_CORNERS = [(0, 1, 3, 4), (1, 2, 0, 5), (2, 3, 1, 6), (3, 0, 2, 7),
               (4, 7, 5, 0), (5, 4, 6, 1), (6, 5, 7, 2), (7, 6, 4, 3)]


def scaled_jacobians(xyz, hexes):
    """各 6 面体の 8 つの角の、規格化したヤコビアン（3 辺の単位ベクトルの三重積）の最小値。"""
    P = xyz[hexes]
    out = np.full(len(hexes), np.inf)
    for c, a, b, d in HEX_CORNERS:
        e = [P[:, a] - P[:, c], P[:, b] - P[:, c], P[:, d] - P[:, c]]
        e = [v / np.linalg.norm(v, axis=1, keepdims=True) for v in e]
        out = np.minimum(out, np.einsum("ij,ij->i", np.cross(e[0], e[1]), e[2]))
    return out


def write_su2(path, xyz, hexes, markers):
    with open(path, "w") as f:
        f.write(f"NDIME= 3\nNELEM= {len(hexes)}\n")
        np.savetxt(f, np.column_stack([np.full(len(hexes), 12), hexes, np.arange(len(hexes))]), fmt="%d")
        f.write(f"NPOIN= {len(xyz)}\n")
        np.savetxt(f, np.column_stack([xyz, np.arange(len(xyz))]), fmt="%.17g %.17g %.17g %d")
        f.write(f"NMARK= {len(markers)}\n")
        for name, q in markers.items():
            f.write(f"MARKER_TAG= {name}\nMARKER_ELEMS= {len(q)}\n")
            np.savetxt(f, np.column_stack([np.full(len(q), 9), q]), fmt="%d")


def generate(out_dir, delta_deg, geom, domain, spec):
    """格子を作り、out_dir に mesh.su2 を書く。mesh.json に書く内容を返す。

    6 面体の角の規格化したヤコビアンが 0 以下のもの（裏返った要素）があれば止める。
    """
    spec = {**SPEC, **spec}
    domain = {**DOMAIN, **domain}
    if spec["n_around"] % 2:
        raise ValueError("n_around は偶数（後縁 θ=π に点を置く）")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    grid, ratio = points(geom, domain, spec, delta_deg)
    xyz = grid.reshape(-1, 3)
    hexes, markers = connectivity(spec)
    sj = scaled_jacobians(xyz, hexes)
    if sj.min() <= 0:
        raise RuntimeError(f"裏返った 6 面体が {int((sj <= 0).sum())} 個ある（wall_spacing か radius を見直す）")
    wall = grid[:, 1] - grid[:, 0]
    write_su2(out_dir / "mesh.su2", xyz, hexes, markers)
    fin_nodes = np.unique(markers["fin"])
    return dict(delta_deg=delta_deg, element="structured", **spec, domain=domain, normal_ratio=float(ratio),
                nodes=len(xyz), hexes=len(hexes), fin_nodes=len(fin_nodes), fin_quads=len(markers["fin"]),
                min_scaled_jacobian=float(sj.min()), scaled_jacobian_p01=float(np.percentile(sj, 0.1)),
                first_spacing=dict(min=float(np.linalg.norm(wall, axis=-1).min()),
                                   max=float(np.linalg.norm(wall, axis=-1).max())))


def write(out_dir, delta_deg, geom, domain, spec):
    info = generate(out_dir, delta_deg, geom, domain, spec)
    (Path(out_dir) / "mesh.json").write_text(json.dumps(info, indent=1))
    return info
