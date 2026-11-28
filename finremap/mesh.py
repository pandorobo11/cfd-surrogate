"""前縁と後縁に丸みを付けた全遊動翼単体の格子（SU2 形式）を、舵角を指定して生成する。

既定は四面体だけの格子（Euler 用）。boundary_layer を与えると、翼面にプリズム層を付ける（prism.py）。
element="hex" では、四面体の格子を Gmsh の細分（SubdivisionAlgorithm=2）で 6 面体だけの格子にする（Euler 用）。
四面体 1 個が 6 面体 4 個に、翼面の三角形 1 枚が四角形 3 枚になる。細分で足す節点は曲面の上に載せる。
rotate_su2 は、できた格子を計算領域の箱ごと舵軸まわりに回す。

翼は対称面 (y=0) に取り付ける。翼固定座標: x=翼弦, y=翼幅, z=翼厚。
翼型（翼弦で無次元化）: z = ±(a0 sqrt(xi (1 - xi)) + b xi (1 - xi))
  前縁半径と後縁半径はともに r/c = a0^2 / 2、b は最大翼厚比が thickness_ratio になるように決める。
  geometry.trailing_edge="sharp" の尖った後縁の翼型（sharp_coeffs を参照）は、structured.py の格子でだけ使う。
舵軸は y 軸に平行で (x, z) = (hinge_x, 0) を通る。舵角は y 軸まわりの右ねじ回転で、正のとき前縁が +z 側に上がる
（翼単体では一様流の迎角と等価）。

gmsh（pip install gmsh）が必要。境界の名前は fin（翼面）、sym（対称面）、far（遠方）。
"""
import json
from pathlib import Path

import numpy as np

GEOMETRY = dict(root_chord=1.0, tip_chord=0.5, span=0.8, tip_le_x=0.35, thickness_ratio=0.06,
                edge_radius_ratio=0.005, edge_zone=0.03, hinge_x=0.45)
DOMAIN = dict(x=[-2.0, 5.0], y_max=3.0, z=[-3.0, 3.0], h_far=0.5)


def thickness_coeffs(geom):
    """丸い後縁の翼型（trailing_edge="round"、既定）の係数 (a0, b)。z = a0 sqrt(xi (1 - xi)) + b xi (1 - xi)。"""
    a0 = float(np.sqrt(2.0 * geom["edge_radius_ratio"]))
    return a0, float(4.0 * (0.5 * geom["thickness_ratio"] - 0.5 * a0))  # xi=0.5 で最大（対称な翼型）


def sharp_coeffs(geom):
    """尖った後縁の翼型（trailing_edge="sharp"）の係数 (a0, b, c)。

    z = a0 sqrt(xi) (1 - xi) + b xi (1 - xi) + c xi^2 (1 - xi)。前縁半径は丸い後縁の翼型と同じ a0^2 / 2。
    b と c は、xi=0.5 で最大翼厚比 thickness_ratio になる（xi=0.5 で dz/dxi = 0）ように決める。
    後縁の半頂角は atan(a0 + b + c)（既定の翼型で 8.5°）。
    """
    a0 = float(np.sqrt(2.0 * geom["edge_radius_ratio"]))
    return a0, float(2.0 * geom["thickness_ratio"] - 3.0 * a0 / np.sqrt(2.0)), float(np.sqrt(2.0) * a0)


def trailing_edge(geom):
    te = geom.get("trailing_edge", "round")
    if te not in ("round", "sharp"):
        raise ValueError("geometry.trailing_edge は round か sharp")
    return te


def half_thickness(geom, xi):
    if trailing_edge(geom) == "sharp":
        a0, b, c = sharp_coeffs(geom)
        xi = np.clip(xi, 0.0, 1.0)
        return a0 * np.sqrt(xi) * (1.0 - xi) + (b + c * xi) * xi * (1.0 - xi)
    a0, b = thickness_coeffs(geom)
    return a0 * np.sqrt(np.clip(xi * (1.0 - xi), 0.0, None)) + b * xi * (1.0 - xi)


def planform(geom, y):
    """翼幅位置 y での (前縁の x, 翼弦長)。"""
    eta = np.asarray(y, float) / geom["span"]
    return geom["tip_le_x"] * eta, geom["root_chord"] + (geom["tip_chord"] - geom["root_chord"]) * eta


def ref_area(geom):
    return 0.5 * (geom["root_chord"] + geom["tip_chord"]) * geom["span"]


def generate(out_dir, delta_deg, geom=GEOMETRY, domain=DOMAIN, h_fin=0.012, h_edge=0.001, algo2d=6, threads=1,
             boundary_layer=None, reynolds=None, element="tet"):
    """格子を作り、out_dir に mesh.su2 と mesh.json を書く。mesh.json の内容を返す。

    boundary_layer（prism.BL_DEFAULTS の形の dict）を与えると、翼面にプリズム層を付けた格子を作る（prism.py）。
    翼面の三角形格子は、プリズム層がないときと同じものになる。
    element="hex" なら、四面体の格子を細分して 6 面体だけの格子にする（h_fin と h_edge は細分前の格子幅）。
    """
    if trailing_edge(geom) != "round":
        raise ValueError("尖った後縁（geometry.trailing_edge=sharp）は meshes.element=structured でだけ使える")
    if element not in ("tet", "hex"):
        raise ValueError(f"element は tet か hex: {element}")
    if element == "hex" and boundary_layer is not None:
        raise ValueError("element=hex とプリズム層は一緒に使えない")
    import gmsh

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        fin_s, edge_s = _occ_model(gmsh, delta_deg, geom, domain, h_fin, h_edge, algo2d, threads)
        if boundary_layer is not None:
            from . import prism

            gmsh.model.mesh.generate(2)
            xyz, tri = surface_triangles(gmsh, fin_s)
            info = prism.generate(out_dir / "mesh.su2", xyz, tri, delta_deg, geom, domain, h_fin, h_edge,
                                  boundary_layer, reynolds, threads)
            info = dict(delta_deg=delta_deg, h_fin=h_fin, h_edge=h_edge, algo2d=algo2d, threads=threads,
                        **info, gmsh=gmsh.__version__)
        elif element == "hex":
            info = _hex_mesh(gmsh, out_dir, delta_deg, fin_s, h_fin, h_edge, algo2d, threads)
        else:
            info = _tet_mesh(gmsh, out_dir, delta_deg, fin_s, h_fin, h_edge, algo2d, threads)
    finally:
        gmsh.finalize()
    (out_dir / "mesh.json").write_text(json.dumps(info, indent=1))
    return info


def surface_triangles(gmsh, surfaces):
    """生成した 2 次元格子から、指定した面の (節点座標 (N, 3), 三角形 (M, 3)) を取り出す。番号は詰め直す。"""
    tags, coords, _ = gmsh.model.mesh.getNodes()
    xyz_all = coords.reshape(-1, 3)
    pos = np.full(int(tags.max()) + 1, -1, dtype=np.int64)
    pos[tags.astype(np.int64)] = np.arange(len(tags))
    conn = np.concatenate([gmsh.model.mesh.getElements(2, s)[2][0] for s in surfaces]).astype(np.int64)
    used, inv = np.unique(pos[conn], return_inverse=True)
    return xyz_all[used], inv.reshape(-1, 3)


def _occ_model(gmsh, delta_deg, geom, domain, h_fin, h_edge, algo2d, threads):
    """OCC で翼を切り抜いた計算領域と格子幅の場を作る。(翼面の面番号, 縁まわりの面番号) を返す。"""
    zone = geom["edge_zone"]
    occ = gmsh.model.occ

    def section(y):
        x_le, chord = (float(v) for v in planform(geom, y))
        pt = lambda xi, sign: occ.addPoint(x_le + xi * chord, y, sign * float(half_thickness(geom, xi)) * chord)
        s = np.linspace(-np.sqrt(zone), np.sqrt(zone), 41)  # xi = s^2 で丸みを均等に標本化
        nose = [pt(v * v, np.sign(v)) for v in s]  # 前縁: 下面側 → 前縁 → 上面側
        tail = [pt(1.0 - v * v, -np.sign(v)) for v in s]  # 後縁: 上面側 → 後縁 → 下面側
        mid = zone + (1.0 - 2.0 * zone) * 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, 41)))
        up = [nose[-1]] + [pt(v, 1.0) for v in mid[1:-1]] + [tail[0]]
        lo = [tail[-1]] + [pt(v, -1.0) for v in mid[-2:0:-1]] + [nose[0]]
        return occ.addWire([occ.addSpline(nose), occ.addSpline(up), occ.addSpline(tail), occ.addSpline(lo)])

    fin = occ.addThruSections([section(0.0), section(geom["span"])], makeSolid=True, makeRuled=True)
    rad = np.radians(delta_deg)
    occ.rotate(fin, geom["hinge_x"], 0, 0, 0, 1, 0, rad)
    (x0, x1), (z0, z1), y1 = domain["x"], domain["z"], domain["y_max"]
    box = occ.addBox(x0, 0.0, z0, x1 - x0, y1, z1 - z0)
    fluid, _ = occ.cut([(3, box)], fin)
    occ.synchronize()

    fin_s, edge_s, sym_s, far_s = [], [], [], []
    tol = 1e-6
    for dim, tag in gmsh.model.getBoundary(fluid, oriented=False):
        bx0, by0, bz0, bx1, by1, bz1 = gmsh.model.getBoundingBox(dim, tag)
        outer = (abs(bx0 - bx1) < tol and min(abs(bx0 - x0), abs(bx0 - x1)) < tol) \
            or (abs(bz0 - bz1) < tol and min(abs(bz0 - z0), abs(bz0 - z1)) < tol) \
            or (abs(by0 - by1) < tol and abs(by0 - y1) < tol)
        if abs(by0) < tol and abs(by1) < tol:
            sym_s.append(tag)
        elif outer:
            far_s.append(tag)
        else:
            fin_s.append(tag)
            # 重心を翼固定座標に戻し、前縁・後縁まわりの面かどうかを判定する
            cx, cy, cz = occ.getCenterOfMass(dim, tag)
            xf = geom["hinge_x"] + np.cos(rad) * (cx - geom["hinge_x"]) - np.sin(rad) * cz
            x_le, chord = planform(geom, cy)
            xi = (xf - x_le) / chord
            if cy < geom["span"] - 1e-4 and (xi < zone or xi > 1.0 - zone):
                edge_s.append(tag)
    if not (len(sym_s) == 1 and len(far_s) == 5 and len(fin_s) == 5 and len(edge_s) == 2):
        raise RuntimeError(f"境界面の分類に失敗: sym {sym_s}, far {far_s}, fin {fin_s}, edge {edge_s}")
    gmsh.model.addPhysicalGroup(2, fin_s, name="fin")
    gmsh.model.addPhysicalGroup(2, sym_s, name="sym")
    gmsh.model.addPhysicalGroup(2, far_s, name="far")
    gmsh.model.addPhysicalGroup(3, [t for _, t in fluid], name="fluid")

    f = gmsh.model.mesh.field

    def threshold(surfaces, size_min, d_min):
        d = f.add("Distance")
        f.setNumbers(d, "SurfacesList", surfaces)
        f.setNumber(d, "Sampling", 200)
        t = f.add("Threshold")
        f.setNumber(t, "InField", d)
        f.setNumber(t, "SizeMin", size_min)
        f.setNumber(t, "SizeMax", domain["h_far"])
        f.setNumber(t, "DistMin", d_min)
        f.setNumber(t, "DistMax", 3.0)
        return t

    m = f.add("Min")
    f.setNumbers(m, "FieldsList", [threshold(fin_s, h_fin, 0.03), threshold(edge_s, h_edge, 0.002)])
    f.setAsBackgroundMesh(m)
    for name in ("MeshSizeExtendFromBoundary", "MeshSizeFromPoints", "MeshSizeFromCurvature"):
        gmsh.option.setNumber(f"Mesh.{name}", 0)
    gmsh.option.setNumber("Mesh.Algorithm", algo2d)
    gmsh.option.setNumber("Mesh.Algorithm3D", 10)
    gmsh.option.setNumber("Mesh.Optimize", 1)
    gmsh.option.setNumber("General.NumThreads", threads)
    return fin_s, edge_s


def _tet_mesh(gmsh, out_dir, delta_deg, fin_s, h_fin, h_edge, algo2d, threads):
    """四面体だけの格子（Euler 用。粘性計算では境界層を解像しない）。"""
    gmsh.model.mesh.generate(3)
    gmsh.write(str(out_dir / "mesh.su2"))

    tets = gmsh.model.mesh.getElementsByType(4)[0]
    fin_nodes, n_tri = set(), 0
    for s in fin_s:
        conn = gmsh.model.mesh.getElements(2, s)[2][0]
        n_tri += len(conn) // 3
        fin_nodes.update(conn.tolist())
    quality = gmsh.model.mesh.getElementQualities(tets.tolist(), "minSICN")
    info = dict(delta_deg=delta_deg, h_fin=h_fin, h_edge=h_edge, algo2d=algo2d, threads=threads,
                nodes=len(gmsh.model.mesh.getNodes()[0]), tets=len(tets), fin_nodes=len(fin_nodes),
                fin_triangles=n_tri, min_sicn=float(np.min(quality)), gmsh=gmsh.__version__)
    return info


def _hex_mesh(gmsh, out_dir, delta_deg, fin_s, h_fin, h_edge, algo2d, threads):
    """四面体の格子を細分した 6 面体だけの格子（Euler 用）。品質（minSICN）が 0 以下の要素があれば止める。"""
    gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 2)
    gmsh.model.mesh.generate(3)
    types = gmsh.model.mesh.getElementTypes(3)
    if list(types) != [5]:
        raise RuntimeError(f"6 面体以外の要素がある（Gmsh の要素型 {list(types)}）")
    hexes = gmsh.model.mesh.getElementsByType(5)[0]
    quality = gmsh.model.mesh.getElementQualities(hexes.tolist(), "minSICN")
    if quality.min() <= 0:
        raise RuntimeError(f"品質が 0 以下の 6 面体が {int((quality <= 0).sum())} 個ある（縁まわりの格子幅を細かくする）")
    gmsh.write(str(out_dir / "mesh.su2"))
    fin_nodes, n_quad = set(), 0
    for s in fin_s:
        types, _, conn = gmsh.model.mesh.getElements(2, s)
        if list(types) != [3]:
            raise RuntimeError(f"翼面に四角形以外の要素がある（Gmsh の要素型 {list(types)}）")
        n_quad += len(conn[0]) // 4
        fin_nodes.update(conn[0].tolist())
    return dict(delta_deg=delta_deg, h_fin=h_fin, h_edge=h_edge, algo2d=algo2d, threads=threads, element="hex",
                nodes=len(gmsh.model.mesh.getNodes()[0]), hexes=len(hexes), fin_nodes=len(fin_nodes),
                fin_quads=n_quad, min_sicn=float(quality.min()), sicn_p01=float(np.percentile(quality, 0.1)),
                gmsh=gmsh.__version__)


def rotate_su2(src, dst, angle_deg, hinge_x):
    """SU2 の格子（ASCII）の全節点を、舵軸（y 軸に平行、x=hinge_x、z=0）まわりに angle_deg 回して書く。

    要素と境界はそのまま写すので、翼・格子・箱の相対的な位置は元と同じになる。向きは舵角と同じ（y 軸まわりの
    右ねじ、正で前縁が +z 側に上がる）。y 座標は変わらないので、対称面 (y=0) はそのまま残る。(節点数, y=0 の節点数) を返す。
    """
    from .remap import rotate

    n = n_sym = None
    with open(src) as fin, open(dst, "w") as out:
        for line in fin:
            out.write(line)
            if line.startswith("NPOIN="):
                n = int(line.split("=")[1].split()[0])
                data = np.loadtxt([fin.readline() for _ in range(n)], ndmin=2)
                xyz = rotate(data[:, :3], [hinge_x, 0.0, 0.0], [0.0, 1.0, 0.0], angle_deg)
                y0 = data[:, 1] == 0.0
                xyz[y0, 1] = 0.0  # 対称面の節点は y=0 のまま（丸め誤差を残さない）
                n_sym = int(y0.sum())
                np.savetxt(out, np.column_stack([xyz, data[:, 3]]), fmt="%.17g %.17g %.17g %d")
    if n is None:
        raise RuntimeError(f"{src} に NPOIN がない")
    return n, n_sym
