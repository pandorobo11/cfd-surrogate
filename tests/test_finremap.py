import json

import numpy as np
import pytest

from finremap import parts, remap, workflow
from finremap.vtu import Mesh, read_vtu, triangle_mesh, write_vtu


def grid(nx, ny, z=0.0, x0=0.0, seed=None):
    """[x0, x0+1] x [0, 1] の平面を三角形に分けた格子。seed を与えると内部の節点を乱す。"""
    x, y = np.meshgrid(np.linspace(0, 1, nx), np.linspace(0, 1, ny), indexing="ij")
    if seed is not None:
        rng = np.random.default_rng(seed)
        x[1:-1, 1:-1] += rng.uniform(-0.3, 0.3, (nx - 2, ny - 2)) / (nx - 1)
        y[1:-1, 1:-1] += rng.uniform(-0.3, 0.3, (nx - 2, ny - 2)) / (ny - 1)
    pts = np.stack([x.ravel() + x0, y.ravel(), np.full(x.size, z)], axis=1)
    i = np.arange(nx * ny).reshape(nx, ny)
    a, b, c, d = i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel()
    return pts, np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])


def test_vtu_roundtrip(tmp_path):
    pts, tri = grid(4, 3)
    mesh = triangle_mesh(pts, tri, dict(Cp=np.arange(len(pts), dtype=np.float32), V=pts * 2.0),
                         dict(Part=np.arange(len(tri), dtype=np.int32)))
    write_vtu(tmp_path / "a.vtu", mesh)
    back = read_vtu(tmp_path / "a.vtu")
    assert np.array_equal(back.points, pts) and np.array_equal(back.triangles()[0], tri)
    assert np.array_equal(back.point_data["Cp"], mesh.point_data["Cp"]) and back.point_data["V"].shape == (len(pts), 3)
    assert np.array_equal(back.cell_data["Part"], np.arange(len(tri)))


def test_quads_are_split():
    pts = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    mesh = Mesh(pts, np.arange(4), np.array([4]), np.array([9]))
    tri, cell = mesh.triangles()
    assert tri.tolist() == [[0, 1, 2], [0, 2, 3]] and cell.tolist() == [0, 0]


@pytest.mark.parametrize("mode", ["ascii", "binary", "appended"])
@pytest.mark.parametrize("compress", [False, True])
@pytest.mark.parametrize("header", ["UInt32", "UInt64"])
@pytest.mark.parametrize("encode_appended", [False, True])
def test_reads_files_written_by_vtk(tmp_path, mode, compress, header, encode_appended):
    vtk = pytest.importorskip("vtk")
    from vtk.util.numpy_support import numpy_to_vtk

    if mode != "appended" and encode_appended:
        pytest.skip("appended 以外では意味がない")
    pts, tri = grid(7, 5, seed=0)
    cp = np.sin(pts[:, 0] * 3) + pts[:, 1]
    g = vtk.vtkUnstructuredGrid()
    p = vtk.vtkPoints()
    p.SetData(numpy_to_vtk(pts, deep=True))
    g.SetPoints(p)
    for t in tri:
        g.InsertNextCell(vtk.VTK_TRIANGLE, 3, [int(v) for v in t])
    arr = numpy_to_vtk(cp, deep=True)
    arr.SetName("Cp")
    g.GetPointData().AddArray(arr)
    w = vtk.vtkXMLUnstructuredGridWriter()
    w.SetFileName(str(tmp_path / "v.vtu"))
    w.SetInputData(g)
    {"ascii": w.SetDataModeToAscii, "binary": w.SetDataModeToBinary, "appended": w.SetDataModeToAppended}[mode]()
    w.SetEncodeAppendedData(encode_appended)
    w.SetCompressorTypeToZLib() if compress else w.SetCompressorTypeToNone()
    w.SetHeaderTypeToUInt32() if header == "UInt32" else w.SetHeaderTypeToUInt64()
    assert w.Write() == 1
    mesh = read_vtu(tmp_path / "v.vtu")
    assert np.allclose(mesh.points, pts, atol=1e-12) and np.array_equal(mesh.triangles()[0], tri)
    assert np.allclose(mesh.point_data["Cp"], cp, atol=1e-12)


def test_rotate():
    assert np.allclose(remap.rotate([[1.0, 0, 0]], [0, 0, 0], [0, 1, 0], 90), [[0, 0, -1]])  # 前縁側 (x<軸) は +z へ
    pts = np.random.default_rng(0).normal(size=(20, 3))
    there = remap.rotate(pts, [0.4, 0.1, -0.2], [1, 2, 3], 37.0)
    assert np.allclose(remap.rotate(there, [0.4, 0.1, -0.2], [1, 2, 3], -37.0), pts)
    assert np.allclose(np.linalg.norm(there - [0.4, 0.1, -0.2], axis=1), np.linalg.norm(pts - [0.4, 0.1, -0.2], axis=1))


def test_barycentric_is_exact_for_linear_fields():
    src_p, src_t = grid(9, 7, seed=1)
    qry_p, _ = grid(13, 11, seed=2)
    field = lambda p: 2.0 * p[:, 0] - 3.0 * p[:, 1] + 0.5
    val, dist = remap.map_barycentric(src_p, src_t, field(src_p), qry_p)
    assert np.allclose(val, field(qry_p), atol=1e-12) and dist.max() < 1e-12
    assert np.abs(remap.map_nearest(src_p, field(src_p), qry_p) - field(qry_p)).max() > 0.05


def test_normal_check_picks_the_right_side_of_a_thin_plate():
    top_p, top_t = grid(6, 6, z=+1e-4)
    bot_p, bot_t = grid(6, 6, z=-1e-4)
    pts = np.concatenate([top_p, bot_p])
    tri = np.concatenate([top_t, bot_t[:, [0, 2, 1]] + len(top_p)])  # 下面は法線を -z に向ける
    values = np.concatenate([np.ones(len(top_p)), -np.ones(len(bot_p))])
    q = np.array([[0.31, 0.47, -5e-5]])  # 上面の点だが、下面のほうが近い位置にある
    assert remap.map_barycentric(pts, tri, values, q)[0][0] == pytest.approx(-1.0)
    assert remap.map_barycentric(pts, tri, values, q, np.array([[0, 0, 1.0]]))[0][0] == pytest.approx(1.0)


def test_point_with_only_back_faces_is_nan_and_left_out_of_forces():
    pts, tri = grid(6, 6)
    q = np.array([[0.31, 0.47, 0.0], [0.62, 0.15, 0.0]])
    qn = np.array([[0, 0, 1.0], [0, 0, -1.0]])  # 2 点目は法線が逆向きなので、どの三角形も裏面になる
    val, dist = remap.map_barycentric(pts, tri, np.ones(len(pts)), q, qn)
    assert val[0] == pytest.approx(1.0) and np.isnan(val[1]) and np.isinf(dist[1])
    cp = np.ones(len(pts))
    cp[0] = np.nan
    f, _ = remap.integrate_forces(pts, tri, cp, 1.0, [0.0, 0.0, 0.0])
    kept = tri[np.isfinite(cp[tri]).all(axis=1)]
    assert np.all(np.isfinite(f)) and abs(f[2]) == pytest.approx(remap.face_normals_areas(pts, kept)[1].sum())


def test_forces_on_a_flat_plate():
    pts, tri = grid(5, 5)
    f, m = remap.integrate_forces(pts, tri, np.ones(len(pts)), 1.0, [0.5, 0.5, 0.0])
    assert np.allclose(f, [0, 0, -1]) and np.allclose(m, 0, atol=1e-12)  # 法線 +z の面に Cp=1


def test_barycentric_maps_vector_components():
    src_p, src_t = grid(9, 7, seed=1)
    qry_p, _ = grid(13, 11, seed=2)
    field = lambda p: np.stack([2.0 * p[:, 0] - 3.0 * p[:, 1], 0.5 + p[:, 1], -p[:, 0]], axis=1)
    val, _ = remap.map_barycentric(src_p, src_t, field(src_p), qry_p)
    assert val.shape == (len(qry_p), 3) and np.allclose(val, field(qry_p), atol=1e-12)
    back, dist = remap.map_barycentric(src_p, src_t, field(src_p), qry_p[:2], np.array([[0, 0, 1.0], [0, 0, -1.0]]))
    assert np.allclose(back[0], field(qry_p[:1])[0]) and np.isnan(back[1]).all() and np.isinf(dist[1])


def test_rotated_vector_field_is_recovered():
    """舵角を付けた面の接線ベクトルは、座標と同じ回転を成分にもかけると、基準の面の値に戻る。"""
    ref_p, _ = grid(13, 11, seed=2)
    src_p, src_t = grid(9, 7, seed=1)
    field = lambda p: np.stack([1.0 + p[:, 1], 0.2 * p[:, 0], np.zeros(len(p))], axis=1)  # z=0 の面の接線ベクトル
    origin, axis, delta = [0.45, 0.0, 0.0], [0, 1, 0], 10.0
    moved_p = remap.rotate(src_p, origin, axis, delta)
    moved_v = remap.rotate_vectors(field(src_p), axis, delta)
    assert np.allclose(np.linalg.norm(moved_v, axis=1), np.linalg.norm(field(src_p), axis=1))
    back_p = remap.rotate(moved_p, origin, axis, -delta)
    good, _ = remap.map_barycentric(back_p, src_t, remap.rotate_vectors(moved_v, axis, -delta), ref_p)
    bad, _ = remap.map_barycentric(back_p, src_t, moved_v, ref_p)
    assert np.allclose(good, field(ref_p), atol=1e-12)
    assert np.abs(bad - field(ref_p))[:, 2].max() > 0.1  # 成分を回さないと、法線方向の成分が残る


def test_tangent_project_removes_the_normal_component():
    rng = np.random.default_rng(3)
    v, n = rng.normal(size=(30, 3)), rng.normal(size=(30, 3))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    t = remap.tangent_project(v, n)
    assert np.allclose(np.sum(t * n, axis=1), 0, atol=1e-12) and np.allclose(remap.tangent_project(t, n), t)


def test_friction_on_a_flat_plate():
    pts, tri = grid(5, 5)
    cf = np.tile([0.01, 0.0, 0.0], (len(pts), 1))
    f, m = remap.integrate_friction(pts, tri, cf, 0.5, [0.5, 0.5, 0.0])
    assert np.allclose(f, [0.02, 0, 0]) and np.allclose(m, 0, atol=1e-12)  # 面積 1 に一様な Cf、基準面積 0.5
    assert np.allclose(remap.integrate_friction(pts, tri[:, [0, 2, 1]], cf, 0.5, [0.5, 0.5, 0.0])[0], f)  # 向きに依存しない
    f2, m2 = remap.integrate_friction(pts, tri, cf, 1.0, [0.5, 0.0, 0.0])
    assert np.allclose(m2, [0, 0, -0.005])  # y=0.5 に働く +x 向きの力の、y=0 まわりのモーメント
    cf[0] = np.nan
    kept = tri[np.isfinite(cf[tri]).all(axis=(1, 2))]
    assert remap.integrate_friction(pts, tri, cf, 1.0, [0, 0, 0])[0][0] == pytest.approx(
        0.01 * remap.face_normals_areas(pts, kept)[1].sum())


def two_part_mesh(angle):
    """離れた 2 枚の面。2 枚目だけを軸 (x=2.5, z=0, y 方向) のまわりに angle 回してある。"""
    p1, t1 = grid(4, 4)
    p2, t2 = grid(4, 4, x0=2.0)
    moved = remap.rotate(p2, [2.5, 0, 0], [0, 1, 0], angle)
    mesh = triangle_mesh(np.concatenate([p1, moved]), np.concatenate([t1, t2 + len(p1)]),
                         cell_data=dict(Part=np.repeat([1, 2], [len(t1), len(t2)])))
    return mesh, np.concatenate([p1, p2])


@pytest.mark.parametrize("select", [dict(component_near=[2.5, 0.5, 0.0]), dict(array="Part", values=[2]),
                                    dict(box=[[1.5, -1, -1], [3.5, 2, 1]])])
def test_part_is_rotated_back(select):
    mesh, original = two_part_mesh(20.0)
    ref, index = parts.to_reference(mesh, [parts.Part("fin", select, origin=(2.5, 0, 0), axis=(0, 1, 0), angle_deg=20.0)])
    assert np.allclose(ref, original) and (index == 0).sum() == 16 and (index == -1).sum() == 16


def test_overlapping_parts_are_rejected():
    mesh, _ = two_part_mesh(0.0)
    with pytest.raises(ValueError):
        parts.to_reference(mesh, [parts.Part("a", dict(all=True)), parts.Part("b", dict(box=[[0, 0, -1], [1, 1, 1]]))])


def test_parts_command(tmp_path):
    mesh, original = two_part_mesh(15.0)
    write_vtu(tmp_path / "in.vtu", mesh)
    (tmp_path / "parts.json").write_text(json.dumps([dict(name="fin", select=dict(component_near=[2.5, 0.5, 0]),
                                                         origin=[2.5, 0, 0], axis=[0, 1, 0], angle_deg=15.0)]))
    parts.main([str(tmp_path / "in.vtu"), str(tmp_path / "parts.json"), str(tmp_path / "out.vtu")])
    out = read_vtu(tmp_path / "out.vtu")
    assert np.allclose(out.point_data["ReferencePosition"], original) and set(out.point_data["PartIndex"]) == {-1, 0}


def make_run(tmp_path, **execution):
    cfg = dict(name="t", output_root="runs", meshes=dict(deflections=[dict(deg=5, h_fin=0.02), dict(deg=7.5)]),
               execution=dict(container=dict(image=None), **execution))
    (tmp_path / "c.json").write_text(json.dumps(cfg))
    return workflow.prepare(tmp_path / "c.json")


def test_prepare_builds_cases_and_refuses_overwrite(tmp_path):
    run = make_run(tmp_path)
    plan = json.loads((run / "plan.json").read_text())
    assert plan["order"] == ["ref-a05", "d05-a00", "ref-a07p5", "d07p5-a00"]
    assert plan["meshes"]["d05"]["h_fin"] == 0.02 and plan["meshes"]["d07p5"]["h_fin"] == plan["meshes"]["ref"]["h_fin"]
    assert "AOA= 7.5" in (run / "cases" / "ref-a07p5" / "case.cfg").read_text()
    assert "AOA= 0.0" in (run / "cases" / "d07p5-a00" / "case.cfg").read_text()
    assert (run / "scripts" / "finremap" / "workflow.py").exists() and plan["execution"]["container"] is None
    with pytest.raises(ValueError):
        workflow.prepare(tmp_path / "c.json")


def test_euler_and_laminar_settings(tmp_path):
    run = make_run(tmp_path)
    cfg = (run / "cases" / "d05-a00" / "case.cfg").read_text()
    assert "SOLVER= EULER" in cfg and "MARKER_EULER= ( fin )" in cfg and "MARKER_HEATFLUX" not in cfg
    (tmp_path / "v.json").write_text(json.dumps(dict(name="v", flow=dict(reynolds=5000),
                                                     meshes=dict(deflections=[dict(deg=5)]))))
    cfg = (workflow.prepare(tmp_path / "v.json", skip_image_check=True) / "cases" / "d05-a00" / "case.cfg").read_text()
    assert "SOLVER= NAVIER_STOKES" in cfg and "MARKER_HEATFLUX= ( fin, 0.0 )" in cfg and "MARKER_EULER" not in cfg
    assert "WRT_FORCES_BREAKDOWN= YES" in cfg and "REYNOLDS_NUMBER= 5000" in cfg
    mu = float(cfg.split("MU_CONSTANT=")[1].split()[0])
    flow = workflow.DEFAULTS["flow"]
    rho = flow["pressure"] / (287.058 * flow["temperature"])
    speed = flow["mach"] * (1.4 * 287.058 * flow["temperature"]) ** 0.5
    assert rho * speed * 1.0 / mu == pytest.approx(5000, rel=1e-8)
    (tmp_path / "bad.json").write_text(json.dumps(dict(name="bad", flow=dict(reynolds=-1),
                                                       meshes=dict(deflections=[dict(deg=5)]))))
    with pytest.raises(ValueError, match="reynolds"):
        workflow.prepare(tmp_path / "bad.json")


def test_forces_breakdown_is_parsed(tmp_path):
    (tmp_path / "forces_breakdown.dat").write_text(
        "Forces breakdown:\n\n"
        "Total CL:       0.183150 | Pressure (  100%):    0.183623 | Friction (    0%):   -0.000473 | Momentum (    0%):    0.000000\n"
        "Total CL/CD:    2.511936 | Pressure (  121%):    3.058158 | Friction (   -1%):   -0.036787 | Momentum (    0%):    0.000000\n"
        "Total CFx:      0.056672 | Pressure (   77%):    0.043811 | Friction (   22%):    0.012860 | Momentum (    0%):    0.000000\n"
        "\nSurface name: fin\n\n"
        "Total CFx   (   99%):    9.000000 | Pressure (   77%):    9.000000 | Friction (   22%):    9.000000 | Momentum (    0%):    0.000000\n")
    bd = workflow.forces_breakdown(tmp_path / "forces_breakdown.dat")
    assert bd["CFx"] == dict(total=0.056672, pressure=0.043811, friction=0.012860)
    assert bd["CL"]["friction"] == -0.000473 and set(bd) == {"CL", "CL/CD", "CFx"}


def test_unknown_setting_is_rejected(tmp_path):
    (tmp_path / "c.json").write_text(json.dumps(dict(name="t", solver=dict(itr=10), meshes=dict(deflections=[dict(deg=5)]))))
    with pytest.raises(ValueError):
        workflow.prepare(tmp_path / "c.json")


def test_job_script_and_container_command(tmp_path):
    run = make_run(tmp_path, setup=["module load mpi"], pbs=dict(queue="q8", job_prefix="f"))
    plan = json.loads((run / "plan.json").read_text())
    script = workflow.job_script(plan, run, "d05-a00")
    assert "#PBS -N f002" in script and "#PBS -q q8" in script and "module load mpi" in script
    assert f"export PYTHONPATH={run}/scripts" in script
    assert script.rstrip().endswith(f"-m finremap.workflow run-case {run} d05-a00")
    assert workflow.job_script(plan, run, None).rstrip().endswith(f"-m finremap.workflow analyze {run}")
    ex = dict(plan["execution"], container=dict(engine="podman", image_id="sha256:abc", options=["--shm-size=2g"]))
    cmd, name = workflow.solver_command(ex, run / "cases" / "d05-a00", run, "t-d05-a00")
    assert cmd[:3] == ["podman", "run", "--rm"] and name.startswith("su2-t-d05-a00-")
    assert f"{run}:{run}" in cmd and cmd[-6:] == ["sha256:abc", "mpirun", "-np", "8", "SU2_CFD", "case.cfg"]
    host, none = workflow.solver_command(plan["execution"], run, run, "x")
    assert host == ["mpirun", "-np", "8", "SU2_CFD", "case.cfg"] and none is None


def test_submit_needs_meshes_and_started_case_is_not_rerun(tmp_path):
    run = make_run(tmp_path)
    with pytest.raises(ValueError, match="格子"):
        workflow.submit(run, backend="local")
    (run / "cases" / "d05-a00" / "state.json").write_text('{"status": "running"}')
    with pytest.raises(ValueError, match="既に始まっている"):
        workflow.run_case(run, "d05-a00")


def test_local_submit_checks_numpy_before_starting(tmp_path, monkeypatch):
    run = make_run(tmp_path)
    plan = json.loads((run / "plan.json").read_text())
    for m in {plan["cases"][c]["mesh"] for c in plan["order"]}:
        (run / "meshes" / m).mkdir(parents=True, exist_ok=True)
        (run / "meshes" / m / "mesh.json").write_text("{}")
    real = workflow.importlib.util.find_spec
    monkeypatch.setattr(workflow.importlib.util, "find_spec", lambda n, *a: None if n == "numpy" else real(n, *a))
    with pytest.raises(ValueError, match="numpy"):
        workflow.submit(run, backend="local")
    assert not any((run / "cases" / c / "state.json").exists() for c in plan["order"])


def box_surface(n=6):
    """[-1, 1]^3 の立方体の表面を外向きの三角形に分けた格子。"""
    pts, tris = [], []
    u = np.linspace(-1, 1, n)
    for axis in range(3):
        for sign in (-1.0, 1.0):
            a, b = [(axis + 1) % 3, (axis + 2) % 3]
            U, V = np.meshgrid(u, u, indexing="ij")
            p = np.zeros((n * n, 3))
            p[:, axis], p[:, a], p[:, b] = sign, U.ravel(), V.ravel()
            i = np.arange(n * n).reshape(n, n) + sum(len(x) for x in pts)
            t = np.concatenate([np.stack([i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel()], 1),
                                np.stack([i[:-1, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel()], 1)])
            pts.append(p)
            tris.append(t if sign > 0 else t[:, [0, 2, 1]])
    pts, tri = np.concatenate(pts), np.concatenate(tris)
    key = np.round(pts, 9)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    tri = inv.ravel()[tri]
    return pts[first], tri


def test_centroid_mesh_plane_reproduces_linear_field():
    pts, tri = grid(12, 10, seed=1)
    cen, ctri, info = remap.centroid_mesh(pts, tri)
    assert info["failed_rings"] == 0 and info["cut_edges"] == 0
    n, area = remap.face_normals_areas(cen, ctri)
    assert np.all(n[:, 2] > 0)  # 元の三角形と同じ向き
    # 重なりも隙間もなければ、セル中心の三角形の面積の和は、重心が覆う範囲の面積に一致する
    from scipy.spatial import ConvexHull
    assert area.sum() <= ConvexHull(cen[:, :2]).volume + 1e-12
    lin = lambda p: 2.0 * p[:, 0] - 3.0 * p[:, 1] + 0.5
    rng = np.random.default_rng(0)
    q = np.c_[rng.uniform(0.15, 0.85, (200, 2)), np.zeros(200)]
    val, dist = remap.map_barycentric(cen, ctri, lin(cen), q)
    assert np.allclose(val, lin(q)) and np.allclose(dist, 0.0)


def test_centroid_mesh_box_cuts_feature_edges():
    pts, tri = box_surface()
    cen, ctri, info = remap.centroid_mesh(pts, tri, feature_angle_deg=45.0)
    assert info["failed_rings"] == 0 and info["boundary_edges"] == 0 and info["cut_edges"] == 12 * 5
    fn, _ = remap.face_normals_areas(pts, tri)
    # どの三角形も、立方体の 1 つの面の重心だけを結ぶ
    assert np.all(np.abs(np.einsum("kd,kd->k", fn[ctri[:, 0]], fn[ctri[:, 1]]) - 1) < 1e-9)
    assert np.all(np.abs(np.einsum("kd,kd->k", fn[ctri[:, 0]], fn[ctri[:, 2]]) - 1) < 1e-9)
    n, _ = remap.face_normals_areas(cen, ctri)
    assert np.all(np.einsum("kd,kd->k", n, fn[ctri[:, 0]]) > 0.999)
    # 特徴線を切らなければ、閉じた面を覆い、どの環も閉じる
    cen2, ctri2, info2 = remap.centroid_mesh(pts, tri, feature_angle_deg=180.0)
    assert info2["open_rings"] == 0 and info2["failed_rings"] == 0
    assert len(ctri2) == 3 * len(tri) - 2 * len(pts)  # 節点ごとに (周りの三角形の数 - 2) 枚
    ukey = np.sort(np.concatenate([ctri2[:, [0, 1]], ctri2[:, [1, 2]], ctri2[:, [2, 0]]]), axis=1)
    _, cnt = np.unique(ukey, axis=0, return_counts=True)
    assert np.all(cnt == 2)  # 閉じた三角形格子（どの辺も 2 枚の三角形が共有する）


def test_integrate_forces_cells_matches_nodes():
    pts, tri = box_surface()
    cp = pts[:, 0] + 0.3 * pts[:, 2] ** 2
    f1, m1 = remap.integrate_forces(pts, tri, cp, 1.0, [0, 0, 0])
    f2, m2 = remap.integrate_forces_cells(pts, tri, remap.cell_values(tri, cp), 1.0, [0, 0, 0])
    assert np.allclose(f1, f2) and np.allclose(m1, m2)


def test_map_cell_values_is_exact_for_linear_fields_including_the_edge_band():
    src, st = grid(15, 13, seed=2)
    dst, dt = grid(11, 9, seed=3)
    lin = lambda p: 1.5 * p[:, 0] - 0.7 * p[:, 1] + 0.2
    q = dst[dt].mean(axis=1)
    qn, _ = remap.face_normals_areas(dst, dt)
    src_cell = remap.cell_values(st, lin(src))  # 線形の場では 3 頂点の平均が面平均
    val, dist, band = remap.map_cell_values(src, st, src_cell, q, qn)
    assert band.any() and not band.all()  # 縁に沿った帯だけが外挿になる
    assert np.allclose(val, lin(q))
    clamped, _, _ = remap.map_cell_values(src, st, src_cell, q, qn, extrapolate=False)
    assert np.allclose(clamped[~band], lin(q[~band])) and not np.allclose(clamped[band], lin(q[band]))


def quad_grid(nx, ny, z=0.0, seed=None, warp=0.0):
    """[0, 1]^2 の四角形格子。seed で内部の節点を面内で乱し、warp で z 方向にも乱す（ねじれた四角形）。"""
    x, y = np.meshgrid(np.linspace(0, 1, nx), np.linspace(0, 1, ny), indexing="ij")
    zz = np.full(x.shape, z)
    if seed is not None:
        rng = np.random.default_rng(seed)
        x[1:-1, 1:-1] += rng.uniform(-0.3, 0.3, (nx - 2, ny - 2)) / (nx - 1)
        y[1:-1, 1:-1] += rng.uniform(-0.3, 0.3, (nx - 2, ny - 2)) / (ny - 1)
        zz += warp * rng.uniform(-1, 1, x.shape) / (nx - 1)
    pts = np.stack([x.ravel(), y.ravel(), zz.ravel()], axis=1)
    i = np.arange(nx * ny).reshape(nx, ny)
    return pts, np.stack([i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel()], 1)


def test_vtu_quads():
    pts = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, 0, 0]], float)
    mesh = Mesh(pts, np.array([0, 1, 2, 3, 1, 4, 2]), np.array([4, 7]), np.array([9, 5]))
    q, cell = mesh.quads()
    assert q.tolist() == [[0, 1, 2, 3]] and cell.tolist() == [0]


@pytest.mark.parametrize("mode", ["diag02", "diag13", "short", "center"])
def test_split_quads_covers_the_quads(mode):
    pts, quads = quad_grid(5, 4, seed=3)
    values = pts[:, 0] + 2 * pts[:, 1]
    p2, tri, v2, owner = remap.split_quads(pts, quads, mode, values)
    area = remap.face_normals_areas(p2, tri)[1]
    assert len(tri) == (4 if mode == "center" else 2) * len(quads)
    assert np.bincount(owner, area).sum() == pytest.approx(1.0)
    assert np.allclose(v2, p2[:, 0] + 2 * p2[:, 1])  # 中心の値は 4 頂点の平均（線形の場では位置の値）


def test_split_quads_diagonals():
    pts = np.array([[0, 0, 0], [1, 0, 0], [3, 1, 0], [0, 1, 0]], float)  # 対角線 1-3 のほうが短い
    quads = np.array([[0, 1, 2, 3]])
    assert remap.split_quads(pts, quads, "diag02")[1].tolist() == [[0, 1, 2], [0, 2, 3]]
    assert remap.split_quads(pts, quads, "short")[1].tolist() == [[0, 1, 3], [1, 2, 3]]


def test_bilinear_is_exact_for_bilinear_fields_on_a_rectangular_grid():
    pts, quads = quad_grid(9, 7)
    field = lambda p: 1 + 2 * p[:, 0] - 3 * p[:, 1] + 4 * p[:, 0] * p[:, 1]
    q = np.random.default_rng(0).uniform(0, 1, (500, 3)) * [1, 1, 0]
    val, dist = remap.map_bilinear(pts, quads, field(pts), q)
    assert np.allclose(val, field(q), atol=1e-12) and dist.max() < 1e-12
    _, tri, _, _ = remap.split_quads(pts, quads, "diag02")
    assert np.abs(remap.map_barycentric(pts, tri, field(pts), q)[0] - field(q)).max() > 1e-3


def test_bilinear_finds_points_on_warped_quads_and_is_exact_for_linear_fields():
    pts, quads = quad_grid(9, 7, seed=4, warp=0.3)
    rng = np.random.default_rng(1)
    pick, s, t = rng.integers(0, len(quads), 400), rng.uniform(0, 1, 400), rng.uniform(0, 1, 400)
    q = np.einsum("nj,njd->nd", remap.bilinear_weights(s, t), pts[quads[pick]])  # 双一次の面の上の点
    field = lambda p: 0.5 + 2 * p[:, 0] - p[:, 1] + 3 * p[:, 2]
    val, dist, idx, w = remap.map_bilinear(pts, quads, field(pts), q, return_index=True)
    assert dist.max() < 1e-9 and np.allclose(val, field(q), atol=1e-9)
    assert w.min() >= 0 and np.allclose(w.sum(axis=1), 1.0)


def test_bilinear_closest_point_on_an_edge_and_back_faces():
    pts = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    quads = np.array([[0, 1, 2, 3]])  # 法線は +z
    values = np.array([0.0, 1.0, 2.0, 3.0])
    q = np.array([[0.25, -0.5, 0.1], [2.0, 2.0, 0.0]])
    val, dist = remap.map_bilinear(pts, quads, values, q)
    assert val[0] == pytest.approx(0.25) and dist[0] == pytest.approx(np.hypot(0.5, 0.1))
    assert val[1] == pytest.approx(2.0) and dist[1] == pytest.approx(np.sqrt(2.0))
    val, dist = remap.map_bilinear(pts, quads, values, q[:1], np.array([[0, 0, -1.0]]))
    assert np.isnan(val[0]) and np.isinf(dist[0])


def test_thin_cells_far_from_the_k_nearest_centres_are_found():
    # 幅 0.001 の列が 200 本。下の行は長さ 0.6、上の行は 0.4（半径の比が 2 未満なので同じクラス）。点 (y=0.58) を
    # 含む長い四角形より、上の行の短い四角形の中心のほうが近いので、中心が近い k 個だけを調べると見落とす
    pts, quads = quad_grid(201, 3)
    pts[:, 0] *= 0.2
    pts[:, 1] = np.select([pts[:, 1] < 0.25, pts[:, 1] < 0.75], [0.0, 0.6], 1.0)
    q = np.array([[0.1003, 0.58, 0.0]])
    _, tri, _, _ = remap.split_quads(pts, quads, "diag02")
    for fn, cells in [(remap.map_bilinear, quads), (remap.map_barycentric, tri)]:
        assert fn(pts, cells, pts[:, 1], q, k=4, k_max=4)[1][0] > 0.01  # 候補を増やさないと見落とす
        val, dist = fn(pts, cells, pts[:, 1], q, k=4)
        assert dist[0] < 1e-12 and val[0] == pytest.approx(0.58)


def test_prepare_hex_with_rotated_reference(tmp_path):
    cfg = dict(name="h", meshes=dict(element="hex", rotated_reference=True, deflections=[dict(deg=5, h_fin=0.032)]),
               execution=dict(container=dict(image=None), campaign_time_limit_s=100))
    (tmp_path / "h.json").write_text(json.dumps(cfg))
    run = workflow.prepare(tmp_path / "h.json")
    plan = json.loads((run / "plan.json").read_text())
    assert plan["order"] == ["ref-a05", "d05-a00", "rot05-a00"]
    assert plan["meshes"]["ref"]["element"] == "hex" and plan["meshes"]["d05"]["element"] == "hex"
    assert plan["meshes"]["rot05"] == dict(delta_deg=5.0, rotate_from="ref")
    assert plan["cases"]["rot05-a00"] == dict(mesh="rot05", aoa_deg=0.0, delta_deg=5.0)
    assert plan["pairs"] == [dict(source="d05-a00", reference="ref-a05", delta_deg=5.0, reference_rotated="rot05-a00")]
    assert "AOA= 0.0" in (run / "cases" / "rot05-a00" / "case.cfg").read_text()
    (tmp_path / "bad.json").write_text(json.dumps(dict(name="b", flow=dict(reynolds=5000), meshes=dict(
        element="hex", boundary_layer={}, deflections=[dict(deg=5)]))))
    with pytest.raises(ValueError, match="hex"):
        workflow.prepare(tmp_path / "bad.json", skip_image_check=True)


def _history(path, cl, cd, cmy, rho, nonphysical):
    lines = ['"Inner_Iter","Nonphysical_Points","rms[Rho]","CL","CD","CMy"']
    lines += [f"{i},{nonphysical},{rho},{a},{b},{c}" for i, (a, b, c) in enumerate(zip(cl, cd, cmy))]
    path.write_text("\n".join(lines) + "\n")
    return workflow.last_history(path)


def test_plateau_check_judges_steady_forces(tmp_path):
    crit = dict(window=50, max_rel_drift=1e-4, max_nonphysical=10, max_rms_rho=-5.5)
    n = 120
    cl, cd, cmy = np.full(n, 0.2), np.full(n, 0.05), np.full(n, -0.009)
    cl[:60] = 0.1  # 窓より前の変化は見ない
    cmy[-10:] *= 1.01  # CMy は記録だけで、判定に使わない
    h = tmp_path / "h.csv"
    r = workflow.plateau_check(h, _history(h, cl, cd, cmy, -6.3, 4), crit)
    assert r["passed"] and r["window_iters"] == 50 and r["rel_drift"]["CL"] == 0.0
    assert r["rel_drift"]["CMy"] == pytest.approx(0.01 / 1.01, rel=1e-6)
    cd[-5] *= 1.001
    assert not workflow.plateau_check(h, _history(h, cl, cd, cmy, -6.3, 4), crit)["passed"]
    cd[-5] /= 1.001
    assert not workflow.plateau_check(h, _history(h, cl, cd, cmy, -6.3, 11), crit)["passed"]
    assert not workflow.plateau_check(h, _history(h, cl, cd, cmy, -5.0, 4), crit)["passed"]
    assert not workflow.plateau_check(h, _history(h, cl[:40], cd[:40], cmy[:40], -6.3, 4), crit)["passed"]


def test_prepare_checks_the_plateau_criteria(tmp_path):
    base = dict(name="p", meshes=dict(deflections=[dict(deg=5)]), execution=dict(container=dict(image=None)))
    ok = dict(window=200, max_rel_drift=2e-4, max_nonphysical=10, max_rms_rho=-5.5)
    (tmp_path / "p.json").write_text(json.dumps(dict(base, solver=dict(iter=1000, plateau=ok))))
    run = workflow.prepare(tmp_path / "p.json")
    assert json.loads((run / "plan.json").read_text())["solver"]["plateau"] == ok
    for bad in (dict(ok, window=1000), {k: v for k, v in ok.items() if k != "max_rms_rho"}):
        (tmp_path / "b.json").write_text(json.dumps(dict(base, name="b", solver=dict(iter=1000, plateau=bad))))
        with pytest.raises(ValueError, match="plateau"):
            workflow.prepare(tmp_path / "b.json")


def test_prepare_flux_limiter_and_output_frequency(tmp_path):
    base = dict(meshes=dict(deflections=[dict(deg=5)]), execution=dict(container=dict(image=None)))
    (tmp_path / "r.json").write_text(json.dumps(dict(base, name="r")))
    cfg = (workflow.prepare(tmp_path / "r.json") / "cases" / "ref-a05" / "case.cfg").read_text()
    assert "CONV_NUM_METHOD_FLOW= ROE" in cfg and "USE_ACCURATE_FLUX_JACOBIANS" not in cfg
    assert "WRT_VOLUME_OVERWRITE" not in cfg and "OUTPUT_WRT_FREQ= 3000" in cfg
    assert "VOLUME_OUTPUT= ( COORDINATES, SOLUTION, PRIMITIVE )" in cfg
    sol = dict(iter=800, limiter_iter=99999, flux="SLAU2", volume_output=True, output_freq=400)
    (tmp_path / "s.json").write_text(json.dumps(dict(base, name="s", solver=sol)))
    cfg = (workflow.prepare(tmp_path / "s.json") / "cases" / "ref-a05" / "case.cfg").read_text()
    assert "CONV_NUM_METHOD_FLOW= SLAU2" in cfg and "USE_ACCURATE_FLUX_JACOBIANS= YES" in cfg
    assert "LIMITER_ITER= 99999" in cfg and "OUTPUT_WRT_FREQ= 400" in cfg and "WRT_VOLUME_OVERWRITE= NO" in cfg
    assert "VOLUME_OUTPUT= ( COORDINATES, SOLUTION, PRIMITIVE, RESIDUAL, LIMITER )" in cfg
    assert "OUTPUT_FILES= ( RESTART, SURFACE_PARAVIEW, PARAVIEW )" in cfg
    for n, bad in enumerate((dict(flux="JST"), dict(limiter_iter=-1), dict(iter=800, output_freq=900))):
        (tmp_path / f"b{n}.json").write_text(json.dumps(dict(base, name=f"b{n}", solver=bad)))
        with pytest.raises(ValueError, match="solver"):
            workflow.prepare(tmp_path / f"b{n}.json")


def test_rotate_su2_keeps_elements_and_the_symmetry_plane(tmp_path):
    from finremap import mesh as mesh_mod

    src = tmp_path / "a.su2"
    src.write_text("NDIME= 3\nNELEM= 1\n10 0 1 2 3 0\nNPOIN= 4\n0.45 0 0 0\n1.45 0 0 1\n0.45 1 0 2\n0.45 0.5 1 3\n"
                   "NMARK= 1\nMARKER_TAG= fin\nMARKER_ELEMS= 1\n5 0 1 2\n")
    n, n_sym = mesh_mod.rotate_su2(src, tmp_path / "b.su2", 90.0, 0.45)
    assert (n, n_sym) == (4, 2)
    lines = (tmp_path / "b.su2").read_text().splitlines()
    xyz = np.array([list(map(float, z.split()[:3])) for z in lines[4:8]])
    assert np.allclose(xyz, [[0.45, 0, 0], [0.45, 0, -1], [0.45, 1, 0], [1.45, 0.5, 0]], atol=1e-12)
    assert lines[:4] == (src.read_text().splitlines())[:4] and lines[8:] == src.read_text().splitlines()[8:]


def test_hex_mesh_is_all_hexahedra_with_a_quad_fin_surface(tmp_path):
    gmsh = pytest.importorskip("gmsh")
    from finremap import mesh as mesh_mod

    # 翼の代わりに箱の 1 面を「翼面」とする（翼の格子は縁まわりを細かくしないと細分で品質が負になり、試験には重い）
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        box = gmsh.model.occ.addBox(0, 0, 0, 1, 1, 1)
        gmsh.model.occ.synchronize()
        faces = [t for _, t in gmsh.model.getBoundary([(3, box)], oriented=False)]
        gmsh.model.addPhysicalGroup(2, faces[:1], name="fin")
        gmsh.model.addPhysicalGroup(2, faces[1:], name="far")
        gmsh.model.addPhysicalGroup(3, [box], name="fluid")
        gmsh.option.setNumber("Mesh.MeshSizeMax", 0.3)
        info = mesh_mod._hex_mesh(gmsh, tmp_path, 0.0, faces[:1], 0.3, 0.3, 6, 1)
    finally:
        gmsh.finalize()
    assert info["hexes"] > 0 and info["fin_quads"] > 0 and info["min_sicn"] > 0
    text = (tmp_path / "mesh.su2").read_text()
    body = text.split("NPOIN=")[0].splitlines()[2:]
    assert {int(z.split()[0]) for z in body if z.strip()} == {12}  # 6 面体だけ
    fin = text.split("MARKER_TAG= fin")[1].split("MARKER_TAG=")[0].splitlines()[2:]
    assert {int(z.split()[0]) for z in fin if z.strip()} == {9}  # 翼面は四角形だけ


STRUCTURED_SMALL = dict(n_around=40, n_normal=9, n_span=5, wall_spacing=0.01)


def _read_su2(path):
    text = path.read_text().splitlines()
    ne = int(text[1].split("=")[1])
    elems = np.array([list(map(int, z.split())) for z in text[2:2 + ne]])
    npoin = int(text[2 + ne].split("=")[1])
    xyz = np.array([list(map(float, z.split()[:3])) for z in text[3 + ne:3 + ne + npoin]])
    markers, i = {}, 4 + ne + npoin
    while i < len(text):
        name, n = text[i].split("=")[1].strip(), int(text[i + 1].split("=")[1])
        markers[name] = np.array([list(map(int, z.split())) for z in text[i + 2:i + 2 + n]])
        i += 2 + n
    return elems, xyz, markers


def test_structured_mesh_is_a_tipless_all_hex_grid(tmp_path):
    from finremap import mesh as mesh_mod
    from finremap import structured

    geom = workflow.DEFAULTS["geometry"]
    assert structured.SPEC == workflow.STRUCTURED_REFERENCE and structured.DOMAIN == workflow.STRUCTURED_DOMAIN
    info = structured.generate(tmp_path / "a", 0.0, geom, structured.DOMAIN, STRUCTURED_SMALL)
    elems, xyz, markers = _read_su2(tmp_path / "a" / "mesh.su2")
    na, nn, ns = 40, 9, 5
    assert info["nodes"] == len(xyz) == na * nn * ns and info["hexes"] == len(elems) == na * (nn - 1) * (ns - 1)
    assert set(elems[:, 0]) == {12} and info["min_scaled_jacobian"] > 0.5
    assert set(markers) == {"fin", "sym", "far"} and all(set(q[:, 0]) == {9} for q in markers.values())
    assert len(markers["fin"]) == na * (ns - 1) and len(markers["sym"]) == 2 * na * (nn - 1)
    # 対称面は y=0 と y=span の 2 枚で、翼端の面はない
    sym_y = xyz[markers["sym"][:, 1:]][..., 1]
    assert np.all(np.ptp(sym_y, axis=1) == 0) and set(np.unique(sym_y)) == {0.0, geom["span"]}
    # 翼面の節点は翼型の上にある
    p = xyz[np.unique(markers["fin"][:, 1:])]
    x_le, chord = mesh_mod.planform(geom, p[:, 1])
    xi = (p[:, 0] - x_le) / chord
    assert np.allclose(np.abs(p[:, 2]), mesh_mod.half_thickness(geom, xi) * chord, atol=1e-12)
    far = xyz[np.unique(markers["far"][:, 1:])]
    assert np.allclose(np.hypot(far[:, 0] - 0.5, far[:, 2]), 3.0)
    # 舵角の格子は、翼固定の格子を舵軸まわりに回したもの（y はそのまま）
    structured.generate(tmp_path / "b", 10.0, geom, structured.DOMAIN, STRUCTURED_SMALL)
    _, xyz10, _ = _read_su2(tmp_path / "b" / "mesh.su2")
    assert np.allclose(xyz10, remap.rotate(xyz, [geom["hinge_x"], 0, 0], [0, 1, 0], 10.0), atol=1e-12)
    assert np.array_equal(xyz10[:, 1], xyz[:, 1])
    with pytest.raises(ValueError, match="偶数"):
        structured.generate(tmp_path / "c", 0.0, geom, structured.DOMAIN, dict(STRUCTURED_SMALL, n_around=41))


def test_sharp_trailing_edge_structured_mesh(tmp_path):
    from finremap import mesh as mesh_mod
    from finremap import structured

    geom = dict(workflow.DEFAULTS["geometry"], trailing_edge="sharp")
    xi = np.linspace(0.0, 1.0, 20001)
    t = mesh_mod.half_thickness(geom, xi)
    # 最大翼厚は xi=0.5 で thickness_ratio、前縁半径は丸い後縁の翼型と同じ、後縁で厚さ 0（半頂角 atan(a0+b+c)）
    assert abs(t.max() - 0.5 * geom["thickness_ratio"]) < 1e-12 and xi[t.argmax()] == 0.5
    assert np.all(t[1:-1] > 0) and t[-1] == 0.0
    a0, b, c = mesh_mod.sharp_coeffs(geom)
    assert a0 == mesh_mod.thickness_coeffs(workflow.DEFAULTS["geometry"])[0]
    assert np.isclose(t[-2] / (1 - xi[-2]), a0 + b + c, rtol=1e-3)
    info = structured.generate(tmp_path / "a", 0.0, geom, structured.DOMAIN, STRUCTURED_SMALL)
    assert info["min_scaled_jacobian"] > 0
    _, xyz, markers = _read_su2(tmp_path / "a" / "mesh.su2")
    p = xyz[np.unique(markers["fin"][:, 1:])]
    x_le, chord = mesh_mod.planform(geom, p[:, 1])
    assert np.allclose(np.abs(p[:, 2]), mesh_mod.half_thickness(geom, (p[:, 0] - x_le) / chord) * chord, atol=1e-12)
    # 後縁の点（i = n_around/2）からの格子線は +x 向きに出る
    grid = xyz.reshape(5, 9, 40, 3)
    te = grid[:, :2, 20]
    assert np.allclose(te[:, 0, 2], 0.0, atol=1e-15) and np.allclose(te[:, 1, 2], 0.0, atol=1e-12)
    assert np.all(te[:, 1, 0] > te[:, 0, 0])
    # 尖った後縁は structured の格子でだけ使える
    with pytest.raises(ValueError, match="structured"):
        mesh_mod.generate(tmp_path / "b", 0.0, geom)
    cfg = dict(name="s", geometry=dict(trailing_edge="sharp"), execution=dict(container=dict(image=None)),
               meshes=dict(deflections=[dict(deg=5)]))
    (tmp_path / "s.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="structured"):
        workflow.prepare(tmp_path / "s.json")


def test_prepare_and_mesh_structured(tmp_path):
    cfg = dict(name="s", meshes=dict(element="structured", rotated_reference=True, reference=STRUCTURED_SMALL,
                                     deflections=[dict(deg=5, n_around=36, n_span=4)]),
               execution=dict(container=dict(image=None)))
    (tmp_path / "s.json").write_text(json.dumps(cfg))
    run = workflow.prepare(tmp_path / "s.json")
    plan = json.loads((run / "plan.json").read_text())
    assert plan["domain"] == workflow.STRUCTURED_DOMAIN
    assert plan["meshes"]["d05"] == dict(delta_deg=5.0, **{**workflow.STRUCTURED_REFERENCE, **STRUCTURED_SMALL,
                                                                 "n_around": 36, "n_span": 4},
                                         boundary_layer=None, element="structured")
    text = (run / "cases" / "ref-a05" / "case.cfg").read_text()
    assert "翼端なし" in text and "MARKER_SYM= ( sym )" in text
    workflow.make_meshes(run)
    info = json.loads((run / "meshes" / "d05" / "mesh.json").read_text())
    assert info["fin_quads"] == 36 * 3 and "sha256" in info
    assert json.loads((run / "meshes" / "rot05" / "mesh.json").read_text())["rotated_from"] == "ref"
    for bad in (dict(flow=dict(reynolds=5000)), dict(meshes=dict(element="structured", deflections=[dict(deg=5, h_fin=0.1)])),
                dict(meshes=dict(element="structured", deflections=[dict(deg=5, n_around=35)]))):
        merged = dict(cfg, name="b", **{k: v for k, v in bad.items() if k != "meshes"})
        if "meshes" in bad:
            merged["meshes"] = bad["meshes"]
        (tmp_path / "b.json").write_text(json.dumps(merged))
        with pytest.raises(ValueError):
            workflow.prepare(tmp_path / "b.json")


def test_analysis_splits_source_quads_with_center_by_default(tmp_path):
    from finremap import analysis

    assert analysis.QUAD_SPLITS == workflow.QUAD_SPLITS
    geom = workflow.DEFAULTS["geometry"]
    x, y = np.meshgrid(np.linspace(0.2, 0.6, 5), np.linspace(0.1, 0.5, 4), indexing="ij")
    pts = np.stack([x.ravel(), y.ravel(), np.full(x.size, 0.01)], axis=1)
    i = np.arange(x.size).reshape(x.shape)
    quads = np.stack([i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel()], 1)
    cp = pts[:, 0] * pts[:, 1]  # 双一次の場: 分け方で補間値が変わる
    mesh = Mesh(pts, quads.ravel(), 4 * np.arange(1, len(quads) + 1), np.full(len(quads), 9),
                {analysis.CP_NAME: cp})
    write_vtu(tmp_path / "surface_flow.vtu", mesh)
    (tmp_path / "run.json").write_text("{}")
    s = analysis.load_surface(tmp_path, 0.0, geom)
    it = s["interp"]
    assert it["quad_split"] == "center" and it["quads"] == len(quads)
    assert len(it["points"]) == len(pts) + len(quads) and len(it["tri"]) == 4 * len(quads)
    assert len(s["tri"]) == 2 * len(quads)  # 力の積分と図は対角線 0-2 のまま
    n, _ = remap.face_normals_areas(it["points"], it["tri"])
    assert np.all(n[:, 2] > 0)  # 翼の外（上面では +z）を向く
    q = np.array([[0.33, 0.15, 0.01]])  # 1 つの四角形の中で、中心からも対角線からも外れた点
    got = {m: remap.map_barycentric(*(lambda t: (t["points"], t["tri"], t["cp"]))(
        analysis.load_surface(tmp_path, 0.0, geom, quad_split=m)["interp"]), q)[0][0] for m in ("center", "diag02", "diag13")}
    assert got["diag02"] != pytest.approx(got["diag13"]) and got["center"] != pytest.approx(got["diag02"])
    with pytest.raises(ValueError, match="quad_split"):
        analysis.load_surface(tmp_path, 0.0, geom, quad_split="bilinear")


def test_prepare_records_the_quad_split(tmp_path):
    base = dict(meshes=dict(deflections=[dict(deg=5)]), execution=dict(container=dict(image=None)))
    (tmp_path / "r.json").write_text(json.dumps(dict(base, name="r")))
    assert workflow.load(workflow.prepare(tmp_path / "r.json") / "plan.json")["analysis"] == dict(quad_split="center")
    (tmp_path / "b.json").write_text(json.dumps(dict(base, name="b", analysis=dict(quad_split="bilinear"))))
    with pytest.raises(ValueError, match="analysis.quad_split"):
        workflow.prepare(tmp_path / "b.json")
