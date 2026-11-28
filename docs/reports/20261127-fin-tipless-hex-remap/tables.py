"""記録の表（cases.csv、methods.csv）を、実行フォルダの run.json と summary.json から作る。

使い方（リポジトリの直下で）:
  python3 docs/reports/20261127-fin-tipless-hex-remap/tables.py results/finremap/fin-tipless-m2-20261127
"""
import argparse
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _r(v, n):
    return "" if v is None else round(float(v), n)


def _e(v):
    return "" if v is None else f"{v:.1e}"


def case_rows(run):
    plan = json.loads((run / "plan.json").read_text())
    rows = []
    for cid in plan["order"]:
        c = plan["cases"][cid]
        rp = run / "cases" / cid / "run.json"
        if not rp.exists():
            continue
        r = json.loads(rp.read_text())
        m = json.loads((run / "meshes" / c["mesh"] / "mesh.json").read_text())
        f, pc = r.get("final", {}), r.get("plateau_check") or {}
        rows.append(dict(
            case=cid, mesh=c["mesh"], delta_deg=c["delta_deg"], aoa_deg=c["aoa_deg"],
            rotated_from=m.get("rotated_from", ""), n_around=m["n_around"], n_span=m["n_span"], n_normal=m["n_normal"],
            volume_nodes=m["nodes"], hexes=m["hexes"], fin_quads=m["fin_quads"],
            min_scaled_jacobian=round(m["min_scaled_jacobian"], 3), iter_max=plan["solver"]["iter"],
            iter=f.get("iter", ""), rms_rho=_r(f.get("rms_rho"), 3),
            nonphysical="" if f.get("nonphysical") is None else int(f["nonphysical"]),
            CL=_r(f.get("CL"), 6), CD=_r(f.get("CD"), 6), CMy=_r(f.get("CMy"), 6),
            drift_CL=_e(pc.get("rel_drift", {}).get("CL")), drift_CD=_e(pc.get("rel_drift", {}).get("CD")),
            outcome=r.get("outcome"), wall_s=_r(r.get("wall_s"), 0)))
    return rows


def method_rows(summary):
    rows = []
    for p in summary["pairs"]:
        sp = p["spline_test"]["methods"]
        for m, r in p["methods"].items():
            row = dict(pair=f"{p['pair']['source']}->{p['pair']['reference']}", method=m, time_s=round(r["time_s"], 2),
                       not_found=r["not_found"], dist_max=f"{r['dist_max']:.1e}")
            for reg in ("rest", "edge", "all"):
                row[f"rms_vs_ref_{reg}"] = f"{r['vs_reference'][reg]['rms']:.5f}"
            row["max_vs_ref_all"] = f"{r['vs_reference']['all']['max']:.3f}"
            for reg in ("rest", "edge", "all"):
                row[f"rms_vs_spline_{reg}"] = f"{sp[m]['vs_spline'][reg]['rms']:.5f}"
            row["max_vs_spline_all"] = f"{sp[m]['vs_spline']['all']['max']:.4f}"
            ref = p["forces"]["reference"]
            for k in ("CN", "CA", "CMy"):
                row[f"d{k}_vs_ref_pct"] = f"{100 * (r['forces'][k] - ref[k]) / abs(ref[k]):+.3f}"
            src = p["forces"]["source"]
            for k in ("CN", "CA"):
                row[f"d{k}_vs_source_pct"] = f"{100 * (r['forces'][k] - src[k]) / abs(src[k]):+.3f}"
            rows.append(row)
    return rows


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    args = ap.parse_args()
    write(HERE / "cases.csv", case_rows(Path(args.run).resolve()))
    write(HERE / "methods.csv", method_rows(json.loads((HERE / "summary.json").read_text())))


if __name__ == "__main__":
    main()
