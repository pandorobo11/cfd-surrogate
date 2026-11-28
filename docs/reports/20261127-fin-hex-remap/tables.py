"""記録の表（cases.csv、methods.csv）を、実行フォルダの run.json と summary.json から作る。

使い方（リポジトリの直下で）:
  python3 docs/reports/20261127-fin-hex-remap/tables.py results/finremap/fin-hex-m2-20261127b \
      --previous results/finremap/fin-hex-m2-20261127
"""
import argparse
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def case_rows(run, label):
    plan = json.loads((run / "plan.json").read_text())
    rows = []
    for cid, c in plan["cases"].items():
        rp = run / "cases" / cid / "run.json"
        if not rp.exists():  # 投入前に止めたケースは表に入れない（本文に書く）
            continue
        r = json.loads(rp.read_text())
        m = json.loads((run / "meshes" / c["mesh"] / "mesh.json").read_text())
        f, pc = r.get("final", {}), r.get("plateau_check") or {}
        outcome = r.get("outcome")
        if label == "previous" and cid == "rot05-a00":
            outcome = "cancelled"  # 利用者の指示で止めた（interrupted_external）
        rows.append(dict(
            run=label, case=cid, mesh=c["mesh"], delta_deg=c["delta_deg"], aoa_deg=c["aoa_deg"],
            rotated_from=m.get("rotated_from", ""), h_fin=m["h_fin"], h_edge=m["h_edge"], volume_nodes=m["nodes"],
            hexes=m.get("hexes"), fin_quads=m["fin_quads"], min_sicn=round(m["min_sicn"], 3),
            iter_max=plan["solver"]["iter"], iter=f.get("iter", ""), rms_rho=_r(f.get("rms_rho"), 3),
            nonphysical=_i(f.get("nonphysical")), CL=_r(f.get("CL"), 6), CD=_r(f.get("CD"), 6), CMy=_r(f.get("CMy"), 6),
            drift_CL=_e(pc.get("rel_drift", {}).get("CL")), drift_CD=_e(pc.get("rel_drift", {}).get("CD")),
            plateau_passed=pc.get("passed", ""), outcome=outcome, wall_s=_r(r.get("wall_s"), 0)))
    return rows


def _r(v, n):
    return "" if v is None else round(float(v), n)


def _i(v):
    return "" if v is None else int(v)


def _e(v):
    return "" if v is None else f"{v:.1e}"


def method_rows(summary):
    rows = []
    for p in summary["pairs"]:
        for m, r in p["methods"].items():
            row = dict(pair=f"{p['pair']['source']}->{p['pair']['reference']}", method=m, time_s=round(r["time_s"], 2),
                       not_found=r["not_found"], dist_max=f"{r['dist_max']:.1e}")
            for reg in ("rest", "edge", "tip", "all"):
                row[f"rms_{reg}"] = f"{r['vs_reference'][reg]['rms']:.5f}"
            row["max_all"] = f"{r['vs_reference']['all']['max']:.3f}"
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
    ap.add_argument("--previous", required=True)
    args = ap.parse_args()
    rows = case_rows(Path(args.previous).resolve(), "previous") + case_rows(Path(args.run).resolve(), "current")
    write(HERE / "cases.csv", rows)
    write(HERE / "methods.csv", method_rows(json.loads((HERE / "summary.json").read_text())))


if __name__ == "__main__":
    main()
