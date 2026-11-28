"""ヘキサ格子の翼の Cp の補間の図。hex_remap.py の summary.json と配列から作る。

使い方（リポジトリの直下で）:
  python3 docs/reports/20261127-fin-hex-remap/figures.py results/finremap/fin-hex-m2-20261127b \
      --previous results/finremap/fin-hex-m2-20261127
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hex_remap as H  # noqa: E402

CASES = ["ref-a05", "d05-a00", "rot05-a00", "ref-a10", "d10-a00", "rot10-a00"]
CASE_COLORS = {"ref": "#30638e", "d05": "#d1495b", "d10": "#d1495b", "rot": "#00798c"}
METHOD_COLORS = dict(D02="#d1495b", D13="#edae49", SHORT="#8d6cab", CENTER="#00798c", BILIN="#30638e")


def history(path):
    rows = list(csv.reader(open(path, newline="")))
    keys = [k.strip().strip('"') for k in rows[0]]
    a = np.array([[float(v) for v in r] for r in rows[1:]])
    return {k: a[:, i] for i, k in enumerate(keys)}


def fig_history(run, prev, plan, out):
    win = plan["solver"]["plateau"]["window"]
    lim = plan["solver"]["plateau"]["max_nonphysical"]
    n_iter = plan["solver"]["iter"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.2), sharex="col")
    for col, delta in enumerate(["05", "10"]):
        ids = [f"ref-a{delta}", f"d{delta}-a00", f"rot{delta}-a00"]
        for cid in ids:
            h = history(run / "cases" / cid / "history.csv")
            kind = cid.split("-")[0][:3]
            ls = {"ref": "-", "d05": "-", "d10": "-", "rot": "--"}[kind]
            color = CASE_COLORS[kind]
            axes[0, col].plot(h["Inner_Iter"], h["rms[Rho]"], color=color, lw=0.8, ls=ls, label=cid)
            axes[1, col].plot(h["Inner_Iter"], h["Nonphysical_Points"], color=color, lw=0.8, ls=ls, label=cid)
        for ax in axes[:, col]:
            ax.axvspan(n_iter - win, n_iter, color="0.85", zorder=0)
            ax.grid(True, alpha=0.3)
        axes[0, col].axhline(plan["solver"]["plateau"]["max_rms_rho"], color="0.3", lw=0.8, ls=":")
        axes[0, col].axhline(plan["solver"]["residual_target"], color="0.3", lw=0.8, ls="-.")
        axes[1, col].axhline(lim, color="0.3", lw=0.8, ls=":")
        axes[0, col].set_title(f"({'ab'[col]}) 舵角・迎角 {int(delta)}° の組（1000 反復）", fontsize=9)
        axes[1, col].set_xlabel("反復")
        axes[0, col].legend(fontsize=7, loc="upper right")
        axes[0, col].set_ylim(-8.5, -1)
        axes[1, col].set_ylim(0, 60)
    axes[0, 0].set_ylabel("log10 rms[Rho]")
    axes[1, 0].set_ylabel("非物理点の数")
    # 前の作業（3000 反復）
    for cid in ["ref-a05", "d05-a00"]:
        h = history(prev / "cases" / cid / "history.csv")
        color = CASE_COLORS[cid.split("-")[0][:3]]
        axes[0, 2].plot(h["Inner_Iter"], h["rms[Rho]"], color=color, lw=0.8, label=cid)
        axes[1, 2].plot(h["Inner_Iter"], h["Nonphysical_Points"], color=color, lw=0.8, label=cid)
    for ax in axes[:, 2]:
        ax.grid(True, alpha=0.3)
    axes[0, 2].axhline(plan["solver"]["residual_target"], color="0.3", lw=0.8, ls="-.")
    axes[0, 2].set_title("(c) 前の作業（体積格子が別・3000 反復）", fontsize=9)
    axes[0, 2].legend(fontsize=7, loc="upper right")
    axes[0, 2].set_ylim(-8.5, -1)
    axes[1, 2].set_ylim(0, 60)
    axes[1, 2].set_xlabel("反復")
    fig.text(0.01, -0.01, f"灰色の帯: 定常の判定に使う最後の {win} 反復。点線: 判定の上限"
             f"（rms[Rho] {plan['solver']['plateau']['max_rms_rho']}、非物理点 {lim}）。一点鎖線: 残差の目標 "
             f"{plan['solver']['residual_target']}。", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "history.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def planform(ax, xi, y, val, vmax, xlim):
    order = np.argsort(np.abs(val))
    sc = ax.scatter(xi[order], y[order], c=val[order], s=1.0 if xlim[1] - xlim[0] > 0.5 else 3.0, cmap="RdBu_r",
                    vmin=-vmax, vmax=vmax, linewidths=0, rasterized=True)
    ax.set_xlim(*xlim)
    ax.grid(True, alpha=0.2)
    return sc


def fig_maps(run, prev, plan, out):
    geom = plan["geometry"]
    z = np.load(run / "analysis" / "hex_remap" / "d05-a00.npz")
    q = z["q"]
    old = H.load_case(prev, "ref-a05", 0.0, geom)
    new = H.load_case(run, "ref-a05", 0.0, geom)
    from scipy.spatial import cKDTree
    _, idx = cKDTree(old["xyz"]).query(new["xyz"])
    noise = new["cp"] - old["cp"][idx]
    _, idx = cKDTree(new["xyz"]).query(q)
    noise = noise[idx]
    x_le, chord = H.planform(geom, q[:, 1])
    xi = (q[:, 0] - x_le) / chord
    up = (q[:, 2] > 0) & (q[:, 1] < geom["span"] * (1 - 1e-6))
    vmax = 0.05
    panels = [(z["map_CENTER"] - z["ref_cp"], "(a) 補間の誤差\nCENTER − 基準"),
              (z["map_D02"] - z["map_D13"], "(b) 対角線の違い\nD02 − D13"),
              (z["map_CENTER"] - z["map_BILIN"], "(c) 4 分割と双一次\nCENTER − BILIN"),
              (noise, "(d) 基準の解き直しの差\n1000 反復 − 前の 3000 反復"),
              (z["ref_cp"] - z["rot_cp"], "(e) 座標系の差\n基準 − 回した基準")]
    fig, axes = plt.subplots(2, 5, figsize=(14, 7.5), sharey=True)
    for col, (v, t) in enumerate(panels):
        sc = planform(axes[0, col], xi[up], q[up, 1], v[up], vmax, (-0.02, 1.02))
        planform(axes[1, col], xi[up], q[up, 1], v[up], vmax, (-0.002, 0.04))
        axes[0, col].set_title(t, fontsize=9)
        axes[1, col].set_xlabel("翼弦方向の位置 x/c")
    axes[0, 0].set_ylabel("翼幅方向の位置 y")
    axes[1, 0].set_ylabel("翼幅方向の位置 y")
    fig.colorbar(sc, ax=axes, shrink=0.6, label="Cp の差", extend="both")
    fig.suptitle("舵角 5° の組（d05-a00 → ref-a05）、上面の基準格子の節点の値。上段: 翼面全体、下段: 前縁から x/c = 0.04 まで",
                 fontsize=10, x=0.02, ha="left")
    fig.savefig(out / "cp-diff-maps.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_bars(summary, out):
    regions = [("rest", "その他"), ("edge", "前縁・後縁の帯"), ("tip", "翼端の面")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    prev = {c["case"]: c for c in summary.get("previous", {}).get("cases", [])}
    for ax, pair in zip(axes, summary["pairs"]):
        src = pair["pair"]["source"]
        bars = [(f"{m} − 基準", METHOD_COLORS[m], {k: pair["methods"][m]["vs_reference"][k]["rms"] for k, _ in regions})
                for m in H.METHODS]
        bars.append(("D02 − D13", "0.35", {k: pair["D02_minus_D13"][k]["rms"] for k, _ in regions}))
        bars.append(("CENTER − BILIN", "0.6", {k: pair["CENTER_minus_BILIN"][k]["rms"] for k, _ in regions}))
        bars.append(("基準 − 回した基準", "0.8", {k: pair["reference_vs_rotated"][k]["rms"] for k, _ in regions}))
        ref_id = pair["pair"]["reference"]
        if ref_id in prev:
            bars.append(("基準の解き直しの差", "k", {k: prev[ref_id]["cp_diff"][k]["rms"] for k, _ in regions}))
        x = np.arange(len(regions))
        w = 0.85 / len(bars)
        for i, (label, color, vals) in enumerate(bars):
            ax.bar(x + (i - (len(bars) - 1) / 2) * w, [vals[k] for k, _ in regions], w * 0.9, color=color,
                   label=label, edgecolor="white", linewidth=0.5)
        ax.set_xticks(x, [r for _, r in regions])
        ax.set_yscale("log")
        ax.grid(True, axis="y", alpha=0.3, which="both")
        ax.set_title(f"({'ab'[summary['pairs'].index(pair)]}) {src} → {ref_id}", fontsize=9)
    axes[0].set_ylabel("Cp の差の RMS")
    h, lab = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 0.85, 1))
    fig.legend(h, lab, fontsize=7, loc="upper left", bbox_to_anchor=(0.855, 0.93))
    fig.savefig(out / "rms-by-region.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--previous", required=True)
    args = ap.parse_args()
    run, prev = Path(args.run).resolve(), Path(args.previous).resolve()
    plan = json.loads((run / "plan.json").read_text())
    summary = json.loads((HERE / "summary.json").read_text())
    plt.rcParams["font.family"] = ["Hiragino Sans", "sans-serif"]
    fig_history(run, prev, plan, HERE)
    fig_maps(run, prev, plan, HERE)
    fig_bars(summary, HERE)


if __name__ == "__main__":
    main()
