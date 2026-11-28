"""翼端なしの構造格子の翼の Cp の補間の図。tipless_remap.py の summary.json と配列から作る。

使い方（リポジトリの直下で）:
  python3 docs/reports/20261127-fin-tipless-hex-remap/figures.py results/finremap/fin-tipless-m2-20261127 \
      --arrays results/finremap/fin-tipless-m2-20261127/analysis/tipless_remap
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
import sys  # noqa: E402

sys.path.insert(0, str(HERE.parents[2]))
from finremap.mesh import planform  # noqa: E402

CASE_COLORS = {"ref": "#30638e", "d05": "#d1495b", "d10": "#d1495b", "rot": "#00798c"}
METHODS = ["D02", "D13", "SHORT", "CENTER", "BILIN"]
METHOD_COLORS = dict(D02="#d1495b", D13="#edae49", SHORT="#8d6cab", CENTER="#00798c", BILIN="#30638e")


def history(path):
    rows = list(csv.reader(open(path, newline="")))
    keys = [k.strip().strip('"') for k in rows[0]]
    a = np.array([[float(v) for v in r] for r in rows[1:]])
    return {k: a[:, i] for i, k in enumerate(keys)}


def fig_history(run, plan, out):
    target = plan["solver"]["residual_target"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
    for col, delta in enumerate(["05", "10"]):
        for cid in [f"ref-a{delta}", f"d{delta}-a00", f"rot{delta}-a00"]:
            h = history(run / "cases" / cid / "history.csv")
            kind = cid.split("-")[0][:3]
            ls = "--" if kind == "rot" else "-"
            axes[0, col].plot(h["Inner_Iter"], h["rms[Rho]"], color=CASE_COLORS[kind], lw=0.8, ls=ls, label=cid)
            axes[1, col].plot(h["Inner_Iter"], h["Nonphysical_Points"], color=CASE_COLORS[kind], lw=0.8, ls=ls,
                              label=cid)
        axes[0, col].axhline(target, color="0.3", lw=0.8, ls="-.")
        axes[0, col].set_title(f"({'ab'[col]}) 舵角・迎角 {int(delta)}° の組", fontsize=9)
        axes[0, col].legend(fontsize=7, loc="upper right")
        axes[0, col].set_ylim(-9, -1)
        axes[1, col].set_xlabel("反復")
        for ax in axes[:, col]:
            ax.grid(True, alpha=0.3)
    axes[0, 0].set_ylabel("log10 rms[Rho]")
    axes[1, 0].set_ylabel("非物理点の数")
    fig.text(0.01, -0.01, f"一点鎖線: 残差の目標 {target}。", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "history.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def planform_map(ax, xi, y, val, vmax, xlim):
    order = np.argsort(np.abs(val))
    sc = ax.scatter(xi[order], y[order], c=val[order], s=1.5 if xlim[1] - xlim[0] > 0.5 else 4.0, cmap="RdBu_r",
                    vmin=-vmax, vmax=vmax, linewidths=0, rasterized=True)
    ax.set_xlim(*xlim)
    ax.grid(True, alpha=0.2)
    return sc


def fig_maps(plan, arrays, out):
    geom = plan["geometry"]
    z = np.load(arrays / "d05-a00.npz")
    s = np.load(arrays / "d05-a00-spline.npz")
    q = z["q"]
    x_le, chord = planform(geom, q[:, 1])
    xi = (q[:, 0] - x_le) / chord
    up = q[:, 2] > 0
    vmax = 0.05
    panels = [(z["map_CENTER"] - z["ref_cp"], "(a) 別に解いた基準との差\nCENTER − 基準"),
              (z["map_CENTER"] - s["truth"], "(b) 補間だけの誤差\nCENTER − スプライン"),
              (z["map_D02"] - z["map_D13"], "(c) 対角線の違い\nD02 − D13"),
              (z["map_CENTER"] - z["map_BILIN"], "(d) 4 分割と双一次\nCENTER − BILIN"),
              (z["ref_cp"] - z["rot_cp"], "(e) 座標系の差\n基準 − 回した基準")]
    fig, axes = plt.subplots(2, 5, figsize=(14, 7.5), sharey=True)
    for col, (v, t) in enumerate(panels):
        sc = planform_map(axes[0, col], xi[up], q[up, 1], v[up], vmax, (-0.02, 1.02))
        planform_map(axes[1, col], xi[up], q[up, 1], v[up], vmax, (-0.002, 0.04))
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
    regions = [("rest", "その他"), ("edge", "前縁・後縁の帯")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for n, (ax, pair) in enumerate(zip(axes, summary["pairs"])):
        sp = pair["spline_test"]
        bars = [(f"{m} − 基準", METHOD_COLORS[m], "", {k: pair["methods"][m]["vs_reference"][k]["rms"] for k, _ in regions})
                for m in METHODS]
        bars += [(f"{m} − スプライン", METHOD_COLORS[m], "///", {k: sp["methods"][m]["vs_spline"][k]["rms"] for k, _ in regions})
                 for m in METHODS]
        bars.append(("基準 − 回した基準", "0.8", "", {k: pair["reference_vs_rotated"][k]["rms"] for k, _ in regions}))
        x = np.arange(len(regions))
        w = 0.85 / len(bars)
        for i, (label, color, hatch, vals) in enumerate(bars):
            ax.bar(x + (i - (len(bars) - 1) / 2) * w, [vals[k] for k, _ in regions], w * 0.9, color=color, hatch=hatch,
                   label=label, edgecolor="white", linewidth=0.5)
        ax.set_xticks(x, [r for _, r in regions])
        ax.set_yscale("log")
        ax.grid(True, axis="y", alpha=0.3, which="both")
        ax.set_title(f"({'ab'[n]}) {pair['pair']['source']} → {pair['pair']['reference']}", fontsize=9)
    axes[0].set_ylabel("Cp の差の RMS")
    h, lab = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 0.83, 1))
    fig.legend(h, lab, fontsize=7, loc="upper left", bbox_to_anchor=(0.835, 0.95))
    fig.savefig(out / "rms-by-region.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--arrays", required=True)
    args = ap.parse_args()
    run = Path(args.run).resolve()
    plan = json.loads((run / "plan.json").read_text())
    summary = json.loads((HERE / "summary.json").read_text())
    plt.rcParams["font.family"] = ["Hiragino Sans", "sans-serif"]
    fig_history(run, plan, HERE)
    fig_maps(plan, Path(args.arrays), HERE)
    fig_bars(summary, HERE)


if __name__ == "__main__":
    main()
