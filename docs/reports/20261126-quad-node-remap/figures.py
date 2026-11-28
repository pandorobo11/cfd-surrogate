"""四角形の節点値の補間の図。quad_remap.py から呼ぶ（make）。"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from finremap import remap  # noqa: E402

COLORS = dict(D02="#d1495b", D13="#edae49", SHORT="#8d6cab", CENTER="#00798c", BILIN="#30638e")


def one_quad(ax_row):
    """頂点の値が (0, 1, 0, 1) の正方形 1 枚を、各手法で補間した場。"""
    pts = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    quads = np.array([[0, 1, 2, 3]])
    vals = np.array([0.0, 1.0, 0.0, 1.0])
    g = np.linspace(0, 1, 201)
    X, Y = np.meshgrid(g, g)
    q = np.stack([X.ravel(), Y.ravel(), 0 * X.ravel()], 1)
    names = [("D02", "対角線 0-2"), ("D13", "対角線 1-3"), ("CENTER", "中心を足して 4 分割"), ("BILIN", "双一次")]
    for ax, (m, title) in zip(ax_row, names):
        if m == "BILIN":
            v, _ = remap.map_bilinear(pts, quads, vals, q)
        else:
            p2, tri, v2, _ = remap.split_quads(pts, quads, dict(D02="diag02", D13="diag13", CENTER="center")[m], vals)
            v, _ = remap.map_barycentric(p2, tri, v2, q)
            for t in tri:
                ax.plot(*p2[np.r_[t, t[0]], :2].T, color="w", lw=0.8)
        im = ax.contourf(X, Y, v.reshape(X.shape), levels=np.linspace(0, 1, 11), cmap="RdBu_r")
        ax.contour(X, Y, v.reshape(X.shape), levels=[0.5], colors="k", linewidths=1.0)
        for i, (x, y) in enumerate(pts[:, :2]):
            ax.annotate(f"{i}: {vals[i]:.0f}", (x, y), xytext=(4 if x < 0.5 else -30, 4 if y < 0.5 else -12),
                        textcoords="offset points", fontsize=8,
                        bbox=dict(boxstyle="round,pad=0.15", fc="w", ec="none", alpha=0.8))
        c = v.reshape(X.shape)[100, 100]
        ax.set_title(f"{m}（{title}）\n中心の値 {c:.2f}", fontsize=9)
        ax.set_aspect("equal")
        ax.set_xticks([]), ax.set_yticks([])
    return im


def convergence(ax, plane, prefix, title):
    """誤差の RMS を D02 の RMS で割った比。1 辺のセル数ごと。"""
    rows = [r for r in plane if r["case"].startswith(prefix)]
    n = np.array([r.get("nx", r.get("n")) for r in rows])
    base = np.array([r["D02"]["rms"] for r in rows])
    for m in ["D02", "D13", "SHORT", "CENTER", "BILIN"]:
        ax.plot(n, np.array([r[m]["rms"] for r in rows]) / base, marker="o", color=COLORS[m], label=m, ms=4,
                ls="--" if m in ("D13", "SHORT") else "-")
    ax.plot(n, np.array([r["D02_minus_D13"]["rms"] for r in rows]) / base, "k:", marker="x", ms=4,
            label="D02 と D13 の差")
    ax.set_xscale("log")
    ax.set_xticks(n, [str(v) for v in n])
    ax.minorticks_off()
    ax.set_xlabel("1 辺のセル数")
    ax.set_ylabel("誤差の RMS / D02 の RMS")
    ax.set_title(title, fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.text(0.03, 0.03, "D02 の RMS: " + ", ".join(f"{v:.1e}" for v in base), transform=ax.transAxes, fontsize=7)


def make(figdir, plane, curved, geom):
    plt.rcParams["font.family"] = ["Hiragino Sans", "sans-serif"]
    fig = plt.figure(figsize=(12, 7.0))
    top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.1])
    axes = top.subplots(1, 4)
    im = one_quad(axes)
    top.colorbar(im, ax=axes, shrink=0.8, label="補間値")
    top.suptitle("(a) 頂点の値が (0, 1, 0, 1) の正方形 1 枚（黒線は値 0.5、白線は分けた三角形）", fontsize=10, x=0.02,
                 ha="left")
    ax1, ax2, ax3 = bottom.subplots(1, 3, sharey=True)
    convergence(ax1, plane, "A-r", "(b) 平面・規則的な格子")
    convergence(ax2, plane, "A-j", "(c) 平面・面内で乱した格子")
    convergence(ax3, curved, "C-j", "(d) 曲がった面（ねじれた四角形）・面内で乱した格子")
    ax1.set_ylim(0.6, 1.25)
    ax1.legend(fontsize=7, ncol=2, loc="upper right")
    fig.savefig(Path(figdir) / "quad-methods.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
