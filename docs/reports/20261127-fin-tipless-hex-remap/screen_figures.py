"""短い試し（screen.py）の図: 残差の経過と、後縁のまわりの構造格子（丸い後縁と尖った後縁）。

使い方（リポジトリの直下で）:
  python3 docs/reports/20261127-fin-tipless-hex-remap/screen_figures.py results/finremap
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from finremap import structured  # noqa: E402

RUNS = [("round", "roe", "R1 丸い後縁・Roe", "#30638e", "-"), ("round", "slau2", "R2 丸い後縁・SLAU2", "#30638e", "--"),
        ("sharp", "roe", "S1 尖った後縁・Roe", "#d1495b", "-"), ("sharp", "slau2", "S2 尖った後縁・SLAU2", "#d1495b", "--")]


def history(path):
    rows = list(csv.reader(open(path, newline="")))
    keys = [k.strip().strip('"') for k in rows[0]]
    a = np.array([[float(v) for v in r] for r in rows[1:]])
    return {k: a[:, i] for i, k in enumerate(keys)}


def main():
    root = Path(sys.argv[1]).resolve()
    plt.rcParams["font.family"] = ["Hiragino Sans", "sans-serif"]
    fig = plt.figure(figsize=(13, 4.6))
    ax = fig.add_subplot(1, 3, 1)
    for te, fl, label, color, ls in RUNS:
        h = history(root / f"fin-tipless-screen-{te}-{fl}-20261127" / "cases" / "ref-a10" / "history.csv")
        ax.plot(h["Inner_Iter"], h["rms[Rho]"], color=color, ls=ls, lw=0.9, label=label)
    ax.axhline(-5.5, color="0.4", lw=0.7, ls=":")
    ax.set_xlabel("反復")
    ax.set_ylabel("log10 rms[Rho]")
    ax.set_ylim(-7, -2)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7)
    ax.set_title("(a) ref-a10、制限関数を固定しない", fontsize=9)
    for n, (te, run) in enumerate([("round", "fin-tipless-m2-20261127"), ("sharp", "fin-tipless-sharp-m2-20261127")]):
        plan = json.loads((root / run / "plan.json").read_text())
        m = plan["meshes"]["ref"]
        geom = {"trailing_edge": "round", **plan["geometry"]}
        g, _ = structured.points(geom, {**structured.DOMAIN, **plan["domain"]}, {k: m[k] for k in structured.SPEC}, 0.0)
        P = g[41]  # 翼幅の 1 断面 (n_normal, n_around, 3)
        a = fig.add_subplot(1, 3, 2 + n)
        sel = slice(150, 235)
        for j in range(0, P.shape[0], 2):
            a.plot(P[j, sel, 0], P[j, sel, 2], color="0.55", lw=0.3)
        for i in range(150, 235):
            a.plot(P[:, i, 0], P[:, i, 2], color="#00798c" if i in (191, 192, 193) else "0.75",
                   lw=1.0 if i in (191, 192, 193) else 0.3)
        a.set_xlim(0.6, 2.4)
        a.set_ylim(-0.9, 0.9)
        a.set_aspect("equal")
        a.set_xlabel("x")
        a.set_title(f"({'bc'[n]}) {'丸い後縁' if te == 'round' else '尖った後縁'}の格子（後縁のまわり、y = 0.5 の断面）\n"
                    "緑: 後縁の点とその両隣から出る格子線", fontsize=9)
    fig.tight_layout()
    fig.savefig(HERE / "screen.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
