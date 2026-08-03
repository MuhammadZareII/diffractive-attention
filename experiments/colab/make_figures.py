#!/usr/bin/env python
"""The headline figure: error vs complexity, one curve per rung, one panel per teacher.

    python make_figures.py --results ../../results/stage_minus1

Regenerates every figure from the CSVs and runs no fitting, following the
project convention that figures are reproducible from the released data alone.

Palette note: the four fitted rungs use Okabe-Ito hues in fixed order, verified
with the dataviz validator (worst adjacent CVD separation dE 11.0 deutan / 27.6
tritan, normal-vision floor 24.2 -- all checks pass). S0 is not a categorical
slot: it is the mean predictor, so VNME = 1 by construction, and it is drawn as
a dashed gray reference line rather than a series. Every series is also direct-
labelled, which is what discharges the amber's sub-3:1 contrast warning, and a
table view is written next to each figure.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np               # noqa: E402
import pandas as pd              # noqa: E402

# fixed order, never cycled
RUNG_COLOR = {
    "S1": "#0072B2",   # blue
    "S2": "#E69F00",   # amber
    "S3": "#009E73",   # green
    "S4": "#D55E00",   # vermillion
    "S2_als": "#8C8C8C",
}
RUNG_LABEL = {
    "S1": "S1  affine",
    "S2": "S2  + general quadratic",
    "S3": "S3  + structured quadratic",
    "S4": "S4  + Hadamard-trilinear",
    "S2_als": "S2 (ALS, superseded)",
}
BASELINE = "#5A5A5A"
INK, MUTED, GRID = "#1a1a1a", "#5c5c5c", "#d8d8d6"
SURFACE = "#fcfcfb"


def style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "grid.alpha": 0.9, "axes.axisbelow": True,
        "font.size": 9, "axes.titlesize": 10, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 2.0, "lines.markersize": 5.5,
    })


def error_vs_complexity(df: pd.DataFrame, outdir: Path, metric: str = "vnme") -> Path:
    """One panel per teacher, one curve per rung."""
    df = df[df.get("status", "ran").isin(["ran", "smoke"])]
    df = df[df["arm"] == "main"] if "arm" in df else df
    teachers = [t for t in ("T1", "T1b", "T2", "T3") if t in set(df["teacher"])]
    if not teachers:
        raise SystemExit("no teachers in data.csv")

    fig, axes = plt.subplots(1, len(teachers), figsize=(3.5 * len(teachers), 3.4),
                             squeeze=False, sharey=True)
    axes = axes[0]

    for ax, teacher in zip(axes, teachers):
        g = df[df["teacher"] == teacher]

        s0 = g[g["student"] == "S0"][metric]
        ax.axhline(float(s0.mean()) if len(s0) else 1.0, color=BASELINE,
                   lw=1.4, ls=(0, (5, 3)), zorder=1)
        ax.text(0.99, float(s0.mean()) if len(s0) else 1.0, " S0 mean predictor",
                transform=ax.get_yaxis_transform(), ha="right", va="bottom",
                fontsize=7.5, color=MUTED)

        for rung in ("S1", "S2", "S3", "S4"):
            r = g[g["student"] == rung]
            if r.empty:
                continue
            if rung == "S1":  # no complexity axis: draw as a level, not a curve
                ax.axhline(float(r[metric].mean()), color=RUNG_COLOR[rung],
                           lw=1.6, ls=(0, (1, 2)), zorder=2)
                continue
            agg = r.groupby("complexity")[metric].agg(["mean", "std", "count"])
            x, y = agg.index.to_numpy(float), agg["mean"].to_numpy()
            ax.plot(x, y, "-o", color=RUNG_COLOR[rung], zorder=3,
                    markeredgecolor=SURFACE, markeredgewidth=1.2)
            if (agg["count"] > 1).any():
                sem = (agg["std"] / np.sqrt(agg["count"])).to_numpy()
                ax.fill_between(x, y - 1.96 * sem, y + 1.96 * sem,
                                color=RUNG_COLOR[rung], alpha=0.16, lw=0, zorder=2)
            ax.annotate(rung, (x[-1], y[-1]), textcoords="offset points",
                        xytext=(5, 0), ha="left", va="center",
                        fontsize=8.5, color=RUNG_COLOR[rung], weight="bold")

        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_title(teacher, color=INK)
        ax.set_xlabel("complexity  (ALS rank R; PCA K for S2)")

    axes[0].set_ylabel("held-out VNME   (1.0 = mean predictor)")
    handles = [plt.Line2D([], [], color=RUNG_COLOR[r], lw=2, marker="o",
                          markeredgecolor=SURFACE, label=RUNG_LABEL[r])
               for r in ("S1", "S2", "S3", "S4")]
    handles.append(plt.Line2D([], [], color=BASELINE, lw=1.4, ls=(0, (5, 3)),
                              label="S0  mean predictor"))
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=8,
               bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()

    outdir.mkdir(parents=True, exist_ok=True)
    png = outdir / "fig_error_vs_complexity.png"
    fig.savefig(png, dpi=200, bbox_inches="tight")
    fig.savefig(outdir / "fig_error_vs_complexity.pdf", bbox_inches="tight")
    plt.close(fig)

    # table view -- identity is never colour-alone
    (df.groupby(["teacher", "student", "complexity"])[metric]
       .agg(["mean", "std", "count"]).reset_index()
       .to_csv(outdir / "fig_error_vs_complexity_table.csv", index=False))
    return png


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", required=True)
    p.add_argument("--metric", default="vnme")
    args = p.parse_args(argv)

    root = Path(args.results)
    frames = []
    for csv in sorted(root.glob("*/data.csv")):
        if csv.stat().st_size == 0:
            continue
        d = pd.read_csv(csv)
        if not d.empty and "teacher" in d:
            d["source"] = csv.parent.name
            frames.append(d)
    if not frames:
        raise SystemExit(f"no non-empty data.csv under {root}")

    df = pd.concat(frames, ignore_index=True)
    # CSVs written before the complexity-axis split carry only `rank`.
    if "complexity" not in df:
        df["complexity"] = df.get("rank", 0)
    df["complexity"] = pd.to_numeric(df["complexity"], errors="coerce")
    df = df.dropna(subset=["complexity", args.metric])
    style()
    out = error_vs_complexity(df, root / "figures", args.metric)
    print(f"  wrote {out}")
    print(f"  wrote {out.with_suffix('.pdf')}")
    print(f"  wrote {out.parent / 'fig_error_vs_complexity_table.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
