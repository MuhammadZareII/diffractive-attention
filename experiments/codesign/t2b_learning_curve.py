"""T2b -- is the pooled baseline's win a data-regime artefact?  Budget 15 min.

QUESTION. T2 found that a 256-feature affine model, [h_q, sum_j h_j], beats the
4096-feature vec(H) model: VNME 0.049036 against 0.067193, a 27% improvement on
sixteen times fewer features. The shuffled control showed why -- 4096 features
on 7082 training rows overfit badly enough that FAKE context (R^2 0.599) scores
below NO context (R^2 0.827).

That diagnosis has a consequence worth testing before the finding is built on.
If the pool wins because vec(H) overfits, then the win is a statement about the
DATA REGIME, not about the function: with enough training rows the 4096-feature
model should catch up and eventually overtake, since it strictly contains the
pooled features. If instead the gap is flat or widening in n, the pooled form is
genuinely the better model for this head and the finding is structural.

METHOD. Refit the affine variants on nested subsamples of the TRAINING split,
with validation and test held fixed. Only the training size varies; the ridge
path, the splits and the metric are the ones T2 used, imported rather than
reimplemented.

READ THE GAP, NOT THE LEVELS. Every variant improves with n. The quantity that
answers the question is

    gap(n) = VNME_full(n) - VNME_querypool(n)

shrinking gap  -> vec(H) is catching up; the win is a small-data effect
flat/widening  -> the pooled form is structurally better here

INTERPRETATION RECORDED BEFORE RUNNING. If the gap at n = 7082 is smaller than
at n = 1000 by a clear margin and trending to zero, note N9 must be qualified:
the residual framing would then be sensitive to corpus size, and re-expressing
section 3 against the pooled base would be premature. If the gap is flat or
widening, N9 stands as written.
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "experiments" / "colab"))
sys.path.insert(0, str(HERE))

from s1lib import config as cfg          # noqa: E402
from s1lib import contract               # noqa: E402
from t2_query_only import designs, load, fit_variant  # noqa: E402

BUDGET_S = 15 * 60
SIZES = (1000, 2000, 4000, 7082)
VARIANTS = ("S1-full", "S1-querypool", "S1-query")
N_DRAWS = 3            # subsample draws per size; the full size has only one


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", default=str(REPO / "results" / "stage_minus1" / "_cache"))
    ap.add_argument("--outdir", default=str(REPO / "results" / "codesign"))
    ap.add_argument("--layer", type=int, default=1)
    ap.add_argument("--teachers", nargs="+", default=["T1", "T3"])
    args = ap.parse_args()

    outdir = pathlib.Path(args.outdir) / "T2b_learning_curve"
    grid = cfg.DEFAULT_FIT.ridge_grid

    print("=" * 72)
    print("T2b -- learning curve of the affine baselines")
    print("=" * 72)
    print(f"  layer {args.layer}, teachers {args.teachers}")
    print(f"  train sizes {SIZES}   draws {N_DRAWS} (1 at full size)")
    print(f"  variants {list(VARIANTS)}")
    print(f"  budget {BUDGET_S}s;  >2x is a stop-and-report condition")
    print()
    print("  PRE-REGISTERED: if the full-vs-pool gap shrinks clearly toward")
    print("  zero with n, note N9 must be qualified -- the pooled baseline's")
    print("  advantage would be a small-data effect, not a structural one.")
    print()

    t0 = time.perf_counter()
    d = load(args.layer, pathlib.Path(args.cache_dir))
    F = designs(d)
    tr_all = d["splits"]["train"]
    rows = []

    for teacher in args.teachers:
        Y = d["Y"][teacher]
        print(f"  --- {teacher} ---")
        for n in SIZES:
            draws = 1 if n >= len(tr_all) else N_DRAWS
            per = {v: [] for v in VARIANTS}
            for s in range(draws):
                rng = np.random.default_rng(1000 + s)
                sub = tr_all if n >= len(tr_all) else rng.choice(tr_all, n, replace=False)
                splits = {"train": sub, "val": d["splits"]["val"],
                          "test": d["splits"]["test"]}
                for v in VARIANTS:
                    r = fit_variant(F[v], Y, splits, grid)
                    per[v].append(r["vnme"])
                    rows.append({**r, "teacher": teacher, "variant": v,
                                 "n_train": int(n), "draw": s,
                                 "layer": args.layer})
            mean = {v: float(np.mean(per[v])) for v in VARIANTS}
            gap = mean["S1-full"] - mean["S1-querypool"]
            sd = (f"  sd_full={np.std(per['S1-full']):.5f}" if draws > 1 else "")
            print(f"    n={n:<5d} full={mean['S1-full']:.6f}  "
                  f"pool={mean['S1-querypool']:.6f}  "
                  f"query={mean['S1-query']:.6f}   gap={gap:+.6f}{sd}")
        print()

    elapsed = time.perf_counter() - t0

    # The verdict is about the TREND of the gap, so compute it explicitly.
    trend = {}
    for teacher in args.teachers:
        g = {}
        for n in SIZES:
            f = np.mean([r["vnme"] for r in rows
                         if r["teacher"] == teacher and r["n_train"] == n
                         and r["variant"] == "S1-full"])
            p = np.mean([r["vnme"] for r in rows
                         if r["teacher"] == teacher and r["n_train"] == n
                         and r["variant"] == "S1-querypool"])
            g[n] = float(f - p)
        first, last = g[SIZES[0]], g[SIZES[-1]]
        shrink = (first - last) / first if first else float("nan")
        trend[teacher] = {
            "gap_by_n": {str(k): v for k, v in g.items()},
            "gap_first": first, "gap_last": last,
            "fraction_closed": shrink,
            "verdict": ("closing -- N9 needs qualifying" if shrink > 0.5 else
                        "narrowing but far from closed" if shrink > 0.15 else
                        "flat or widening -- N9 stands"),
        }

    print("=" * 72)
    for teacher, t in trend.items():
        print(f"  {teacher}: gap {t['gap_first']:+.6f} (n={SIZES[0]}) -> "
              f"{t['gap_last']:+.6f} (n={SIZES[-1]})  "
              f"closed {t['fraction_closed']*100:.0f}%  |  {t['verdict']}")
    print(f"  done in {elapsed:.1f}s of {BUDGET_S}s budget")
    print("=" * 72)

    summary = {
        "experiment": "T2b_learning_curve",
        "status": "ran",
        "question": ("is the pooled affine baseline's advantage over vec(H) a "
                     "small-data overfitting effect or a structural one"),
        "method": ("nested subsamples of the training split; validation and "
                   "test held fixed; ridge path, splits and metric imported "
                   "from T2 rather than reimplemented"),
        "read_the_gap_not_the_levels": (
            "every variant improves with n; the question is whether "
            "VNME_full - VNME_querypool trends to zero"),
        "trend": trend,
        "sizes": list(SIZES), "draws_per_size": N_DRAWS,
        "budget_s": BUDGET_S, "elapsed_s": elapsed,
        "over_budget": elapsed > BUDGET_S,
        "stop_and_report": elapsed > 2 * BUDGET_S,
        "caveats": [
            "subsamples are drawn from the same 7082-row training split, so "
            "the largest point is the full set and has no draw-to-draw "
            "variance. The curve cannot be extrapolated past n = 7082; it can "
            "only show the direction of travel.",
            "layer 1 only. Layer 0 is a positive control.",
            "the ridge grid is re-selected at every size, so the comparison is "
            "between well-regularised models at each n rather than between one "
            "fixed penalty applied to different sample counts.",
        ],
        "config_fingerprint": contract.config_fingerprint(
            experiment="T2b", layer=args.layer, sizes=list(SIZES),
            variants=list(VARIANTS), draws=N_DRAWS,
            teachers=sorted(args.teachers),
            ridge_grid=[float(g) for g in grid]),
        "provenance": contract.provenance(),
    }

    contract.write_outputs(outdir, "T2b_learning_curve", rows, summary)
    print(f"\n  wrote {outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
