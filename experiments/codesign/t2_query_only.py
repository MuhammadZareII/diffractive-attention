"""T2 -- query-only control.  Budget 15 min.

QUESTION. S1 fits an affine map of the whole flattened sequence and reaches
R^2 = 0.933 on layer 1 / T1. How much of that is contextual work at all?

The surrogate ladder measures what S3 and S4 add *over the affine base*. If that
base already reaches its accuracy without using context, then the residual the
higher-order rungs compete over is not a contextual residual, and the reading of
the whole ladder changes.

FIVE VARIANTS, one fitting path, one set of splits:

    S1-full        vec(H)                    the existing baseline, reproduced
    S1-query       h_q alone                 is context used at all?
    S1-querypool   [h_q, sum_j h_j]          first-order pooling only
    S1-shuffled    vec(H), context permuted  capacity-matched null
    S1-position    one-hot(n_real)           trivial positional behaviour

On S1-shuffled. Its job is NOT to repeat S1-query. It keeps the full 4096
features and the true query token, and destroys only the *pairing* between a
sample's context and its target. So it holds capacity fixed and removes real
context, which is exactly the control S1-query cannot be: S1-query changes both
at once. S1-full minus S1-shuffled is the contextual contribution with the
overfitting advantage of 4096 features already subtracted.

On S1-position. t_idx is 0 for every row (CLS query) and the mask is contiguous,
so the entire positional content of a row is its real-token count. one-hot of
that count is therefore the complete position-only feature set, not a proxy.

REUSE. Splits, masking convention, ridge path and metrics all come from s1lib.
Nothing here reimplements a fitting or scoring rule.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "experiments" / "colab"))

from s1lib import config as cfg          # noqa: E402
from s1lib import contract               # noqa: E402
from s1lib.linalg import ridge_multioutput  # noqa: E402
from s1lib.metrics import evaluate       # noqa: E402

BUDGET_S = 15 * 60
RIDGE_FLOOR = 1e-16

# The layer-1 S1 value the existing L5 run reported, used as a known-answer
# check on the design matrix and the ridge path before anything new is trusted.
L5_S1_LAYER1_T1_VNME = 0.067193

CACHES = {
    0: "bert-tiny_L0_H0_f878e461185d25a1.npz",
    1: "bert-tiny_L1_H0_ef6fac6499d100dc.npz",
}

# Written into summary.json BEFORE any result is seen. The brief requires the
# consequence to be recorded in advance precisely because it is the kind of
# result that invites reinterpretation after the fact.
PREREGISTERED = {
    "recorded": "before any variant was fitted",
    "primary_quantity": "test VNME of S1-query relative to S1-full",
    "if_query_alone_is_close_to_full": {
        "threshold": "S1-query within ~10% of S1-full's R^2, i.e. R^2 >~ 0.90",
        "consequence": (
            "Most of what the affine base explains is not contextual. The "
            "ladder's higher-order rungs would then be competing over a "
            "residual that is largely query-local, and section 3 of the "
            "proposal must be reworded: the S4-S3 gap could not be described "
            "as a statement about contextual mixing. It would remain a valid "
            "statement about approximating the head's output."),
    },
    "if_query_alone_is_far_below_full": {
        "consequence": (
            "The affine base genuinely uses context, and the ladder's framing "
            "stands as written."),
    },
    "if_shuffled_is_close_to_full": {
        "consequence": (
            "The 4096-feature base is exploiting capacity and marginal "
            "statistics rather than the true context-target pairing. This "
            "would be a stronger warning than a high S1-query, because it "
            "would mean the baseline is partly fitting noise that the "
            "higher-order rungs also have access to."),
    },
    "if_position_alone_is_high": {
        "consequence": (
            "The teacher's output is substantially predictable from sequence "
            "length alone, which would make every VNME in the study harder to "
            "interpret and would require a length-matched control."),
    },
    "not_a_test_of": (
        "whether the cubic term is needed. T2 constrains the interpretation of "
        "the affine baseline only."),
}


def load(layer: int, cache_dir: pathlib.Path):
    z = np.load(cache_dir / CACHES[layer], allow_pickle=True)
    H = z["H"].astype(np.float64)
    mask = z["mask"]
    H = H * mask[:, :, None]                 # padded rows zeroed, as in s1lib
    return {
        "H": H, "mask": mask, "t_idx": z["t_idx"],
        "Y": {"T1": z["Y_T1"].astype(np.float64),
              "T3": z["Y_T3"].astype(np.float64)},
        "splits": {"train": z["idx_train"], "val": z["idx_val"],
                   "test": z["idx_test"]},
        "meta": json.loads(str(z["meta"])),
    }


def designs(d: dict, seed: int = 0) -> dict:
    """The five feature matrices. Each is (N, p) and shares one row order."""
    H, mask, t = d["H"], d["mask"], d["t_idx"]
    N, L, dm = H.shape
    hq = H[np.arange(N), t, :]                       # (N, 128) query state
    pool = H.sum(axis=1)                             # (N, 128) masked already

    # Context permuted ACROSS samples, query token preserved. Capacity and
    # marginal statistics are unchanged; only the pairing is destroyed.
    rng = np.random.default_rng(seed)
    perm = rng.permutation(N)
    Hs = H[perm].copy()
    Hs[np.arange(N), t, :] = hq                      # put each row's own query back

    n_real = mask.sum(axis=1).astype(int)
    onehot = np.zeros((N, L + 1))
    onehot[np.arange(N), n_real] = 1.0

    return {
        "S1-full":      H.reshape(N, L * dm),
        "S1-query":     hq,
        "S1-querypool": np.concatenate([hq, pool], axis=1),
        "S1-shuffled":  Hs.reshape(N, L * dm),
        "S1-position":  onehot,
    }


def fit_variant(F, Y, splits, grid):
    """Closed-form ridge, lambda chosen on validation, reported on test.

    Selection extends below the grid floor when the optimum pins there: the
    affine block on real data selects essentially zero ridge, and a grid whose
    floor is 1e-4 reports a penalty the grid chose rather than validation did.
    """
    tr, va, te = splits["train"], splits["val"], splits["test"]
    ymean = Y[tr].mean(axis=0)

    def score(lam):
        W, c = ridge_multioutput(F[tr], Y[tr], lam)
        pred = lambda idx: F[idx] @ W.T + c          # noqa: E731
        return (evaluate(Y[va], pred(va), ymean)["vnme"], W, c)

    cand = list(grid)
    best = min(((score(l)[0], l) for l in cand))[1]
    extended = False
    if best == min(cand):                            # pinned at the floor
        v_floor, _, _ = score(RIDGE_FLOOR)
        v_best, _, _ = score(best)
        if v_floor < v_best:
            best, extended = RIDGE_FLOOR, True

    _, W, c = score(best)
    pred_te = F[te] @ W.T + c
    m = evaluate(Y[te], pred_te, ymean)
    m_va = evaluate(Y[va], F[va] @ W.T + c, ymean)
    return {
        "vnme": m["vnme"], "r2": m["r2"], "cosine": m["cosine"],
        "val_vnme": m_va["vnme"], "ridge": best,
        "ridge_extended_below_grid": extended,
        "ridge_at_grid_edge": bool(best in (min(cand), max(cand))),
        "n_features": int(F.shape[1]),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", default=str(REPO / "results" / "stage_minus1" / "_cache"))
    ap.add_argument("--outdir", default=str(REPO / "results" / "codesign"))
    ap.add_argument("--layers", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--teachers", nargs="+", default=["T1", "T3"])
    args = ap.parse_args()

    cache_dir = pathlib.Path(args.cache_dir)
    outdir = pathlib.Path(args.outdir) / "T2_query_only"
    grid = cfg.DEFAULT_FIT.ridge_grid
    variants = ["S1-full", "S1-query", "S1-querypool", "S1-shuffled", "S1-position"]

    n_cells = len(args.layers) * len(args.teachers) * len(variants)
    print("=" * 72)
    print("T2 -- query-only control")
    print("=" * 72)
    print(f"  layers   {args.layers}")
    print(f"  teachers {args.teachers}")
    print(f"  variants {variants}")
    print(f"  ridge    {len(grid)} values, {grid[0]:g} .. {grid[-1]:g}"
          f"  (+ floor {RIDGE_FLOOR:g} when pinned)")
    print(f"  cells    {n_cells}")
    print(f"  budget   {BUDGET_S}s;  >2x is a stop-and-report condition")
    print()
    print("  PRE-REGISTERED, recorded before any fit:")
    print("    if S1-query reaches R^2 >~ 0.90, most of what the affine base")
    print("    explains is NOT contextual, and section 3 must be reworded.")
    print()

    t0 = time.perf_counter()
    rows, known_answer = [], None

    for layer in args.layers:
        d = load(layer, cache_dir)
        F = designs(d)
        is_ctrl = bool(d["meta"].get("is_positive_control", layer == 0))
        print(f"  --- layer {layer}{'  [positive control]' if is_ctrl else ''} ---")

        for teacher in args.teachers:
            Y = d["Y"][teacher]
            for v in variants:
                r = fit_variant(F[v], Y, d["splits"], grid)
                r.update(model="bert-tiny", layer=layer, head=0, teacher=teacher,
                         variant=v, is_positive_control=is_ctrl,
                         n_train=len(d["splits"]["train"]),
                         n_test=len(d["splits"]["test"]))
                rows.append(r)
                edge = "  <-- rail" if r["ridge_at_grid_edge"] and not r["ridge_extended_below_grid"] else ""
                print(f"    {teacher} {v:<13s} p={r['n_features']:<5d} "
                      f"VNME={r['vnme']:.6f}  R2={r['r2']:.6f}  "
                      f"lam={r['ridge']:.3g}{edge}")

                if layer == 1 and teacher == "T1" and v == "S1-full":
                    known_answer = r["vnme"]
        print()

    elapsed = time.perf_counter() - t0

    # Known-answer check: the reproduced baseline must match what L5 reported.
    ka = {"expected": L5_S1_LAYER1_T1_VNME, "measured": known_answer}
    if known_answer is not None:
        ka["rel_dev"] = abs(known_answer - L5_S1_LAYER1_T1_VNME) / L5_S1_LAYER1_T1_VNME
        ka["verdict"] = "PASS" if ka["rel_dev"] < 0.02 else "FAIL"
        ka["detail"] = (
            f"S1-full on layer 1 / T1 reproduces L5's S1 to "
            f"{ka['rel_dev']*100:.2f}% (need <2%). This checks the design "
            f"matrix, masking, splits and ridge path against the existing "
            f"harness before any new variant is believed.")
    else:
        ka["verdict"] = "NOT_RUN"

    print("=" * 72)
    print(f"  known-answer: {ka['verdict']}  {ka.get('detail','')}")
    print(f"  done in {elapsed:.1f}s of {BUDGET_S}s budget")
    print("=" * 72)

    def get(layer, teacher, v):
        for r in rows:
            if r["layer"] == layer and r["teacher"] == teacher and r["variant"] == v:
                return r
        return None

    headline = {}
    for layer in args.layers:
        for teacher in args.teachers:
            full, q = get(layer, teacher, "S1-full"), get(layer, teacher, "S1-query")
            sh, pos = get(layer, teacher, "S1-shuffled"), get(layer, teacher, "S1-position")
            pool = get(layer, teacher, "S1-querypool")
            if not (full and q):
                continue
            headline[f"L{layer}_{teacher}"] = {
                "full_r2": full["r2"], "query_r2": q["r2"],
                "querypool_r2": pool["r2"] if pool else None,
                "shuffled_r2": sh["r2"] if sh else None,
                "position_r2": pos["r2"] if pos else None,
                "query_frac_of_full_r2": q["r2"] / full["r2"] if full["r2"] else None,
                "contextual_gain_over_query": full["r2"] - q["r2"],
                "contextual_gain_over_shuffled": (full["r2"] - sh["r2"]) if sh else None,
                "is_positive_control": full["is_positive_control"],
            }

    summary = {
        "experiment": "T2_query_only",
        "status": "ran",
        "question": ("how much of the affine baseline's accuracy is contextual "
                     "work, as opposed to query-local or positional"),
        "preregistration": PREREGISTERED,
        "known_answer_check": ka,
        "headline": headline,
        "budget_s": BUDGET_S, "elapsed_s": elapsed,
        "over_budget": elapsed > BUDGET_S,
        "stop_and_report": elapsed > 2 * BUDGET_S,
        "ridge_grid": [float(g) for g in grid],
        "ridge_floor_when_pinned": RIDGE_FLOOR,
        "caveats": [
            "layer 0 is a POSITIVE CONTROL, not a result: the hidden state is "
            "embedding+position then LayerNorm, so it lies on a finite set and "
            "is trivially predictable. Read layer 1 only.",
            "S1-shuffled shares S1-full's 4096 features; the comparison "
            "isolates real context from capacity, which S1-query cannot.",
            "one seed for the shuffle permutation; no confidence interval.",
        ],
        "config_fingerprint": contract.config_fingerprint(
            experiment="T2", layers=sorted(args.layers),
            teachers=sorted(args.teachers), variants=variants,
            ridge_grid=[float(g) for g in grid], ridge_floor=RIDGE_FLOOR,
            caches={k: CACHES[k] for k in sorted(args.layers)}),
        "provenance": contract.provenance(),
    }

    contract.write_outputs(outdir, "T2_query_only", rows, summary)
    print(f"\n  wrote {outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
