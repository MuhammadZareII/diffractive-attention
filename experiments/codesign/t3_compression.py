"""T3 -- S2 compression sweep on real data.  Budget 20 min.

QUESTION. How far can the input be compressed before accuracy suffers? This is
the direct price of N_i in the plane-count relation K >~ 2*N_i*N_o/1024, and it
is the number that relation should be fed.

T1 measured how many dimensions the states OCCUPY (96 of 128 for 95% of token
variance; 1954 of 4096 for the sequence) and found them barely compressible by
that criterion. But variance is not accuracy: S2 already runs at K = 8..64, a
rounding error against a 1954-dimensional variance span, and still removes 14%
of the affine residual at K = 64. T3 measures the accuracy cost directly.

S2 is a closed-form ridge on the K(K+1)/2 quadratic monomials of a top-K PCA
projection of vec(H), on top of the affine block, with the PCA fitted on train
only. The rung and its feature construction are imported from s1lib; K is swept
past the grid L5 used, to 96 and 128.

COST. The brief notes that S2 has no iteration and that one Gram serves every
ridge value and every teacher; if the sweep exceeds 20 minutes, the Gram is
being recomputed. It is: `ridge_multioutput` rebuilds it per call, which at
K = 128 (p = 12,352) is a 1.1 TFLOP product repeated 26 times per teacher. This
module therefore amortises the Gram and the factorisation across ridge values
and across both teachers, and CHECKS the amortised path against
`ridge_multioutput` to machine precision before using it -- the standing rule
that new numerical machinery gets a known-answer test first.

INTERPRETATION RECORDED BEFORE RUNNING. The accuracy curve against K, paired
with the plane count implied by N_i = K, is the deliverable. If accuracy is
flat from K = 32 upward, N_i = 32 is defensible and Eq. (3) gives ~8 planes. If
accuracy is still climbing at K = 128, compression is not free and the plane
count cannot be reduced on this evidence.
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

from s1lib import config as cfg                    # noqa: E402
from s1lib import contract                         # noqa: E402
from s1lib import students as st                   # noqa: E402
from s1lib.linalg import _relative_ridge, _solve_spd, ridge_multioutput  # noqa: E402
from s1lib.metrics import evaluate                 # noqa: E402

BUDGET_S = 20 * 60
K_GRID = (8, 16, 32, 64, 96, 128)
CACHE = "bert-tiny_L1_H0_ef6fac6499d100dc.npz"
N_O = 128                                          # output pixels, Eq. (3)

# What L5 measured for S2 at K = 64, layer 1, T1. The known-answer anchor.
L5_S2_K64_T1_VNME = 0.057797

PREREGISTERED = {
    "recorded": "before any K was fitted",
    "deliverable": "accuracy vs K, paired with the plane count implied by N_i = K",
    "if_flat_from_K32": (
        "N_i = 32 is defensible and Eq. (3) gives ~8 planes instead of ~32"),
    "if_still_climbing_at_K128": (
        "compression is not free; the plane count cannot be reduced on this "
        "evidence, and the aperture-sizing argument of section 2.4 loses its "
        "cheapest route"),
    "relationship_to_T1": (
        "T1 measured occupancy and found the states barely compressible by "
        "variance. T3 measures the accuracy cost. They can disagree, and if "
        "they do it is T3 that prices the hardware."),
}


def _fit_path(F, Ys, blocks, lam_pairs, splits):
    """Ridge over many (per-block lambda) pairs, Gram and factorisation shared.

    Mathematically identical to `ridge_multioutput` -- same centring, same
    per-block relative-ridge scaling, same SPD solve -- but the Gram is formed
    once and each lambda pair costs one factorisation, reused across teachers.
    `_check_against_reference` verifies the identity before this is trusted.
    """
    tr = splits["train"]
    p = F.shape[1]
    names = list(Ys)

    Fc = F[tr] - F[tr].mean(axis=0)
    fm = F[tr].mean(axis=0)
    G = Fc.T @ Fc
    diag = np.diag(G).copy()
    # Stack the teachers' right-hand sides so ONE factorisation serves both.
    ymeans = {t: Ys[t][tr].mean(axis=0) for t in names}
    rhs = np.concatenate([Fc.T @ (Ys[t][tr] - ymeans[t]) for t in names], axis=1)
    widths = [Ys[t].shape[1] for t in names]
    del Fc                                  # ~700 MB at K=128, not needed again

    out = {}
    for lam in lam_pairs:
        pen = np.empty(p)
        for name, sl in blocks.items():
            w = diag[sl]
            pen[sl] = _relative_ridge(float(lam[name]), float(w.sum()),
                                      max(w.size, 1))
        # Write the penalised diagonal IN PLACE. `G.copy()` here cost 1.14 GiB
        # per candidate at K=128 and ran the machine out of memory; the original
        # diagonal is kept in `diag`, so G is fully restored on the next pass.
        G.flat[:: p + 1] = diag + pen
        B = _solve_spd(G, rhs)
        off = 0
        for t, w in zip(names, widths):
            Wt = B[:, off:off + w].T
            out[(tuple(sorted(lam.items())), t)] = (Wt, ymeans[t] - Wt @ fm)
            off += w
    G.flat[:: p + 1] = diag           # leave G as the caller built it
    return out


def _check_against_reference(F, Y, blocks, lam, splits, tol=1e-8):
    """Known-answer test: the amortised path must equal `ridge_multioutput`."""
    tr = splits["train"]
    W_ref, c_ref = ridge_multioutput(F[tr], Y[tr], lam, block_slices=blocks)
    got = _fit_path(F, {"x": Y}, blocks, [lam], splits)
    W, c = got[(tuple(sorted(lam.items())), "x")]
    dW = float(np.max(np.abs(W - W_ref)) / max(np.max(np.abs(W_ref)), 1e-30))
    dc = float(np.max(np.abs(c - c_ref)) / max(np.max(np.abs(c_ref)), 1e-30))
    return {"rel_dev_W": dW, "rel_dev_c": dc,
            "verdict": "PASS" if max(dW, dc) < tol else "FAIL", "tol": tol}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", default=str(REPO / "results" / "stage_minus1" / "_cache"))
    ap.add_argument("--outdir", default=str(REPO / "results" / "codesign"))
    ap.add_argument("--K", nargs="+", type=int, default=list(K_GRID))
    ap.add_argument("--teachers", nargs="+", default=["T1", "T3"])
    args = ap.parse_args()

    outdir = pathlib.Path(args.outdir) / "T3_compression"
    grid = cfg.DEFAULT_FIT.ridge_grid

    z = np.load(pathlib.Path(args.cache_dir) / CACHE, allow_pickle=True)
    H = z["H"].astype(np.float64) * z["mask"][:, :, None]
    splits = {"train": z["idx_train"], "val": z["idx_val"], "test": z["idx_test"]}
    Ys = {t: z[f"Y_{t}"].astype(np.float64) for t in args.teachers}
    views = {k: st.make_views(H[i], z["t_idx"][i], Ys[args.teachers[0]][i],
                              z["mask"][i], row_index=i)
             for k, i in splits.items()}

    print("=" * 72)
    print("T3 -- S2 compression sweep")
    print("=" * 72)
    print(f"  K grid   {args.K}   (L5 stopped at 64)")
    print(f"  teachers {args.teachers}   layer 1")
    print(f"  ridge    {len(grid)} values per block, 1 coordinate pass")
    print(f"  budget   {BUDGET_S}s;  >2x is a stop-and-report condition")
    print()
    print("  PRE-REGISTERED: flat from K=32 -> N_i=32 defensible, ~8 planes.")
    print("  Still climbing at K=128 -> compression is not free.")
    print()

    t0, rows, ka_amort, ka_l5 = time.perf_counter(), [], None, None

    failed = {}
    for K in args.K:
      # One K failing must not discard the K values that already completed.
      # The first run of this module died on a MemoryError at K=128 and lost
      # five finished points, because everything was written at the end.
      try:
        s2 = st.REGISTRY["S2"](K)
        s2.prepare(views["train"])
        fb_tr = s2.feature_blocks(views["train"])
        n_mono = fb_tr["quad_pca"].shape[1]

        # One design matrix over ALL rows, blocks recorded as slices.
        allv = st.make_views(H, z["t_idx"], Ys[args.teachers[0]], z["mask"],
                             row_index=np.arange(len(H)))
        fb = s2.feature_blocks(allv)
        F = np.concatenate([fb["aff"], fb["quad_pca"]], axis=1)
        na = fb["aff"].shape[1]
        blocks = {"aff": slice(0, na), "quad_pca": slice(na, F.shape[1])}
        # `fb` holds a second full copy of the design matrix -- ~1 GB at
        # K=128, on top of F, G and the solver's internal copy. Freeing it is
        # the difference between K=128 fitting in memory and not.
        del fb, fb_tr, allv

        if ka_amort is None:                        # once, on the cheapest K
            ka_amort = _check_against_reference(
                F, Ys[args.teachers[0]], blocks,
                {"aff": 1.0, "quad_pca": 1.0}, splits)
            print(f"  known-answer (amortised vs ridge_multioutput): "
                  f"{ka_amort['verdict']}  relW={ka_amort['rel_dev_W']:.2e}")
            print()
            if ka_amort["verdict"] != "PASS":
                print("  ABORT: amortised solver disagrees with the reference.")
                return 1

        # Coordinate descent over per-block lambda, one pass, shared factorisation.
        lam = {"aff": 1.0, "quad_pca": 1.0}
        cands = [dict(lam, **{b: g}) for b in ("aff", "quad_pca") for g in grid]
        fits = _fit_path(F, Ys, blocks, cands, splits)

        for teacher in args.teachers:
            ymean = Ys[teacher][splits["train"]].mean(axis=0)
            best, best_v, best_key = None, np.inf, None
            for lp in cands:
                key = (tuple(sorted(lp.items())), teacher)
                W, c = fits[key]
                v = evaluate(Ys[teacher][splits["val"]],
                             F[splits["val"]] @ W.T + c, ymean)["vnme"]
                if v < best_v:
                    best_v, best, best_key = v, lp, key
            W, c = fits[best_key]
            m = evaluate(Ys[teacher][splits["test"]],
                         F[splits["test"]] @ W.T + c, ymean)
            planes = 2 * K * N_O / 1024
            r = {"student": "S2", "layer": 1, "teacher": teacher, "pca_k": K,
                 "n_monomials": int(n_mono), "n_features": int(F.shape[1]),
                 "vnme": m["vnme"], "r2": m["r2"], "cosine": m["cosine"],
                 "val_vnme": best_v,
                 "ridge_aff": best["aff"], "ridge_quad_pca": best["quad_pca"],
                 "planes_eq3_Ni_eq_K": planes}
            rows.append(r)
            print(f"    {teacher} K={K:<4d} mono={n_mono:<5d} p={F.shape[1]:<6d} "
                  f"VNME={m['vnme']:.6f}  R2={m['r2']:.6f}  "
                  f"planes(N_i=K)={planes:.1f}")
            if teacher == "T1" and K == 64:
                ka_l5 = m["vnme"]
        del F, fits
      except MemoryError as e:
        failed[K] = f"MemoryError: {e}"
        print(f"    K={K}: MEMORY EXHAUSTED -- recorded and skipped, "
              f"earlier K values retained")
      print()

    elapsed = time.perf_counter() - t0

    ka = {"amortised_solver": ka_amort}
    if ka_l5 is not None:
        dev = abs(ka_l5 - L5_S2_K64_T1_VNME) / L5_S2_K64_T1_VNME
        ka["reproduces_L5_S2_K64"] = {
            "expected": L5_S2_K64_T1_VNME, "measured": ka_l5, "rel_dev": dev,
            "verdict": "PASS" if dev < 0.02 else "FAIL"}

    # Accuracy against the affine baselines, both denominators (see note N9).
    S1_FULL, S1_POOL = 0.067193, 0.049036
    for r in rows:
        if r["teacher"] == "T1":
            r["frac_of_S1full_residual"] = 100 * (1 - r["vnme"] / S1_FULL)
            r["frac_of_S1pool_residual"] = 100 * (1 - r["vnme"] / S1_POOL)

    print("=" * 72)
    for k, v in ka.items():
        # v is None when every K failed before the check could run -- which is
        # exactly the case a crash here would obscure.
        print(f"  known-answer {k}: {v['verdict'] if v else 'NOT_RUN (no K completed)'}")
    if failed:
        print(f"  K values that failed: {sorted(failed)}")
    print(f"  done in {elapsed:.1f}s of {BUDGET_S}s budget")
    print("=" * 72)

    summary = {
        "experiment": "T3_compression",
        "status": "ran" if rows else "not_run",
        "question": "what accuracy costs as the input is compressed to K dimensions",
        "preregistration": PREREGISTERED,
        "known_answer_checks": ka,
        "K_failed": failed,
        "plane_count_relation": "K >= 2*N_i*N_o/1024 with N_o = 128, N_i = K",
        "affine_baselines_used_for_fractions": {
            "S1_full_vecH": S1_FULL, "S1_querypool": S1_POOL,
            "note": ("both denominators reported; see PROPOSAL_NOTES N9 -- the "
                     "256-feature pooled affine model beats the 4096-feature "
                     "one, so the conventional 'fraction of affine residual' "
                     "is measured against an inflated denominator"),
        },
        "budget_s": BUDGET_S, "elapsed_s": elapsed,
        "over_budget": elapsed > BUDGET_S,
        "stop_and_report": elapsed > 2 * BUDGET_S,
        "caveats": [
            "S2's PCA is unsupervised: it keeps high-variance directions, not "
            "high-predictive ones. A low-variance direction that predicts well "
            "is unreachable by this rung, so S2 is a LOWER bound on what a "
            "K-dimensional bottleneck could achieve, not an upper one.",
            "N_i = K in Eq. (3) equates the PCA dimension with the optical "
            "input width. That is the intended reading of the relation but it "
            "is an identification, not a measurement.",
            "layer 1, head 0, one seed. No confidence interval.",
        ],
        "config_fingerprint": contract.config_fingerprint(
            experiment="T3", K=list(args.K), teachers=sorted(args.teachers),
            cache=CACHE, ridge_grid=[float(g) for g in grid]),
        "provenance": contract.provenance(),
    }

    contract.write_outputs(outdir, "T3_compression", rows, summary)
    print(f"\n  wrote {outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
