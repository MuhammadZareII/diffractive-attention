"""Round-3 gate: reproduce Findings 1-3 before building anything on them.

Pure linear algebra on operators already in the repo -- no propagation, no
engine, no simulation. Everything here must reproduce before R7-R11 are trusted.

Finding 1  the 6e3 amplification figure is a pseudo-inverse tolerance artefact
Finding 2  rms amplification has the closed form ||D^+||_F / r
Finding 3  R1's objective (effective rank, coherence) is bulk + scale-invariant
           and therefore cannot control amplification, which is tail + scaled

Run:  python verify_round3_findings.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.io import loadmat

import v3_py as V

RES = V.RESULTS_ROOT


def build_D(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """D = [vec(S_1) ... vec(S_M)] with S_p = A e_p e_p^T B, column-major vec.
    Matches run_X3_memory_block.m and run_R6.py."""
    r, M = A.shape
    D = np.empty((r * r, M), dtype=np.complex128)
    for p in range(M):
        D[:, p] = np.outer(A[:, p], B[p, :]).T.reshape(-1)
    return D


def pinv_tol(D, rel_tol):
    """Rank-truncated pseudo-inverse at a RELATIVE singular-value tolerance."""
    U, s, Vh = np.linalg.svd(D, full_matrices=False)
    k = int((s > rel_tol * s[0]).sum())
    return (Vh[:k].conj().T * (1.0 / s[:k])) @ U[:, :k].conj().T, k, s


def main():
    ab = loadmat(str(RES / "X3_memory_block" / "AB_export.mat"))
    R6 = pd.read_csv(RES / "R6_closed_form_writer" / "data.csv")
    R1 = pd.read_csv(RES / "R1_dictionary_design" / "data.csv")

    fams = [(16, "trained_AoA", ""), (16, "random", "_random"),
            (32, "trained_AoA", ""), (32, "random", "_random")]

    print("=" * 78)
    print("FINDING 2 -- rms amplification == ||D^+||_F / r")
    print("=" * 78)
    print(f"{'r':>3} {'family':12} {'||D+||_F/r':>13} {'R6 measured':>13} {'ratio':>8}")
    rows = []
    store = {}
    for r, fam, sfx in fams:
        A = ab[f"A_r{r}{sfx}"]; B = ab[f"B_r{r}{sfx}"]
        D = build_D(A, B)
        Dp, k, s = pinv_tol(D, max(D.shape) * np.finfo(float).eps)   # R6's tol
        pred = np.linalg.norm(Dp, "fro") / r
        meas = float(R6[(R6.r == r) & (R6.family == fam)].coef_amplification.mean())
        rows.append(dict(r=r, family=fam, pinv_frob_over_r=pred, R6_measured=meas,
                         ratio=pred / meas))
        store[(r, fam)] = (D, s)
        print(f"{r:>3} {fam:12} {pred:13.4g} {meas:13.4g} {pred/meas:8.3f}")
    f2 = pd.DataFrame(rows)
    ok2 = np.allclose(f2.ratio.values, [0.988, 1.005, 1.008, 1.123], atol=0.02)
    print(f"\n  claimed ratios 0.988 / 1.005 / 1.008 / 1.123  -> reproduced: {ok2}")

    print()
    print("=" * 78)
    print("FINDING 1 -- the 6e3 figure is a tolerance artefact")
    print("=" * 78)
    R1_RCOND = max(1024, 1024) * np.finfo(np.float32).eps      # ~1.22e-4
    print(f"  R1 complex64 lstsq rcond ~= {R1_RCOND:.3e}   (ceiling 1/rcond = {1/R1_RCOND:.0f})")
    print(f"  R6 float64 rank-trunc tol ~= {max(1024,1024)*np.finfo(float).eps:.2e}\n")
    print(f"{'r':>3} {'family':12} {'true cond':>12} {'amp @R6 tol':>13} "
          f"{'amp @R1 tol':>13} {'R1 reported':>12} {'R1 cond':>10}")
    rows = []
    for r, fam, sfx in fams:
        D, s = store[(r, fam)]
        cond = s[0] / s[-1]
        amp_hi = np.linalg.norm(pinv_tol(D, max(D.shape)*np.finfo(float).eps)[0], "fro") / r
        amp_r1 = np.linalg.norm(pinv_tol(D, R1_RCOND)[0], "fro") / r
        sub = R1[(R1.r == r) & (R1.family == fam)]
        r1_amp = float(sub.coef_amplification.mean())
        r1_cond = float(sub['cond'].mean())
        rows.append(dict(r=r, family=fam, true_cond=cond, amp_at_R6_tol=amp_hi,
                         amp_at_R1_tol=amp_r1, R1_reported_amp=r1_amp,
                         R1_reported_cond=r1_cond))
        print(f"{r:>3} {fam:12} {cond:12.4g} {amp_hi:13.4g} {amp_r1:13.4g} "
              f"{r1_amp:12.4g} {r1_cond:10.4g}")
    f1 = pd.DataFrame(rows)

    t32 = f1[(f1.r == 32) & (f1.family == 'trained_AoA')].iloc[0]
    print(f"\n  r=32 trained: at R1's tolerance -> {t32.amp_at_R1_tol:.0f}, "
          f"R1 reported {t32.R1_reported_amp:.0f}  "
          f"(claim: 6391 vs 6023)")
    print(f"  R1's reported cond {t32.R1_reported_cond:.0f} vs its own ceiling "
          f"{1/R1_RCOND:.0f}  -> saturated: {t32.R1_reported_cond > 0.9/R1_RCOND}")
    t16 = f1[(f1.r == 16) & (f1.family == 'trained_AoA')].iloc[0]
    print(f"  r=16 trained: true cond {t16.true_cond:.1f} < both tolerances, "
          f"so R1 {t16.R1_reported_amp:.1f} and R6 {t16.amp_at_R6_tol:.1f} agree")

    print()
    print("=" * 78)
    print("FINDING 3 -- R1's metrics are bulk + scale-invariant")
    print("=" * 78)
    agg = R1.groupby(["r", "family"]).agg(
        eff_rank=("effective_rank", "mean"), coherence=("coherence", "mean"),
        cond=("cond", "mean"), sv_max=("sv_max", "mean"),
        amp=("coef_amplification", "mean"), n=("seed", "count")).reset_index()
    print(agg.to_string(index=False, float_format=lambda x: f"{x:.4g}"))

    o16 = agg[(agg.r == 16) & (agg.family == "optimised")].iloc[0]
    t16r = agg[(agg.r == 16) & (agg.family == "trained_AoA")].iloc[0]
    v = R1[(R1.r == 16) & (R1.family == "optimised")].coef_amplification.values
    m, lo, hi = V.mean_ci(v)
    print(f"\n  r=16 optimised vs trained-AoA:")
    print(f"    cond      {t16r['cond']:.1f}  -> {o16['cond']:.2f}   "
          f"({t16r['cond']/o16['cond']:.0f}x better)")
    print(f"    sv_max    {t16r.sv_max:.4f} -> {o16.sv_max:.4f}  "
          f"({t16r.sv_max/o16.sv_max:.0f}x weaker atoms)")
    print(f"    amp       {t16r.amp:.1f}  -> {m:.1f} [{lo:.1f}, {hi:.1f}]")
    worse = lo > t16r.amp
    print(f"    optimisation made amplification WORSE, CI excludes "
          f"{t16r.amp:.1f}: {worse}")

    out = V.RESULTS_ROOT / "round3_verification"
    out.mkdir(parents=True, exist_ok=True)
    f1.to_csv(out / "finding1_tolerance.csv", index=False)
    f2.to_csv(out / "finding2_closed_form.csv", index=False)
    agg.to_csv(out / "finding3_r1_metrics.csv", index=False)
    print(f"\nwrote {out}")
    return f1, f2, agg


if __name__ == "__main__":
    main()
