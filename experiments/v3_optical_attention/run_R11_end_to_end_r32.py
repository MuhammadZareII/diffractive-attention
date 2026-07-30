"""R11 -- End-to-end r = 32 with quantisation in the loop.

INDEX.md already records the reconciliation the paper does not make: X3b fits an
ideal m to a fixed target and THEN quantises, so amplification hits the
quantisation noise at full force, whereas X5 trains WITH the constraint in the
loop and never selects those solutions. That is the strongest evidence in the
programme that amplification binds the COMPILATION STRATEGY rather than the
architecture -- and it had only ever been tested at r = 16, where amplification
is benign (~160). R7 now shows r = 32 amplification is 3e3-1.6e5 depending on
mask family, so this is the test that matters.

PRE-REGISTERED FALSIFIER (fixed before running, not revised afterwards):
    If physics-in-the-loop training at r = 32 with 8-bit straight-through
    quantisation fails to reach accuracy comparable to r = 16, then amplification
    binds the architecture and not merely the compilation, and R7's
    regularisation result does not generalise to the end-to-end setting.

Bit convention in the loop follows x5_assoc_recall.apply_plane_constraints
(amplitude and phase quantised separately, straight-through estimator). That is
the X3b/R1 convention; R7's headline uses the I/Q convention. Both are stated
because they are not the same and the paper calls both "n-bit".
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd
import torch
from scipy.io import loadmat

import v3_py as V

sys.path.insert(0, str(V.REPO_ROOT / "train"))
import x5_assoc_recall as X5                       # noqa: E402

FALSIFIER = ("If physics-in-the-loop training at r = 32 with 8-bit "
             "straight-through quantisation fails to reach accuracy comparable "
             "to r = 16, then amplification binds the architecture and not "
             "merely the compilation, and R7's regularisation result does not "
             "generalise to the end-to-end setting.")

N_SEEDS = 5
STEPS = 1500
GROUPING = {1024: 1, 256: 2, 64: 4, 16: 8}


def ops(r, family):
    ab = loadmat(str(V.RESULTS_ROOT / "X3_memory_block" / "AB_export.mat"))
    sfx = "" if family == "trained_AoA" else f"_{family}"
    A = torch.tensor(ab[f"A_r{r}{sfx}"], dtype=torch.complex64)
    B = torch.tensor(ab[f"B_r{r}{sfx}"], dtype=torch.complex64)
    return A, B


def main(seed: int = V.SEED_DEFAULT):
    t0 = time.time()
    fal = V.Falsifier(FALSIFIER)
    dev = V.DEVICE
    rows = []

    def add(**kw):
        rows.append(dict(experiment="R11", **kw))
        print(f"  r={kw['r']:2d} {kw['family']:12s} {kw['model']:8s} "
              f"M={kw['M']:5d} bits={str(kw['bits']):4s} seed={kw['seed']} "
              f"acc={kw['accuracy']:.4f} paired={kw['paired_joint_accuracy']:.4f} "
              f"({time.time()-t0:.0f}s)")

    for r in (32, 16):                     # r=16 re-run as the comparison axis
        for family in (["trained_AoA", "optimised"] if r == 32 else ["trained_AoA"]):
            A, B = ops(r, family)
            A, B = A.to(dev), B.to(dev)
            for M in (64, 256, 1024):
                blk = GROUPING[M]
                G = X5.grouping_matrix(blk, device=dev)
                for bits in (8, 6, None):
                    for sd in range(N_SEEDS):
                        res = X5.train_eval("optical", r, M, Am=A, Bm=B, G=G,
                                            steps=STEPS, seed=seed + sd,
                                            device=dev, bits=bits)
                        add(r=r, family=family, model="optical", M=M, bits=bits,
                            seed=sd, accuracy=res["accuracy"],
                            paired_joint_accuracy=res["paired_joint_accuracy"])
            # digital control at equal coefficient count
            for M in (64, 256, 1024):
                for sd in range(N_SEEDS):
                    res = X5.train_eval("digital", r, M, steps=STEPS,
                                        seed=seed + sd, device=dev, bits=8)
                    add(r=r, family=family, model="digital", M=M, bits=8,
                        seed=sd, accuracy=res["accuracy"],
                        paired_joint_accuracy=res["paired_joint_accuracy"])
            if r == 16:
                break

    df = pd.DataFrame(rows)
    out = V.RESULTS_ROOT / "R11_end_to_end_r32"
    out.mkdir(parents=True, exist_ok=True)

    # accuracies are bounded in (0,1): logit intervals, not t-intervals
    agg = []
    for (r_, fam, mod, M, bits), g in df.groupby(
            ["r", "family", "model", "M", "bits"], dropna=False):
        m, lo, hi = V.logit_ci(g.accuracy.values)
        pm, plo, phi = V.logit_ci(g.paired_joint_accuracy.values)
        agg.append(dict(r=r_, family=fam, model=mod, M=M, bits=bits,
                        n_seeds=g.seed.nunique(), accuracy_mean=m,
                        accuracy_ci_lo=lo, accuracy_ci_hi=hi,
                        paired_mean=pm, paired_ci_lo=plo, paired_ci_hi=phi))
    adf = pd.DataFrame(agg)
    adf.to_csv(out / "data_aggregate.csv", index=False)
    print("\n" + adf.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    def cell(r_, fam, mod, M, bits):
        s = adf[(adf.r == r_) & (adf.family == fam) & (adf.model == mod) &
                (adf.M == M) & (adf.bits.isna() if bits is None else adf.bits == bits)]
        return s.iloc[0] if len(s) else None

    a16 = cell(16, "trained_AoA", "optical", 64, 8)
    best32 = adf[(adf.r == 32) & (adf.model == "optical") & (adf.bits == 8)]
    b32 = best32.loc[best32.accuracy_mean.idxmax()] if len(best32) else None

    comparable = bool(b32 is not None and a16 is not None and
                      V.ci_overlap((b32.accuracy_ci_lo, b32.accuracy_ci_hi),
                                   (a16.accuracy_ci_lo, a16.accuracy_ci_hi)))
    fal.evaluate(
        triggered=not comparable,
        evidence=(f"best r=32 optical 8-bit = {b32.accuracy_mean:.4f} "
                  f"[{b32.accuracy_ci_lo:.4f}, {b32.accuracy_ci_hi:.4f}] "
                  f"({b32.family}, M={int(b32.M)}) vs r=16 M=64 8-bit "
                  f"{a16.accuracy_mean:.4f} [{a16.accuracy_ci_lo:.4f}, "
                  f"{a16.accuracy_ci_hi:.4f}]; CIs "
                  f"{'overlap' if comparable else 'separate'}"))

    res = {"r16_M64_8bit": float(a16.accuracy_mean),
           "r32_best_8bit": float(b32.accuracy_mean),
           "r32_best_family": str(b32.family), "r32_best_M": int(b32.M),
           "comparable_to_r16": comparable}
    for _, row in adf.iterrows():
        k = (f"acc_r{int(row.r)}_{row.family}_{row.model}_M{int(row.M)}_"
             f"{'none' if pd.isna(row.bits) else int(row.bits)}bit")
        res[k] = float(row.accuracy_mean)

    summary = dict(
        experiment="R11_end_to_end_r32", status="ran",
        falsifier=fal.text, falsifier_triggered=fal.triggered,
        falsifier_evidence=fal.evidence,
        config=dict(r_list=[16, 32], M_list=[64, 256, 1024], bits=[8, 6, None],
                    n_seeds=N_SEEDS, steps=STEPS, families=["trained_AoA", "optimised"],
                    device=dev, seed=seed,
                    bit_convention="amplitude and phase separately, STE "
                                   "(x5_assoc_recall.apply_plane_constraints); "
                                   "R7's headline uses the I/Q convention"),
        results=res,
        units={"accuracy": "fraction correct", "paired": "fraction correct on both"},
        runtime_s=time.time() - t0,
        notes=("Tests whether amplification binds the ARCHITECTURE or only the "
               "fit-then-quantise COMPILATION strategy. Accuracies are bounded in "
               "(0,1) so intervals are logit, not t -- a t-interval on round 2's "
               "near-ceiling accuracies produced an upper bound above 1.0. "
               "The digital control has the same coefficient count and no optics, "
               "so the optical-digital gap at matched M isolates what the "
               "dictionary costs end to end."),
    )
    V.write_outputs("R11_end_to_end_r32", summary, df, None)

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for (r_, fam, bits), g in df[df.model == "optical"].groupby(
            ["r", "family", "bits"], dropna=False):
        gg = g.groupby("M").accuracy.mean()
        lab = f"r={r_} {fam} {'unquant' if pd.isna(bits) else f'{int(bits)}-bit'}"
        ax.plot(gg.index, gg.values, "-o", label=lab, alpha=.85)
    ax.axhline(0.125, color="k", ls=":", label="chance")
    ax.set_xscale("log"); ax.set_xticks([64, 256, 1024])
    ax.set_xticklabels(["64", "256", "1024"])
    ax.set_xlabel("M"); ax.set_ylabel("held-out accuracy")
    ax.set_title("R11: end-to-end r = 32 with quantisation in the loop")
    ax.grid(alpha=.3); ax.legend(fontsize=7)
    V.savefig(fig, out, "r32_end_to_end")

    print(f"\n[R11] done in {time.time()-t0:.0f}s")
    return df, adf


if __name__ == "__main__":
    main()
