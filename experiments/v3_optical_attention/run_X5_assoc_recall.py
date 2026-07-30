"""X5 -- Proof-of-concept training: optical associative recall (local runner).

Same experiment as colab_X5_assoc_recall.ipynb; this is the standalone version
that runs on the workstation CPU. See x5_assoc_recall.py for the model, the
task and the physics-in-the-loop argument.

Run:  python run_X5_assoc_recall.py
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.io import loadmat

import v3_py as V

sys.path.insert(0, str(V.REPO_ROOT / "train"))     # physics.py
import x5_assoc_recall as X5                        # noqa: E402


# Addressable-cell counts REACHABLE by uniform square superpixel grouping of a
# 32x32 plane: the block size must divide 32, so M = (32/blk)^2 for
# blk in {1,2,4,8} gives M in {1024, 256, 64, 16} -- the same set X3b sweeps.
#
# The brief asks for M in {16, 32, 64, 128}. 32 and 128 are NOT reachable this
# way: they would need blk = 32/sqrt(M), i.e. 5.66 and 2.83, which do not tile a
# 32-cell axis. Forcing them (blk = 5 or 3) leaves 2 rows and 2 columns of the
# plane permanently undriven, which is a different device, not a coarser one.
# We therefore sweep the reachable set and say so, rather than silently
# reporting a grouping that does not exist.
_GROUPING = {1024: 1, 256: 2, 64: 4, 16: 8}


def blk_for(M: int):
    """(block size, addressable cells) for a reachable M."""
    if M not in _GROUPING:
        raise ValueError(
            f"M={M} is not reachable by uniform square superpixel grouping of a "
            f"32x32 plane; reachable values are {sorted(_GROUPING)}")
    return _GROUPING[M], M


def main(seed: int = V.SEED_DEFAULT, steps: int = 1500):
    t0 = time.time()
    R = 16
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ── fixed stacks + MATLAB parity gate ───────────────────────────────
    d = loadmat(str(V.REPO_ROOT / "room_editor" / "exports" /
                    "FullD2NN-K3L40-AoA-chamber_fixed-Ap32.mat"))
    K_side = int(d["K"][0, 0])
    th = np.stack([d[f"theta_{k+1}"].astype(np.float64) for k in range(K_side)], axis=2)
    Vm = np.load(Path(__file__).parent / f"mode_basis_r{R}.npy")
    Am, Bm = X5.build_AB(R, Vm, th, th[:, :, ::-1].copy(), device="cpu")
    parity = X5.verify_against_matlab(
        Am, Bm, R, V.RESULTS_ROOT / "X3_memory_block" / "AB_export.mat")
    print("[X5] MATLAB<->PyTorch operator parity:", parity)
    if parity["A_rel_err"] > 1e-3 or parity["B_rel_err"] > 1e-3:
        raise SystemExit("PARITY FAILED -- MATLAB and PyTorch disagree; result void")
    Am, Bm = Am.to(device), Bm.to(device)

    rows = []

    def add(model, M, res, bits=None, we=0.0, grouping="n/a"):
        rows.append(dict(experiment="X5", model=model, r=R, M=M, bits=bits,
                         write_err=we, grouping=grouping,
                         accuracy=res["accuracy"],
                         paired_joint_accuracy=res["paired_joint_accuracy"],
                         n_paired=res["n_paired"], steps=steps))
        print(f"  {model:20s} M={M:5} bits={bits} we={we}  "
              f"acc={res['accuracy']:.4f}  paired={res['paired_joint_accuracy']:.4f}")

    # ── baselines 1 and 2 ───────────────────────────────────────────────
    for mode in ("none", "full"):
        add(mode, 0, X5.train_eval(mode, R, 1, steps=steps, seed=seed, device=device))

    # ── baselines 3 and 4, swept over M ─────────────────────────────────
    for M in (16, 64, 256, 1024):
        blk, M_eff = blk_for(M)
        G = X5.grouping_matrix(blk, device=device)
        for mode in ("optical", "digital"):
            kw = dict(Am=Am, Bm=Bm, G=G) if mode == "optical" else {}
            add(mode, M_eff, X5.train_eval(mode, R, M_eff, steps=steps, seed=seed,
                                           device=device, **kw),
                grouping=f"{blk}x{blk} blocks driven in common")

    # ── hardware constraints from X3b ───────────────────────────────────
    blk, M_eff = blk_for(64)
    G = X5.grouping_matrix(blk, device=device)
    gs = f"{blk}x{blk} blocks driven in common"
    for bits in (4, 6, 8):
        add("optical", M_eff, X5.train_eval("optical", R, M_eff, Am=Am, Bm=Bm, G=G,
                                            steps=steps, seed=seed, device=device,
                                            bits=bits), bits=bits, grouping=gs)
    for we in (0.01, 0.05):
        add("optical", M_eff, X5.train_eval("optical", R, M_eff, Am=Am, Bm=Bm, G=G,
                                            steps=steps, seed=seed, device=device,
                                            write_err=we), we=we, grouping=gs)
    best = X5.train_eval("optical", R, M_eff, Am=Am, Bm=Bm, G=G, steps=steps,
                         seed=seed, device=device, phase_only=True)
    add("optical_phase_only", M_eff, best, grouping=gs)

    ref = X5.train_eval("optical", R, M_eff, Am=Am, Bm=Bm, G=G, steps=steps,
                        seed=seed, device=device)

    df = pd.DataFrame(rows)
    out_dir = V.RESULTS_ROOT / "X5_assoc_recall"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savetxt(out_dir / "confusion_value_classes.csv", ref["confusion"],
               fmt="%d", delimiter=",")

    # ── figures ─────────────────────────────────────────────────────────
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    for mode in ("optical", "digital"):
        s = df[(df.model == mode) & (df.bits.isna()) & (df.write_err == 0)].sort_values("M")
        ax.plot(s.M, s.accuracy, "-o", label=f"{mode} (factored)")
    for mode, st in (("full", "--"), ("none", ":")):
        v = df[df.model == mode].accuracy.iloc[0]
        ax.axhline(v, ls=st, color="k", label=f"{mode} baseline = {v:.3f}")
    ax.axhline(0.125, color="r", ls="-.", label="chance = 0.125")
    ax.set_xscale("log"); ax.set_xlabel("M (addressable plane coefficients)")
    ax.set_ylabel("held-out accuracy"); ax.grid(alpha=.3); ax.legend(fontsize=8)
    ax.set_title("X5: accuracy vs M, all four baselines")
    V.savefig(fig, out_dir, "accuracy_vs_M")

    fig, ax = plt.subplots(figsize=(5.4, 4.7))
    im = ax.imshow(ref["confusion"], cmap="viridis")
    ax.set_xlabel("predicted value class"); ax.set_ylabel("true value class")
    ax.set_title(f"X5 confusion, optical M={M_eff} (acc={ref['accuracy']:.3f})")
    plt.colorbar(im, ax=ax)
    V.savefig(fig, out_dir, "confusion_value_classes")

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    b = df[(df.model == "optical") & df.bits.notna()].sort_values("bits")
    ax.plot(b.bits, b.accuracy, "-o", label="bit depth")
    ax.axhline(ref["accuracy"], ls="--", color="k", label="unquantised")
    ax.axhline(0.125, ls="-.", color="r", label="chance")
    ax.set_xlabel("plane bit depth"); ax.set_ylabel("held-out accuracy")
    ax.grid(alpha=.3); ax.legend(); ax.set_title("X5: accuracy vs plane bit depth")
    V.savefig(fig, out_dir, "accuracy_vs_bits")

    res = dict(
        matlab_python_operator_parity_A=parity["A_rel_err"],
        matlab_python_operator_parity_B=parity["B_rel_err"],
        acc_none=float(df[df.model == "none"].accuracy.iloc[0]),
        acc_full=float(df[df.model == "full"].accuracy.iloc[0]),
        acc_optical_best=float(df[df.model == "optical"].accuracy.max()),
        acc_digital_best=float(df[df.model == "digital"].accuracy.max()),
        paired_joint_optical_best=float(df[df.model == "optical"].paired_joint_accuracy.max()),
        paired_joint_digital_best=float(df[df.model == "digital"].paired_joint_accuracy.max()),
        chance=0.125)

    summary = dict(
        experiment="X5_assoc_recall", status="ran",
        config=dict(r=R, M_list=[16, 64, 256, 1024], K_side=K_side, L_mm=X5.L_MM,
                    n_keys=8, n_vals=8, steps=steps, seed=seed, device=device,
                    distinct_prompt_assignments=8 ** 8),
        results=res,
        units={"accuracy": "fraction correct",
               "paired_joint_accuracy": "fraction correct on BOTH",
               "matlab_python_operator_parity_A": "relative Frobenius"},
        runtime_s=time.time() - t0,
        notes=(
            "Held-out evaluation uses prompt assignments never seen in training "
            "(fresh random assignment every episode, 8^8 = 16.8M possible). "
            "The paired test uses the SAME query with two different prompts whose "
            "correct answers differ, and reports the joint success rate -- that is "
            "the headline claim. Confusion is over the 8 value classes, not over "
            "prompt assignments. "
            "A and B are FIXED stacks, so their operators are evaluated once with "
            "physics.py's ASM and applied as constant matrices; this is exact, not a "
            "surrogate, and parity against MATLAB's AB_export.mat is gated at 1e-3 "
            "and recorded above (achieved ~3e-6, i.e. complex64 precision). "
            "ON BASELINE 2: `full` uses the canonical linear-attention update with a "
            "fixed elu+1 feature map and no learned writer, whereas `optical` and "
            "`digital` have a learned MLP writer. At 400 training steps this made "
            "`full` look weak (0.65) and the comparison unfair; at the 1500 steps "
            "used here it converges to ~0.93 and is a legitimate reference. The "
            "sharpest comparison is still optical vs digital at EQUAL coefficient "
            "count, which isolates what the optics costs from what the "
            "factorisation costs. "
            "DEVIATION: the class readout is a learnable digital linear map on mode "
            "intensities, not a further optical MLP."),
    )
    V.write_outputs("X5_assoc_recall", summary, df, {"confusion": ref["confusion"]})
    print(f"[X5] done in {time.time()-t0:.1f} s")
    return df


if __name__ == "__main__":
    main()
