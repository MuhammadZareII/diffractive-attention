"""R13 -- end-to-end r = 32, rerun with a task that can actually discriminate.

R11 (round 3) returned "falsifier not triggered" and that verdict was close to
worthless: 163 of 180 runs landed at exactly 1.0000 accuracy, 118 of 120 at
r = 32, minimum 0.991 anywhere. An 8-key/8-value recall task is far inside
capacity at r = 32, so the experiment never entered the regime where
amplification could bind. A test that cannot fail is not evidence.

R13 fixes the two specification errors:

 1. SWEEP THE BINDING COUNT, NOT JUST THE APERTURE. K in {8, 16, 32, 64, 128}
    with V = K, so chance is 1/K and stated per configuration. r = 32 caps the
    state at rank 32, so K = 64 and K = 128 are over-capacity BY CONSTRUCTION
    and must degrade -- which is what gives the sweep its power. R11 held K = 8
    fixed and only varied M, which is why every cell saturated.
 2. LABEL SATURATED CELLS IN THE DATA, NOT IN THE PROSE. Any cell where more
    than half the runs sit at the ceiling is marked uninformative=True in
    data.csv, so no later reader can mistake a saturated 1.0000 for evidence.

M in {16, 64, 256, 1024}. M = 32 is NOT swept and this is not an oversight:
uniform square superpixel grouping on a 32x32 aperture gives M = (32/blk)^2 for
integer blk, i.e. {1024, 256, 64, 16, 4, 1}, and 32 is not of that form. Round 1
established this. A non-square grouping would change the aperture geometry and
would not be comparable to any earlier run.

The ceiling itself is reported explicitly: `frac_at_ceiling` and `min_accuracy`
per cell, plus the chance level, so the informative range is readable directly
from data.csv without re-deriving it.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import v3_py as V
import x5_assoc_recall as X5

NAME = "R13_end_to_end_K_sweep"
R = 32
KS = [8, 16, 32, 64, 128]
MS = [16, 64, 256, 1024]
BITS = [8, 6, None]
N_SEEDS = 5
STEPS = 1500
BS = 256
N_EVAL = 4096
CEILING = 0.999          # a run at or above this is at the ceiling
FLOOR_FACTOR = 1.5       # a cell below this multiple of chance is at the floor

FALSIFIER = (
    "If, in the cells that are NOT saturated (frac_at_ceiling <= 0.5), the "
    "optical r = 32 pathway at 8 bits fails to track the digital pathway of "
    "equal coefficient count -- accuracy CIs separated, optical worse, at two "
    "or more (K, M) cells -- then the optical realisation, not the "
    "architecture, is what limits end-to-end recall at r = 32. "
    "What follows is only that the LOSS IS IN THE REALISATION at these "
    "operating points. It does NOT follow that r = 32 is unusable (R7 showed a "
    "regularised writer reaches 0.124 relative error there), and it does NOT "
    "follow that the architecture is at fault -- 'digital' here has a learnable "
    "dictionary of the same size, so a gap between them is a statement about "
    "the fixed optical dictionary alone. "
    "If instead every cell saturates again, the falsifier is NOT evaluated and "
    "the experiment is reported as having no power, exactly as R11 was.")


def train_eval_K(mode, r, M, K, Vv, Am=None, Bm=None, G=None, seed=0,
                 device="cpu", steps=STEPS, bs=BS, lr=3e-3, **kw):
    """X5's training loop generalised to K keys and V values.

    x5_assoc_recall.train_eval hardcodes AssocRecall() at its 8/8 default and a
    fixed 8x8 confusion matrix, which is precisely why R11 could not vary the
    binding count. It is left untouched -- X5 is a validated experiment -- and
    the loop is reproduced here with K and V threaded through both the task and
    the model, which is the only change.
    """
    torch.manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    task = X5.AssocRecall(n_keys=K, n_vals=Vv, device=device)
    model = X5.Recaller(mode, r, M, n_keys=K, n_vals=Vv,
                        Am=Am, Bm=Bm, G=G, **kw).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    model.train()
    for _ in range(steps):
        a, q, y = task.batch(bs, gen)
        opt.zero_grad()
        F.cross_entropy(model(a, q), y).backward()
        opt.step()

    model.eval()
    gen_te = torch.Generator(device=device).manual_seed(seed + 10_000)
    with torch.no_grad():
        a, q, y = task.batch(N_EVAL, gen_te)
        pred = model(a, q).argmax(1)
        acc = (pred == y).float().mean().item()

        a1, qq, _ = task.batch(N_EVAL, gen_te)
        a2, _, _ = task.batch(N_EVAL, gen_te)
        y1 = a1.gather(1, qq.unsqueeze(1)).squeeze(1)
        y2 = a2.gather(1, qq.unsqueeze(1)).squeeze(1)
        diff = y1 != y2
        p1, p2 = model(a1, qq).argmax(1), model(a2, qq).argmax(1)
        joint = ((p1 == y1) & (p2 == y2))[diff].float().mean().item()

    return dict(accuracy=acc, paired_joint_accuracy=joint,
                n_paired=int(diff.sum().item()), chance=1.0 / Vv)


def main(seed: int = V.SEED_DEFAULT):
    t0 = time.time()
    dev = V.DEVICE
    fal = V.Falsifier(FALSIFIER)
    from scipy.io import loadmat
    mb = loadmat(str(V.RESULTS_ROOT / "X3_memory_block" / "AB_export.mat"))
    Am = torch.tensor(mb[f"A_r{R}_optimised"], dtype=torch.complex64, device=dev)
    Bm = torch.tensor(mb[f"B_r{R}_optimised"], dtype=torch.complex64, device=dev)
    print(f"[R13] device={dev}  r={R}  K={KS}  M={MS}  bits={BITS}")

    rows = []
    for K in KS:
        for M in MS:
            blk = int(round((X5.N_AP ** 2 / M) ** 0.5))
            G = X5.grouping_matrix(blk, device=dev)
            for bits in BITS:
                for s_i in range(N_SEEDS):
                    for mode in ("optical", "digital"):
                        kw = dict(bits=bits) if mode in ("optical", "digital") else {}
                        res = train_eval_K(
                            mode, R, M, K, K,
                            Am=Am if mode == "optical" else None,
                            Bm=Bm if mode == "optical" else None,
                            G=G if mode == "optical" else None,
                            seed=seed + 97 * s_i, device=dev, **kw)
                        rows.append(dict(r=R, K=K, n_vals=K, M=M, blk=blk,
                                         bits=-1 if bits is None else bits,
                                         bits_label="none" if bits is None else str(bits),
                                         mode=mode, seed=s_i, **res))
                print(f"  K={K:3d} M={M:4d} bits={str(bits):4s} "
                      f"opt={np.mean([r['accuracy'] for r in rows[-2*N_SEEDS::2]]):.4f} "
                      f"dig={np.mean([r['accuracy'] for r in rows[-2*N_SEEDS+1::2]]):.4f} "
                      f"[{time.time()-t0:.0f}s]", flush=True)

    df = pd.DataFrame(rows)

    # ---- saturation labelling, IN the data ------------------------------
    # A cell is uninformative if it is pinned at EITHER end. Round 3 only ever
    # saw the ceiling, so the first version of this label only caught that --
    # but K = 64 and K = 128 land at chance, where an optical-vs-digital
    # comparison is equally meaningless. At K = 64 the optical mean reads
    # "better" than digital (0.0410 vs 0.0184) purely as noise at 1-3x chance,
    # which is exactly the number a floor label exists to stop anyone quoting.
    lab = (df.groupby(["K", "M", "bits_label", "mode"])
             .accuracy.agg(frac_at_ceiling=lambda a: float((a >= CEILING).mean()),
                           min_accuracy="min", mean_accuracy="mean")
             .reset_index())
    lab["chance"] = 1.0 / lab.K
    lab["acc_over_chance"] = lab.mean_accuracy / lab.chance
    lab["at_ceiling"] = lab.frac_at_ceiling > 0.5
    lab["at_floor"] = lab.acc_over_chance < FLOOR_FACTOR
    lab["uninformative"] = lab.at_ceiling | lab.at_floor
    df = df.merge(lab, on=["K", "M", "bits_label", "mode"], how="left")

    agg = V.agg_seeds(df, ["K", "M", "bits_label", "mode"], ["accuracy",
                      "paired_joint_accuracy"])
    # logit CIs at the real evaluation resolution, not 1/(2n*100) -- the fix
    # that made R11's zero-width 0.9990 intervals impossible to misread.
    ci = []
    for keys, g in df.groupby(["K", "M", "bits_label", "mode"]):
        m, lo, hi = V.logit_ci(g.accuracy.to_numpy(), n_trials=N_EVAL)
        ci.append(dict(zip(["K", "M", "bits_label", "mode"], keys))
                  | dict(acc_logit=m, acc_logit_lo=lo, acc_logit_hi=hi))
    ci = pd.DataFrame(ci)
    agg = agg.merge(ci, on=["K", "M", "bits_label", "mode"], how="left")
    agg = agg.merge(lab, on=["K", "M", "bits_label", "mode"], how="left")

    # ---- verdict, evaluated ONLY where the test has power ---------------
    o = agg[(agg["mode"] == "optical") & (agg.bits_label == "8")]
    d = agg[(agg["mode"] == "digital") & (agg.bits_label == "8")]
    j = o.merge(d, on=["K", "M"], suffixes=("_o", "_d"))
    informative = j[~(j.uninformative_o & j.uninformative_d)]
    losses = [(int(x.K), int(x.M)) for x in informative.itertuples()
              if (not V.ci_overlap((x.acc_logit_lo_o, x.acc_logit_hi_o),
                                   (x.acc_logit_lo_d, x.acc_logit_hi_d)))
              and x.acc_logit_o < x.acc_logit_d]
    has_power = len(informative) > 0

    if not has_power:
        fal.evaluate(False, "NOT EVALUATED -- every cell saturated, so the "
                            "experiment has no discriminating power. Reported "
                            "as such, exactly as R11 was.")
    else:
        fal.evaluate(len(losses) >= 2,
                     f"{len(informative)} of {len(j)} (K, M) cells at 8 bits are "
                     f"informative (not saturated); the optical pathway is "
                     f"separated-and-worse than the equal-size digital pathway "
                     f"in {len(losses)}: {losses}. Trigger needs >= 2.")

    summary = dict(
        experiment=NAME, status="ran",
        falsifier=fal.text, falsifier_triggered=fal.triggered,
        falsifier_evidence=fal.evidence,
        config=dict(r=R, K_list=KS, n_vals="V = K, chance = 1/K", M_list=MS,
                    bits=["8", "6", "none"], n_seeds=N_SEEDS, steps=STEPS,
                    batch=BS, n_eval=N_EVAL, ceiling=CEILING, device=dev,
                    seed=seed, stack="A/B_r32_optimised (R1-optimised, grid 128)",
                    M_32_excluded_because=("uniform square superpixel grouping "
                                           "on a 32x32 aperture yields only "
                                           "M = (32/blk)^2 = {1024,256,64,16,4,1}; "
                                           "32 is not of that form and a "
                                           "non-square grouping would not be "
                                           "comparable to earlier runs")),
        results=dict(
            has_discriminating_power=has_power,
            n_informative_cells=int(len(informative)),
            n_cells_total=int(len(j)),
            optical_loses_at=losses,
            frac_cells_saturated=float(agg.at_ceiling.mean()),
            frac_cells_at_floor=float(agg.at_floor.mean()),
            frac_cells_uninformative=float(agg.uninformative.mean()),
            worst_optical_accuracy=float(df[df["mode"] == "optical"].accuracy.min()),
            per_cell=agg.to_dict("records"),
            r11_comparison=("R11 had 163/180 runs at exactly 1.0000 and 118/120 "
                            "at r=32; its 'not triggered' verdict carried no "
                            "information. Compare frac_cells_saturated here.")),
        units={"accuracy": "fraction correct over 4096 held-out episodes",
               "chance": "1/V"},
        runtime_s=time.time() - t0,
        notes=("r = 32 caps the associative state at rank 32, so K = 64 and "
               "K = 128 are over-capacity by construction. That is deliberate: "
               "cells that must degrade are what give the sweep power, and R11 "
               "had none. Saturated cells are labelled uninformative in "
               "data.csv rather than only discussed in prose."))
    out = V.write_outputs(NAME, summary, df, dict(agg=agg.to_records(index=False)))
    agg.to_csv(out / "data_agg.csv", index=False)
    make_figures(agg, out)
    return df, agg


def make_figures(agg, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(MS), figsize=(3.0 * len(MS), 3.4),
                             sharey=True)
    for ax, M in zip(np.atleast_1d(axes), MS):
        for mode, ls in (("optical", "-"), ("digital", "--")):
            g = agg[(agg["mode"] == mode) & (agg.M == M)
                    & (agg.bits_label == "8")].sort_values("K")
            ax.errorbar(g.K, g.acc_logit,
                        yerr=[g.acc_logit - g.acc_logit_lo,
                              g.acc_logit_hi - g.acc_logit],
                        ls=ls, marker="o", ms=3, capsize=2, label=mode)
            sat = g[g.uninformative]
            ax.plot(sat.K, sat.acc_logit, "x", color="0.4", ms=7,
                    label="saturated" if mode == "optical" else None)
        ax.plot(KS, [1.0 / k for k in KS], ":", color="0.5", label="chance = 1/K")
        ax.set(xscale="log", xticks=KS, xlabel="key/value count K",
               title=f"M = {M}")
        ax.set_xticklabels(KS)
    np.atleast_1d(axes)[0].set_ylabel("held-out accuracy")
    np.atleast_1d(axes)[0].legend(fontsize=6)
    fig.suptitle("R13: r = 32, 8-bit plane -- crosses mark cells with no power",
                 fontsize=9)
    fig.tight_layout()
    V.savefig(fig, out, "R13_K_sweep")


if __name__ == "__main__":
    main()
