"""R12 -- mask optimisation against the quantity Gate D says actually governs.

R8 (round 3) optimised ||D^+_mu||_F and lost. Round 4's brief diagnosed that as
a scale-invariance error and predicted the fix would depend on the quantiser:
kappa_F for a per-prompt gain, ||m||/||S|| for a fixed-range DAC. Gate D
measured it and the second half of that prediction does not hold.

WHAT GATE D FOUND (GateD_error_model/summary.json), and what R12 does about it:

 1. kappa_F = ||D||_F * ||D^+||_F governs under EVERY dictionary-referenced
    convention, including the fixed-range one -- log-MSE 0.004 against 0.76 for
    the scale-dependent predictor. Sizing a rail to the ensemble cancels
    dictionary gain exactly as a per-prompt gain does. So the two "different"
    quantiser models are one design problem, not two.
 2. Under an ABSOLUTE rail (specified before the dictionary existed) the
    dominant failure is CLIPPING, not coarser quantisation: up to 99.99 % of
    DAC words saturate, and error stops improving with bit depth
    (alpha_bits = 0.20 against 1.01 elsewhere). No soft predictor fits.
    So the absolute rail enters as a CONSTRAINT, max|m| <= rail -- which is
    where R8's scale-dependent quantity legitimately returns.
 3. The pre-registered Gate-D falsifier TRIGGERED, narrowly: worst held-out
    median signed error 10.85 % against a +-10 % bias limit (the accuracy limit,
    25 %, passed with 10.9 %). Its stated consequence was that R12 must not use
    the calibrated model as its objective.

    R12 honours that literally, and it costs nothing: it optimises kappa_F
    ITSELF, a measured property of the dictionary with no fitted constant. The
    calibrated c is used only to translate the result into a predicted error
    for reporting, always with the 10.9 % bias stated alongside.

So the two arms are not two quantisers. They are the two design problems Gate D
actually identified:

    R12_kappaF   minimise log kappa_F(mu)         -- soft cost, rail sized to D
    R12_rail     minimise a smooth max|m|         -- hard constraint, absolute rail

Both are run under a THROUGHPUT CONSTRAINT throughput_B >= 0.5, not a penalty
weight: round 3's R1-optimised stack sat at 0.161, throwing away 4.7x of the
optical energy to buy conditioning, and a link budget cannot spend that.
"""
from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd
import torch

import v3_py as V
import r1_dictionary as R1
import run_R8_mask_objective as R8
from quantisers import SPECS, quantise, ensemble_full_scale
from run_R7_regularised_writer import dictionary, synth_prompts
import gate_D_error_model as GD

NAME = "R12_calibrated_objective"
MU_OP = 1e-7
GRID = 128
N_SEEDS = 5
STEPS = 250
RS = [16, 32]
THR_MIN = 0.5          # throughput_B constraint, not a penalty weight
LAM_THR = 50.0         # barrier strength on the constraint
TOLS = R8.TOLS

FALSIFIER = (
    "If neither R12 arm beats the best round-one family (R1_optimised, "
    "min-over-tolerance 8-bit error 0.124 [0.111, 0.139] at r = 32) on the "
    "metric its own arm targets -- min-over-tolerance 8-bit error for "
    "R12_kappaF, clipping fraction under the absolute rail for R12_rail -- "
    "while ALSO meeting throughput_B >= 0.5, then optimising Gate D's governing "
    "quantity does not improve realisability at fixed throughput. "
    "What follows is ONLY that: this objective, at this mu, under this "
    "throughput constraint. It does NOT follow that mask design is ineffective "
    "(R1_optimised already beats trained_AoA 4.4x), nor that kappa_F is the "
    "wrong diagnostic (Gate D measured log-correlation 0.999 between kappa_F "
    "and realisation error across every family and tolerance).")


# ------------------------------------------------------------------ objectives
def kappa_F_sq(D: torch.Tensor, mu: float) -> torch.Tensor:
    """kappa_F(mu)^2 = ||D||_F^2 * ||D^+_mu||_F^2, SVD-free and differentiable.

    Gate C established that this is the SCALE-INVARIANT pairing: R8's objective
    used only the second factor, so it could -- and did -- buy amplification by
    inflating ||D||_F. Multiplying the two removes that escape route entirely.
    """
    return (D.abs() ** 2).sum() * R8.pinv_frob_sq(D, mu).clamp_min(1e-30)


def smooth_max_abs_m(D: torch.Tensor, mu: float, targets: torch.Tensor,
                     beta: float = 40.0) -> torch.Tensor:
    """Smooth max over |m| for a batch of targets, m = D^+_mu vec(S).

    This is the ABSOLUTE-RAIL objective. Gate D showed that rail's failure is
    saturation of individual DAC words, so the quantity to control is the
    largest coefficient MAGNITUDE, not the vector 2-norm that R8 minimised --
    an L2 objective is happy to trade one huge coefficient for many small ones,
    which is exactly the trade that clips.
    """
    G = D @ D.conj().T
    n = G.shape[0]
    Gm = G + mu * torch.eye(n, dtype=G.dtype, device=G.device)
    # m = D^H (D D^H + mu I)^-1 s  -- the minimum-norm Tikhonov solution.
    m = D.conj().T @ torch.linalg.solve(Gm, targets.T)          # (M_cell, n_t)
    return torch.logsumexp(beta * m.abs().reshape(-1), 0) / beta


def throughput_B(Bm: torch.Tensor, r: int) -> torch.Tensor:
    return (Bm.abs() ** 2).sum() / r


def optimise(Vm_np, r, seed, arm, device, targets=None, steps=STEPS, lr=0.05):
    """Constrained mask optimisation. The throughput constraint is a one-sided
    barrier: it is exactly zero once satisfied, so it biases nothing at the
    optimum -- unlike round 3's throughput PENALTY, which kept pulling."""
    torch.manual_seed(seed)
    asm = R1.get_asm()
    Vm = torch.tensor(Vm_np, dtype=torch.complex64, device=device)
    g = torch.Generator().manual_seed(seed)
    tb = torch.nn.Parameter(((torch.rand(3, 32, 32, generator=g) * 2 - 1) * math.pi).to(device))
    ta = torch.nn.Parameter(((torch.rand(3, 32, 32, generator=g) * 2 - 1) * math.pi).to(device))
    opt = torch.optim.Adam([tb, ta], lr=lr)
    hist = []
    for it in range(steps):
        opt.zero_grad()
        D = R8.build(tb, ta, Vm, asm)
        if arm == "kappaF":
            loss = 0.5 * torch.log(kappa_F_sq(D, MU_OP).clamp_min(1e-30))
        else:
            loss = torch.log(smooth_max_abs_m(D, MU_OP, targets).clamp_min(1e-30))
        thr = throughput_B(R8._Bof(tb, Vm, asm), r)
        barrier = LAM_THR * torch.clamp(THR_MIN - thr, min=0.0) ** 2
        (loss + barrier).backward()
        opt.step()
        if it % 50 == 0:
            hist.append(dict(step=it, loss=loss.detach().item(),
                             thr=thr.detach().item()))
    with torch.no_grad():
        D = R8.build(tb, ta, Vm, asm)
    return tb.detach(), ta.detach(), D.detach(), hist


# ------------------------------------------------------------------ evaluation
def evaluate_family(A, B, r, seed, n_prompts=30, T=64):
    """Every metric both arms are judged on, for one (A, B).

    min-over-tolerance is used because R7 established that evaluating at machine
    precision was what produced round 1's spurious r=32 verdict.
    """
    rng = np.random.default_rng(V.SEED_DEFAULT + seed)
    prompts = synth_prompts(rng, r, T, n_prompts + 10)
    cal, ev = prompts[:10], prompts[10:]
    D = dictionary(A, B)
    U, s, Vh = np.linalg.svd(D, full_matrices=False)
    D_frob = float(np.linalg.norm(D))

    best = {c: np.inf for c in GD.CONVENTIONS}
    best_tol = {c: np.nan for c in GD.CONVENTIONS}
    kap_at_best, clip_best = np.nan, np.inf
    for tol in TOLS:
        Dp, sk, _ = GD.truncated_pinv(U, s, Vh, tol)
        kap = D_frob * float(np.sqrt((1.0 / sk ** 2).sum()))
        _, _, errs, extra = GD.measure(A, B, D, Dp, ev, cal, r)
        clip_best = min(clip_best, extra["clip_frac"])
        for c in GD.CONVENTIONS:
            e = errs[(c, 8)]
            if e < best[c]:
                best[c], best_tol[c] = e, tol
                if c == "perprompt_iq":
                    kap_at_best = kap
    out = dict(kappa_F_at_best=kap_at_best,
               kappa_F_full=D_frob * float(np.sqrt((1.0 / s ** 2).sum())),
               D_frob=D_frob, pinv_frob=float(np.sqrt((1.0 / s ** 2).sum())),
               throughput_B=float((np.abs(B) ** 2).sum() / r),
               effective_rank=float(R1.metrics(torch.tensor(D))["effective_rank"]),
               min_clip_frac_abs_rail=clip_best)
    for c in GD.CONVENTIONS:
        out[f"min_q8_{c}"] = best[c]
        out[f"best_tol_{c}"] = best_tol[c]
    return out


def target_batch(r, device, n=8, T=64, seed=0):
    rng = np.random.default_rng(V.SEED_DEFAULT + seed)
    S = np.stack([s.ravel() for _, s in synth_prompts(rng, r, T, n)])
    S = S / np.linalg.norm(S, axis=1, keepdims=True)
    return torch.tensor(S, dtype=torch.complex64, device=device)


# ------------------------------------------------------------------------ main
def main(seed: int = V.SEED_DEFAULT):
    t0 = time.time()
    dev = V.DEVICE
    fal = V.Falsifier(FALSIFIER)
    mb = GD.load_AB()
    print(f"[R12] device={dev}")

    rows = []
    for r in RS:
        # Same mode basis R8 used, so the two rounds are directly comparable.
        Vm_np = np.load(V.HERE / f"mode_basis_r{r}.npy")
        tg = target_batch(r, dev, seed=r)

        # reference families, evaluated identically
        for fam, (ka, kb) in [("trained_AoA", ("A_r{r}", "B_r{r}")),
                              ("R1_optimised", ("A_r{r}_optimised",
                                                "B_r{r}_optimised"))]:
            A, B = np.asarray(mb[ka.format(r=r)]), np.asarray(mb[kb.format(r=r)])
            rows.append(dict(r=r, family=fam, seed=-1, arm="reference",
                             **evaluate_family(A, B, r, 0)))
            print(f"  r={r:2d} {fam:14s} min_q8={rows[-1]['min_q8_perprompt_iq']:.4f} "
                  f"thrB={rows[-1]['throughput_B']:.3f}", flush=True)

        rng = np.random.default_rng(V.SEED_DEFAULT + r)
        for s_i in range(N_SEEDS):
            A = (rng.normal(size=(r, R1.M_CELL)) + 1j * rng.normal(size=(r, R1.M_CELL))) / np.sqrt(2 * r)
            B = (rng.normal(size=(R1.M_CELL, r)) + 1j * rng.normal(size=(R1.M_CELL, r))) / np.sqrt(2 * r)
            rows.append(dict(r=r, family="random", seed=s_i, arm="reference",
                             **evaluate_family(A, B, r, s_i)))

        for arm in ("kappaF", "rail"):
            for s_i in range(N_SEEDS):
                tb, ta, D, hist = optimise(Vm_np, r, seed + s_i, arm, dev, targets=tg)
                A, B = R8.AB_from_theta(tb, ta, Vm_np, dev)
                m = evaluate_family(A, B, r, s_i)
                rows.append(dict(r=r, family=f"R12_{arm}", seed=s_i, arm=arm,
                                 thr_constraint_met=bool(m["throughput_B"] >= THR_MIN),
                                 **m))
                print(f"  r={r:2d} R12_{arm:7s} seed{s_i} "
                      f"min_q8={m['min_q8_perprompt_iq']:.4f} "
                      f"clip={m['min_clip_frac_abs_rail']:.3f} "
                      f"thrB={m['throughput_B']:.3f} "
                      f"[{time.time()-t0:.0f}s]", flush=True)

    df = pd.DataFrame(rows)
    agg = V.agg_seeds(df, ["r", "family"],
                      ["min_q8_perprompt_iq", "min_q8_fixedrange_abs",
                       "kappa_F_at_best", "throughput_B",
                       "min_clip_frac_abs_rail", "effective_rank"],
                      log_cols=("min_q8_perprompt_iq", "kappa_F_at_best"))
    # ------------------------------------------------------------- verdict
    def cell(r, fam, col):
        g = df[(df.r == r) & (df.family == fam)]
        return float(g[col].mean()) if len(g) else np.nan

    ref = cell(32, "R1_optimised", "min_q8_perprompt_iq")
    kap = cell(32, "R12_kappaF", "min_q8_perprompt_iq")
    kap_thr = cell(32, "R12_kappaF", "throughput_B")
    rail = cell(32, "R12_rail", "min_clip_frac_abs_rail")
    rail_ref = cell(32, "R1_optimised", "min_clip_frac_abs_rail")
    rail_thr = cell(32, "R12_rail", "throughput_B")

    # A falsifier must never fire on absent data. If the r = 32 arm did not
    # run, there is nothing to decide and the correct answer is to say so --
    # not to let nan < nan evaluate to False and report "triggered".
    have = bool(np.all(np.isfinite([ref, kap, kap_thr, rail, rail_ref, rail_thr])))

    # The barrier is quadratic and one-sided, so it settles a hair below the
    # bound rather than exactly on it; "met" allows that numerical slack.
    tol = 1e-3
    kap_wins = bool(have and kap < ref and kap_thr >= THR_MIN - tol)
    rail_wins = bool(have and rail < rail_ref and rail_thr >= THR_MIN - tol)

    if not have:
        fal.evaluate(False, "NOT EVALUATED -- the r = 32 arm is missing, so the "
                            "trigger condition has no data. This is not a pass.")
    else:
        fal.evaluate(not (kap_wins or rail_wins),
                     f"r=32: R12_kappaF min-over-tol 8-bit {kap:.4f} vs "
                     f"R1_optimised {ref:.4f} at throughput_B {kap_thr:.3f} "
                     f"(constraint {THR_MIN}); R12_rail clipping fraction "
                     f"{rail:.4f} vs {rail_ref:.4f} at throughput_B "
                     f"{rail_thr:.3f}. kappaF arm wins = {kap_wins}; "
                     f"rail arm wins = {rail_wins}.")

    summary = dict(
        experiment=NAME, status="ran",
        falsifier=fal.text, falsifier_triggered=fal.triggered,
        falsifier_evidence=fal.evidence,
        gate_D_inputs=dict(
            governing_quantity="kappa_F under every dictionary-referenced "
                               "quantiser convention",
            absolute_rail="enters as a constraint max|m| <= rail, not a cost",
            gate_D_falsifier_triggered=True,
            gate_D_bias_when_model_used_for_reporting=0.1085,
            why_not_the_calibrated_model="Gate D's falsifier forbade using the "
                                         "fitted model as an objective; kappa_F "
                                         "itself needs no fitted constant"),
        quantiser_conventions=SPECS,
        config=dict(mu_operating=MU_OP, grid=GRID, n_seeds=N_SEEDS, steps=STEPS,
                    r_list=RS, throughput_constraint=THR_MIN,
                    barrier_lambda=LAM_THR, tols=TOLS, device=dev, seed=seed,
                    arms=dict(
                        kappaF="minimise log ||D||_F ||D^+_mu||_F",
                        rail="minimise smooth max |m| over normalised targets"),
                    throughput_is_a_constraint_not_a_penalty=True),
        results=dict(
            r32_R1_optimised_min_q8=ref, r32_R12_kappaF_min_q8=kap,
            r32_R12_kappaF_throughput_B=kap_thr,
            r32_R12_rail_clip_frac=rail, r32_R1_optimised_clip_frac=rail_ref,
            r32_R12_rail_throughput_B=rail_thr,
            kappaF_arm_wins=kap_wins, rail_arm_wins=rail_wins,
            r32_arm_present=have,
            canonical_round3_reference="0.124 [0.111, 0.139] (R7, 5 seeds, "
                                       "T=64; R8's 0.1272 is one seed of that "
                                       "same distribution, not a second value)",
            per_cell=agg.to_dict("records")),
        units={"min_q8_*": "relative Frobenius", "kappa_F": "dimensionless",
               "throughput_B": "fraction", "min_clip_frac_abs_rail": "fraction"},
        runtime_s=time.time() - t0,
        notes=("The throughput constraint is a one-sided barrier, zero once "
               "satisfied, so it does not bias the optimum -- unlike round 3's "
               "throughput PENALTY, which kept pulling after the budget was "
               "met. Effective rank is recorded as a DIAGNOSTIC and never "
               "optimised, so a disagreement between it and kappa_F remains "
               "readable."))
    out = V.write_outputs(NAME, summary, df, dict(agg=agg.to_records(index=False)))
    agg.to_csv(out / "data_agg.csv", index=False)
    return df, agg


if __name__ == "__main__":
    main()
