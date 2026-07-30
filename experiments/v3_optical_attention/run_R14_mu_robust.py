"""R14 -- R12 rerun with the two defects that invalidated its r = 32 arm fixed.

R12 triggered its falsifier at r = 32. Both causes are now identified, and
NEITHER is the design premise the falsifier was written to test.

DEFECT 1 -- the throughput constraint was never satisfied at r = 32.
    R12 scored kappaF at throughput_B 0.4888 and rail at 0.4846, against a
    required 0.5. So neither arm was evaluated at a feasible point, and the
    rail arm's "loss" is entirely an artefact of that: it beat R1-optimised on
    its own target 5.4x (clipping 0.1599 vs 0.8664).

    The cause was mine. R12 used lam * relu(THR_MIN - thr)^2 and I described it
    as "a one-sided barrier, exactly zero once satisfied, so it biases nothing".
    The penalty VALUE is zero once satisfied, but that is not the same as the
    optimum being feasible: an exterior quadratic penalty settles where
    |grad loss| = 2 * lam * violation, i.e. strictly inside the infeasible
    region, and only reaches feasibility as lam -> infinity. The r = 16 / r = 32
    contrast is the fingerprint -- violation 3e-4 at r = 16 against 1.1e-2 at
    r = 32, 37x larger, because the objective gradient is far larger there.
    FIX: augmented Lagrangian. The multiplier is updated on an outer loop,
    which reaches feasibility with a FINITE penalty weight. Feasibility is then
    asserted, not hoped for.

DEFECT 2 -- the objective was blind to the part of the spectrum that decides
the score. MEASURED, not conjectured:

      r      frac(sigma < sqrt(mu))   kappa_F(mu=1e-7)   kappa_F(machine)   ratio
      16          0.000                    276.1              277.1         1.0x
      32          0.034                   2950.4            18830.0         6.4x

    At mu = 1e-7 the objective cannot see a factor of 6.4 at r = 32 and can see
    everything at r = 16 -- which is exactly where R12_kappaF tied R1-optimised
    (r = 16) and lost 2.7x (r = 32). It drove kappa_F(mu) down while the
    EVALUATED kappa_F rose 1.125e4 -> 1.562e4 and effective rank collapsed
    540 -> 146. That is R8's failure mechanism reached through a scale-INVARIANT
    objective, which settles the round-3/round-4 question: the fixed mu was the
    lever, and scale-invariance was second order.
    FIX: optimise the mean of log kappa_F(mu) over a mu GRID spanning the
    evaluation range. Every regularisation level must improve, so the tail can
    no longer be discarded for free. This needs no fitted constant, so Gate D's
    falsifier -- which forbids using the calibrated model as an objective -- is
    still honoured.

R12 stands as recorded. This is a new experiment with its own falsifier.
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
import run_R12_calibrated_objective as R12
from quantisers import SPECS
import gate_D_error_model as GD

NAME = "R14_mu_robust"
MU_GRID = [1e-9, 1e-7, 1e-5]     # spans the evaluation tolerance range
GRID = 128
N_SEEDS = 5
STEPS = 250
RS = [16, 32]
THR_MIN = 0.5
RHO = 20.0                       # augmented-Lagrangian penalty weight
OUTER = 10                       # multiplier updates
RESTORE_ROUNDS = 6               # feasibility-restoration escalations
RESTORE_STEPS = 25               # steps per escalation
TOLS = R8.TOLS

FALSIFIER = (
    "If, at a point that is ACTUALLY FEASIBLE (throughput_B >= 0.5 - 1e-3, "
    "asserted from the achieved value, not assumed from the penalty), neither "
    "R14 arm beats R1-optimised on the metric its own arm targets at r = 32 -- "
    "min-over-tolerance 8-bit error for the mu-robust arm against 0.119, "
    "absolute-rail clipping fraction for the rail arm against 0.8664 -- then "
    "mask optimisation cannot improve realisability at r = 32 at a throughput "
    "the link budget can pay for. "
    "What follows is ONLY that, at this throughput floor and this optimiser. "
    "It does NOT follow that mask design is ineffective at r = 16, where R12 "
    "already reached parity with R1-optimised at 3.1x the throughput; nor that "
    "kappa_F is the wrong diagnostic, which Gate D established independently "
    "at log-correlation 0.998-1.000. "
    "If an arm wins but is INFEASIBLE, that is recorded as a failure of this "
    "run, not as a win -- R12's rail arm was misread exactly that way.")


def mu_robust_objective(D: torch.Tensor) -> torch.Tensor:
    """Mean of log kappa_F(mu) over the mu grid.

    A single mu is blind below sqrt(mu); averaging log kappa_F over a grid that
    spans the evaluation range means the small-mu terms keep the tail in view.
    """
    return torch.stack([0.5 * torch.log(R12.kappa_F_sq(D, mu).clamp_min(1e-30))
                        for mu in MU_GRID]).mean()


def optimise(Vm_np, r, seed, arm, device, targets=None,
             steps=STEPS, lr=0.05, outer=OUTER):
    """Augmented Lagrangian on throughput_B >= THR_MIN.

    L(theta, lam) = f(theta) + lam * g + (rho/2) * g^2,  g = max(0, THR_MIN - thr)
    with lam <- lam + rho * g after each outer round. Unlike a fixed exterior
    penalty this converges to a FEASIBLE point at finite rho, which is the whole
    reason R12's r = 32 arm has to be discarded.
    """
    torch.manual_seed(seed)
    asm = R1.get_asm()
    Vm = torch.tensor(Vm_np, dtype=torch.complex64, device=device)
    g = torch.Generator().manual_seed(seed)
    tb = torch.nn.Parameter(((torch.rand(3, 32, 32, generator=g) * 2 - 1) * math.pi).to(device))
    ta = torch.nn.Parameter(((torch.rand(3, 32, 32, generator=g) * 2 - 1) * math.pi).to(device))
    opt = torch.optim.Adam([tb, ta], lr=lr)
    lam = 0.0
    per = max(1, steps // outer)
    hist = []
    for it in range(steps):
        opt.zero_grad()
        D = R8.build(tb, ta, Vm, asm)
        f = (mu_robust_objective(D) if arm == "mu_robust"
             else torch.log(R12.smooth_max_abs_m(D, MU_GRID[1], targets).clamp_min(1e-30)))
        thr = R12.throughput_B(R8._Bof(tb, Vm, asm), r)
        viol = torch.clamp(THR_MIN - thr, min=0.0)
        (f + lam * viol + 0.5 * RHO * viol ** 2).backward()
        opt.step()
        if (it + 1) % per == 0:                      # outer multiplier update
            with torch.no_grad():
                D = R8.build(tb, ta, Vm, asm)
                t = R12.throughput_B(R8._Bof(tb, Vm, asm), r)
                lam = max(0.0, lam + RHO * float(max(0.0, THR_MIN - t)))
            hist.append(dict(step=it + 1, thr=float(t), lam=lam))
    # FEASIBILITY RESTORATION. An augmented Lagrangian converges to a feasible
    # point at finite rho, but not necessarily within a fixed step budget -- and
    # a run that stops just inside the infeasible region is the exact defect
    # R14 exists to remove. So if the constraint is still violated, escalate rho
    # geometrically on the violation alone until it is met or the cap is hit.
    # Either way the achieved throughput is returned and asserted by the caller;
    # this never fabricates feasibility.
    rho_r, restored = RHO, 0
    for _ in range(RESTORE_ROUNDS):
        with torch.no_grad():
            t_now = float(R12.throughput_B(R8._Bof(tb, Vm, asm), r))
        if t_now >= THR_MIN:
            break
        rho_r *= 4.0
        for _ in range(RESTORE_STEPS):
            opt.zero_grad()
            thr = R12.throughput_B(R8._Bof(tb, Vm, asm), r)
            (rho_r * torch.clamp(THR_MIN - thr, min=0.0) ** 2).backward()
            opt.step()
            restored += 1
    with torch.no_grad():
        D = R8.build(tb, ta, Vm, asm)
        t_fin = float(R12.throughput_B(R8._Bof(tb, Vm, asm), r))
    hist.append(dict(step=steps + restored, thr=t_fin, lam=lam,
                     restore_steps=restored, rho_final=rho_r))
    return tb.detach(), ta.detach(), D.detach(), hist


def main(seed: int = V.SEED_DEFAULT):
    t0 = time.time()
    dev = V.DEVICE
    fal = V.Falsifier(FALSIFIER)
    mb = GD.load_AB()
    print(f"[R14] device={dev}  mu grid={MU_GRID}  augmented Lagrangian rho={RHO}")

    rows = []
    for r in RS:
        Vm_np = np.load(V.HERE / f"mode_basis_r{r}.npy")
        tg = R12.target_batch(r, dev, seed=r)
        for fam, (ka, kb) in [("trained_AoA", ("A_r{r}", "B_r{r}")),
                              ("R1_optimised", ("A_r{r}_optimised",
                                                "B_r{r}_optimised"))]:
            A, B = np.asarray(mb[ka.format(r=r)]), np.asarray(mb[kb.format(r=r)])
            rows.append(dict(r=r, family=fam, seed=-1, arm="reference",
                             feasible=bool((np.abs(B) ** 2).sum() / r >= THR_MIN - 1e-3),
                             **R12.evaluate_family(A, B, r, 0)))
        for arm in ("mu_robust", "rail"):
            for s_i in range(N_SEEDS):
                tb, ta, D, hist = optimise(Vm_np, r, seed + s_i, arm, dev, targets=tg)
                A, B = R8.AB_from_theta(tb, ta, Vm_np, dev)
                m = R12.evaluate_family(A, B, r, s_i)
                feas = bool(m["throughput_B"] >= THR_MIN - 1e-3)
                rows.append(dict(r=r, family=f"R14_{arm}", seed=s_i, arm=arm,
                                 feasible=feas, **m))
                print(f"  r={r:2d} R14_{arm:9s} seed{s_i} "
                      f"min_q8={m['min_q8_perprompt_iq']:.4f} "
                      f"clip={m['min_clip_frac_abs_rail']:.4f} "
                      f"thrB={m['throughput_B']:.4f} "
                      f"{'FEASIBLE' if feas else 'INFEASIBLE'} "
                      f"[{time.time()-t0:.0f}s]", flush=True)

    df = pd.DataFrame(rows)
    agg = V.agg_seeds(df, ["r", "family"],
                      ["min_q8_perprompt_iq", "min_clip_frac_abs_rail",
                       "kappa_F_at_best", "throughput_B", "effective_rank"],
                      log_cols=("min_q8_perprompt_iq", "kappa_F_at_best"))

    def cell(r, fam, col, feasible_only=False):
        g = df[(df.r == r) & (df.family == fam)]
        if feasible_only:
            g = g[g.feasible]
        return (float(g[col].mean()), int(len(g))) if len(g) else (np.nan, 0)

    ref, _ = cell(32, "R1_optimised", "min_q8_perprompt_iq")
    ref_c, _ = cell(32, "R1_optimised", "min_clip_frac_abs_rail")
    mu, n_mu = cell(32, "R14_mu_robust", "min_q8_perprompt_iq", True)
    rail, n_rail = cell(32, "R14_rail", "min_clip_frac_abs_rail", True)
    mu_thr, _ = cell(32, "R14_mu_robust", "throughput_B")
    rail_thr, _ = cell(32, "R14_rail", "throughput_B")

    # An arm counts only if it won AT A FEASIBLE POINT.
    mu_wins = bool(n_mu > 0 and np.isfinite(mu) and mu < ref)
    rail_wins = bool(n_rail > 0 and np.isfinite(rail) and rail < ref_c)
    infeasible = int((~df[df.arm != "reference"].feasible).sum())

    if n_mu == 0 and n_rail == 0:
        fal.evaluate(True, "NO feasible optimised run at r = 32 in either arm "
                           "(all violated throughput_B >= 0.5). The augmented "
                           "Lagrangian did not reach feasibility; recorded as a "
                           "failure of this run.")
    else:
        fal.evaluate(not (mu_wins or rail_wins),
                     f"r=32 at FEASIBLE points: mu_robust min-over-tol 8-bit "
                     f"{mu:.4f} ({n_mu}/{N_SEEDS} feasible, thrB {mu_thr:.4f}) "
                     f"vs R1_optimised {ref:.4f}; rail clipping {rail:.4f} "
                     f"({n_rail}/{N_SEEDS} feasible, thrB {rail_thr:.4f}) vs "
                     f"{ref_c:.4f}. mu_robust wins = {mu_wins}; "
                     f"rail wins = {rail_wins}.")

    summary = dict(
        experiment=NAME, status="ran",
        falsifier=fal.text, falsifier_triggered=fal.triggered,
        falsifier_evidence=fal.evidence,
        supersedes=dict(
            experiment="R12_calibrated_objective",
            defect_1=("exterior quadratic penalty never reached feasibility at "
                      "r = 32 (thrB 0.4888 / 0.4846 against 0.5), so neither arm "
                      "was scored at a feasible point"),
            defect_2=("objective at fixed mu = 1e-7 is blind below sqrt(mu); "
                      "measured 3.4 % of the r = 32 spectrum lies there, hiding "
                      "a factor of 6.4 in kappa_F, against 0.0 % at r = 16"),
            r12_remains_valid_at="r = 16, where the blind region is empty "
                                 "(kappa_F(mu) = kappa_F(machine) to 1.0x)"),
        quantiser_conventions=SPECS,
        config=dict(mu_grid=MU_GRID, grid=GRID, n_seeds=N_SEEDS, steps=STEPS,
                    r_list=RS, throughput_constraint=THR_MIN, rho=RHO,
                    outer_updates=OUTER, tols=TOLS, device=dev, seed=seed,
                    constraint_method="augmented Lagrangian (finite rho, "
                                      "converges to feasibility)",
                    objective="mean over mu grid of log kappa_F(mu)"),
        results=dict(
            r32_R1_optimised_min_q8=ref, r32_R1_optimised_clip=ref_c,
            r32_R14_mu_robust_min_q8_feasible=mu,
            r32_R14_mu_robust_n_feasible=n_mu,
            r32_R14_rail_clip_feasible=rail, r32_R14_rail_n_feasible=n_rail,
            r32_R14_mu_robust_throughput_B=mu_thr,
            r32_R14_rail_throughput_B=rail_thr,
            mu_robust_wins=mu_wins, rail_wins=rail_wins,
            n_infeasible_runs=infeasible,
            per_cell=agg.to_dict("records")),
        units={"min_q8_*": "relative Frobenius", "throughput_B": "fraction"},
        runtime_s=time.time() - t0,
        notes=("Feasibility is asserted from the ACHIEVED throughput_B of each "
               "run and recorded per row, because R12's rail arm won on its "
               "target while infeasible and that was reported as a loss. A win "
               "at an infeasible point is not a win."))
    out = V.write_outputs(NAME, summary, df, dict(agg=agg.to_records(index=False)))
    agg.to_csv(out / "data_agg.csv", index=False)
    return df, agg


if __name__ == "__main__":
    main()
