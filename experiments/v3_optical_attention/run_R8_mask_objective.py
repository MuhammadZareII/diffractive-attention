"""R8 -- Mask optimisation against the RIGHT objective.

HYPOTHESIS. With ||D^+_mu||_F as the objective -- the quantity that IS the
amplification -- mask optimisation moves it, whereas R1's bulk, scale-invariant
proxies (effective rank, mutual coherence) could not.

PRE-REGISTERED FALSIFIER (fixed before running, not revised afterwards):
    If optimising ||D^+_mu||_F directly fails to improve min-over-tolerance
    8-bit error at r = 32 relative to the best round-one family, then mask
    design is not the lever for writability at all, and the paper should report
    a tail-conditioning obstruction that mask design cannot remove -- with the
    energy-conservation floor r/||D||_F attached as the reason.

OBJECTIVE, and why it is SVD-free. For Tikhonov regularisation
    ||D^+_mu||_F^2 = sum_i sigma_i^2/(sigma_i^2+mu)^2 = tr( G (G+mu I)^{-2} ),
with G = D D^H of size r^2. Two Hermitian solves, no SVD and no eigendecomposition
-- which matters because round 2 found the SVD backward on a 1024x1024 complex
matrix made a single optimisation run take hours.

OPERATING mu = 1e-7, taken from R7's Tikhonov sweep at r = 32 (best for
trained-AoA and random; optimised preferred 1e-9). Sensitivity across the whole
mu grid is reported for the final stacks rather than assumed.

Six families compared on the full metric set: flat, trained-AoA, random,
R1-optimised, R8-optimised, R8-optimised-with-throughput-penalty.
"""
from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd
import torch
from scipy.io import loadmat, savemat

import r1_dictionary as R1
import v3_py as V

FALSIFIER = ("If optimising ||D^+_mu||_F directly fails to improve "
             "min-over-tolerance 8-bit error at r = 32 relative to the best "
             "round-one family, then mask design is not the lever for "
             "writability at all, and the paper should report a tail-conditioning "
             "obstruction that mask design cannot remove.")

MU_OP = 1e-7
GRID = 128          # X3/R6/R7 convention -- NOT R1's 64; see Gate C
N_SEEDS = 5
STEPS = 250
TOLS = [2e-13, 1e-6, 1.22e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]


def pinv_frob_sq(D: torch.Tensor, mu: float) -> torch.Tensor:
    """||D^+_mu||_F^2 = tr(G (G+mu I)^{-2}), G = D D^H. Differentiable, no SVD."""
    G = D @ D.conj().T
    n = G.shape[0]
    Gm = G + mu * torch.eye(n, dtype=G.dtype, device=G.device)
    X = torch.linalg.solve(Gm, G)
    Y = torch.linalg.solve(Gm, X)
    return torch.diagonal(Y).sum().real


def objective(D, mu, r, lam_thr=0.0, B=None):
    """log amplification, optionally penalised for lost throughput."""
    amp = torch.sqrt(pinv_frob_sq(D, mu).clamp_min(1e-30)) / r
    loss = torch.log(amp)
    if lam_thr > 0 and B is not None:
        thr = (B.abs() ** 2).sum() / r
        loss = loss - lam_thr * torch.log(thr.clamp_min(1e-30))
    return loss


def build(theta_B, theta_A, Vm, asm, grid=GRID):
    D = R1.build_D(theta_B, theta_A, Vm, asm, grid=grid)
    return D


def optimise(Vm_np, r, seed, lam_thr, device, steps=STEPS, lr=0.05, verbose=False):
    torch.manual_seed(seed)
    asm = R1.get_asm()
    Vm = torch.tensor(Vm_np, dtype=torch.complex64, device=device)
    g = torch.Generator().manual_seed(seed)
    tb = torch.nn.Parameter(((torch.rand(3, 32, 32, generator=g) * 2 - 1) * math.pi).to(device))
    ta = torch.nn.Parameter(((torch.rand(3, 32, 32, generator=g) * 2 - 1) * math.pi).to(device))
    opt = torch.optim.Adam([tb, ta], lr=lr)
    for it in range(steps):
        opt.zero_grad()
        D = build(tb, ta, Vm, asm)
        # B is needed for the throughput penalty; recompute cheaply from the stack
        loss = objective(D, MU_OP, r, lam_thr, B=None if lam_thr == 0 else _Bof(tb, Vm, asm))
        loss.backward()
        opt.step()
        if verbose and it % 50 == 0:
            print(f"      step {it:4d} loss={float(loss):+.4f}")
    with torch.no_grad():
        D = build(tb, ta, Vm, asm)
    return tb.detach(), ta.detach(), D.detach()


def _Bof(theta_B, Vm, asm):
    r = Vm.shape[1]
    Vin = Vm.T.reshape(r, 32, 32).permute(0, 2, 1)
    outB = R1.stack_forward(theta_B, Vin, asm, grid=GRID)
    return outB.permute(0, 2, 1).reshape(r, R1.M_CELL).transpose(0, 1)


def AB_from_theta(theta_B, theta_A, Vm_np, device):
    """A (r,1024) and B (1024,r) in numpy, matching Gate C / X3 convention."""
    asm = R1.get_asm()
    Vm = torch.tensor(Vm_np, dtype=torch.complex64, device=device)
    r = Vm_np.shape[1]
    with torch.no_grad():
        Vin = torch.tensor(np.ascontiguousarray(
            Vm_np.reshape(32, 32, r, order="F").transpose(2, 0, 1)),
            dtype=torch.complex64, device=device)
        outB = R1.stack_forward(theta_B, Vin, asm, grid=GRID)
        Bm = outB.permute(0, 2, 1).reshape(r, R1.M_CELL).transpose(0, 1)
        eye = torch.zeros(R1.M_CELL, 32, 32, dtype=torch.complex64, device=device)
        idx = torch.arange(R1.M_CELL, device=device)
        eye[idx, idx % 32, idx // 32] = 1.0
        outA = R1.stack_forward(theta_A, eye, asm, grid=GRID)
        flatA = outA.permute(0, 2, 1).reshape(R1.M_CELL, R1.M_CELL)
        Am = Vm.conj().T @ flatA.T
    return (Am.cpu().numpy().astype(np.complex128),
            Bm.cpu().numpy().astype(np.complex128))


def min_q8(A, B, r, seed):
    """Min-over-tolerance 8-bit (I/Q) error, same protocol as R7."""
    from run_R7_regularised_writer import dictionary, evaluate, synth_prompts
    D = dictionary(A, B)
    U, s, Vh = np.linalg.svd(D, full_matrices=False)
    rng = np.random.default_rng(seed)
    P = synth_prompts(rng, r, 64, 30)
    best = (np.inf, None, None, None)
    for tol in TOLS:
        k = int((s > tol * s[0]).sum())
        Dp = (Vh[:k].conj().T * (1 / s[:k])) @ U[:, :k].conj().T
        m = evaluate(Dp, A, B, P, rng, r)
        if m["q8_iq"] < best[0]:
            best = (m["q8_iq"], tol, k, m["recon_rel_err"])
    return best


def main(seed: int = V.SEED_DEFAULT):
    t0 = time.time()
    fal = V.Falsifier(FALSIFIER)
    dev = V.DEVICE
    ab = loadmat(str(V.RESULTS_ROOT / "X3_memory_block" / "AB_export.mat"))
    rows, store = [], {}

    for r in (16, 32):
        Vm_np = np.load(V.HERE / f"mode_basis_r{r}.npy")

        # round-one families, straight from the exported operators
        for fam, sfx in (("flat", None), ("trained_AoA", ""),
                         ("random", "_random"), ("R1_optimised", "_optimised")):
            if fam == "flat":
                z = torch.zeros(3, 32, 32, device=dev)
                A, B = AB_from_theta(z, z.clone(), Vm_np, dev)
            else:
                A, B = ab[f"A_r{r}{sfx}"], ab[f"B_r{r}{sfx}"]
            from run_R7_regularised_writer import dictionary
            D = dictionary(A, B)
            dm = V.dict_metrics(D, A=A, B=B, r=r, M_cell=A.shape[1])
            q8, tol, k, resid = min_q8(A, B, r, seed + r)
            rows.append(dict(r=r, family=fam, seed=-1, **dm, min_q8=q8,
                             best_tol=tol, rank_at_best=k, residual_at_best=resid))
            print(f"[R8] r={r} {fam:14s} pinvF/r={dm['pinv_frob_over_r']:.4g} "
                  f"minq8={q8:.4f} thrB={dm.get('throughput_B', np.nan):.4g}")

        # R8-optimised, with and without a throughput penalty
        for fam, lam in (("R8_optimised", 0.0), ("R8_optimised_thrpen", 0.25)):
            for sd in range(N_SEEDS):
                tb, ta, _ = optimise(Vm_np, r, seed + 1000 * sd + r, lam, dev,
                                     verbose=(sd == 0))
                A, B = AB_from_theta(tb, ta, Vm_np, dev)
                from run_R7_regularised_writer import dictionary
                D = dictionary(A, B)
                dm = V.dict_metrics(D, A=A, B=B, r=r, M_cell=A.shape[1])
                q8, tol, k, resid = min_q8(A, B, r, seed + r)
                rows.append(dict(r=r, family=fam, seed=sd, **dm, min_q8=q8,
                                 best_tol=tol, rank_at_best=k,
                                 residual_at_best=resid))
                print(f"[R8] r={r} {fam:14s} seed={sd} "
                      f"pinvF/r={dm['pinv_frob_over_r']:.4g} minq8={q8:.4f} "
                      f"thrB={dm.get('throughput_B', np.nan):.4g} "
                      f"effrank={dm['effective_rank']:.1f} ({time.time()-t0:.0f}s)")
                if sd == 0 and fam == "R8_optimised":
                    store[f"theta_B_r{r}_R8"] = tb.cpu().numpy()
                    store[f"theta_A_r{r}_R8"] = ta.cpu().numpy()
                    store[f"A_r{r}_R8"] = A
                    store[f"B_r{r}_R8"] = B

    df = pd.DataFrame(rows)
    out = V.RESULTS_ROOT / "R8_mask_objective"
    out.mkdir(parents=True, exist_ok=True)
    savemat(str(out / "R8_masks.mat"), store)

    agg = V.agg_seeds(df[df.seed >= 0], ["r", "family"],
                      ["pinv_frob_over_r", "min_q8", "effective_rank",
                       "coherence", "throughput_B", "D_frob_sq"],
                      log_cols=("pinv_frob_over_r", "min_q8"))
    det = df[df.seed < 0][["r", "family", "pinv_frob_over_r", "min_q8",
                           "effective_rank", "coherence", "throughput_B",
                           "D_frob_sq"]]
    agg.to_csv(out / "data_aggregate.csv", index=False)
    print("\n--- deterministic families ---")
    print(det.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    print("\n--- optimised families (mean +/- 95% CI) ---")
    print(agg.to_string(index=False, float_format=lambda x: f"{x:.4g}"))

    # falsifier: R8 vs the best round-one family at r=32
    r1_best = det[(det.r == 32)].min_q8.min()
    r8 = agg[(agg.r == 32) & (agg.family == "R8_optimised")]
    r8_q8 = float(r8.min_q8_mean.iloc[0]) if len(r8) else float("nan")
    fal.evaluate(
        triggered=not (r8_q8 < r1_best),
        evidence=(f"r=32 min-over-tolerance 8-bit: R8-optimised {r8_q8:.4f} vs "
                  f"best round-one family {r1_best:.4f}"))

    # do the two objectives disagree?
    dis = None
    if len(r8):
        r1o = det[(det.r == 32) & (det.family == "R1_optimised")]
        if len(r1o):
            dis = bool(float(r8.effective_rank_mean.iloc[0]) <
                       float(r1o.effective_rank.iloc[0]) and r8_q8 < float(r1o.min_q8.iloc[0]))
    res = dict(r32_R8_min_q8=r8_q8, r32_best_round_one=float(r1_best),
               objectives_disagree=dis, mu_operating=MU_OP)
    for _, row in agg.iterrows():
        res[f"pinvF_over_r_r{int(row.r)}_{row.family}"] = float(row.pinv_frob_over_r_mean)
        res[f"min_q8_r{int(row.r)}_{row.family}"] = float(row.min_q8_mean)
    for _, row in det.iterrows():
        res[f"pinvF_over_r_r{int(row.r)}_{row.family}"] = float(row.pinv_frob_over_r)
        res[f"min_q8_r{int(row.r)}_{row.family}"] = float(row.min_q8)

    summary = dict(
        experiment="R8_mask_objective", status="ran",
        falsifier=fal.text, falsifier_triggered=fal.triggered,
        falsifier_evidence=fal.evidence,
        config=dict(mu_operating=MU_OP, grid=GRID, n_seeds=N_SEEDS, steps=STEPS,
                    families=["flat", "trained_AoA", "random", "R1_optimised",
                              "R8_optimised", "R8_optimised_thrpen"],
                    throughput_penalty_lambda=0.25, r_list=[16, 32],
                    device=dev, seed=seed,
                    objective="minimise log(||D^+_mu||_F / r), SVD-free via "
                              "tr(G (G+mu I)^-2)",
                    grid_note="GRID=128 = X3/R6/R7 convention, NOT R1's 64; "
                              "Gate C measured 237% difference in pinv_frob at r=32"),
        results=res,
        units={"pinv_frob_over_r": "dimensionless (rms amplification)",
               "min_q8": "relative Frobenius", "throughput_B": "fraction"},
        runtime_s=time.time() - t0,
        notes=("Effective rank and coherence are computed as DIAGNOSTICS only and "
               "are never optimised here -- that is the whole point. If the "
               "R8-optimised stack has worse effective rank than the R1-optimised "
               "stack while having better amplification, the two objectives "
               "genuinely disagree and that is the paper's design rule. "
               "The throughput-penalised arm exists because the plain objective, "
               "like R1's, can still buy amplification with optical energy; "
               "throughput_B is reported for every family either way."),
    )
    V.write_outputs("R8_mask_objective", summary, df, None)
    print(f"\n[R8] done in {time.time()-t0:.0f}s")
    return df, agg


if __name__ == "__main__":
    main()
