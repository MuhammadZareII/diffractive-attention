"""R2 -- X4b redone with joint training. Decides the writer question.

HYPOTHESIS. The additive writer m_t = sum_j g(z_j) fails in X4b because g was
fitted to a frozen, task-mismatched dictionary -- not because additivity is
structurally inadequate.

PRE-REGISTERED FALSIFIER (written before running, not revised afterwards):
    If held-out relative error stays above ~0.4 even with A, B and g trained
    jointly on the optimised stack, additivity really is the obstruction and v3
    must adopt a gated or decaying update rule instead.

Three arms, identical data, identical r, >= 5 seeds:

  A  replication      A,B frozen AoA-trained     g fitted post hoc
  B  better dictionary A,B frozen OPTIMISED (R1)  g fitted post hoc
  C  joint            A,B trained WITH g          g trained jointly

The A -> B -> C gap is the result: it decomposes the failure into a
conditioning component (A->B) and a training-regime component (B->C). Reported
as a decomposition, not three separate numbers.

If arm C still fails, a GATED update m_{t+1} = lambda * m_t + g(z_t) with
learned lambda is tested before concluding.

Run:  python run_R2_writer_arms.py
"""
from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.io import loadmat

import r1_dictionary as R1
import v3_py as V
from run_X4b_writer import PromptGen, vec_f

FALSIFIER = ("If held-out relative error stays above ~0.4 even with A, B and g "
             "trained jointly on the optimised stack, additivity really is the "
             "obstruction and v3 must adopt a gated or decaying update rule.")

GRID = 64
N_SEEDS = 5


class Writer(nn.Module):
    """Shared per-token writer g. The wide head is applied AFTER summing over
    tokens, which is exact because the head is affine and the token combination
    is a plain sum (see run_X4b_writer.MLPWriter for the derivation)."""

    def __init__(self, d_in, M, hidden=256, gated=False):
        super().__init__()
        self.M, self.gated = M, gated
        self.body = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(),
                                  nn.Linear(hidden, hidden), nn.GELU())
        self.head = nn.Linear(hidden, 2 * M)
        if gated:
            # learned per-cell decay in (0,1); the gated arm cannot use the
            # sum-then-project shortcut, so it runs the recurrence explicitly.
            self.logit_lambda = nn.Parameter(torch.zeros(M))

    def forward(self, Z):
        if not self.gated:
            h = self.body(Z).sum(1)
            T = Z.shape[1]
            m = self.head(h) + (T - 1) * self.head.bias
            return torch.complex(m[:, :self.M], m[:, self.M:])
        lam = torch.sigmoid(self.logit_lambda)
        g = self.head(self.body(Z))                      # (n, T, 2M)
        gc = torch.complex(g[..., :self.M], g[..., self.M:])
        m = torch.zeros_like(gc[:, 0])
        for t in range(Z.shape[1]):
            m = lam * m + gc[:, t]
        return m


def fit(D, Ztr, Str, Zte, Ste, seed, epochs=30, lr=3e-3, gated=False,
        theta=None, Vm=None, asm=None):
    """Fit the writer (and optionally the masks) and return (train, heldout) error.

    If `theta` is given it is (theta_B, theta_A) as nn.Parameters and the
    dictionary is REBUILT each step -- that is arm C.
    """
    torch.manual_seed(seed)
    joint = theta is not None
    M = R1.M_CELL
    mdl = Writer(Ztr.shape[-1], M, gated=gated).to(V.DEVICE)
    params = list(mdl.parameters()) + (list(theta) if joint else [])
    opt = torch.optim.Adam(params, lr=lr)

    dev = V.DEVICE
    Zt = torch.tensor(Ztr, dtype=torch.float32, device=dev)
    St = torch.tensor(Str, dtype=torch.complex64, device=dev)
    Ze = torch.tensor(Zte, dtype=torch.float32, device=dev)
    Se = torch.tensor(Ste, dtype=torch.complex64, device=dev)
    Dt = None if joint else D

    def rel(Z, S, Dcur):
        Sh = mdl(Z) @ Dcur.T
        return (torch.linalg.norm(Sh - S, dim=1) /
                torch.linalg.norm(S, dim=1)).mean()

    n, bs = len(Zt), 256
    for _ in range(epochs):
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            Dcur = R1.build_D(theta[0], theta[1], Vm, asm, grid=GRID) if joint else Dt
            rel(Zt[idx], St[idx], Dcur).backward()
            opt.step()
    with torch.no_grad():
        Dcur = R1.build_D(theta[0], theta[1], Vm, asm, grid=GRID) if joint else Dt
        return float(rel(Zt, St, Dcur)), float(rel(Ze, Se, Dcur))


def dictionary(kind, r, Vm, asm, seed=0):
    if kind == "trained_AoA":
        d = loadmat(str(V.REPO_ROOT / "room_editor" / "exports" /
                        "FullD2NN-K3L40-AoA-chamber_fixed-Ap32.mat"))
        th = np.stack([d[f"theta_{k+1}"] for k in range(3)]).astype(np.float32)
        tb = torch.tensor(th).to(V.DEVICE)
        ta = torch.tensor(th[::-1].copy()).to(V.DEVICE)
    elif kind == "optimised":
        o = loadmat(str(V.RESULTS_ROOT / "R1_dictionary_design" / "optimised_masks.mat"))
        tb = torch.tensor(o[f"theta_B_r{r}"], dtype=torch.float32).to(V.DEVICE)
        ta = torch.tensor(o[f"theta_A_r{r}"], dtype=torch.float32).to(V.DEVICE)
    else:
        raise ValueError(kind)
    with torch.no_grad():
        return R1.build_D(tb, ta, Vm, asm, grid=GRID), (tb, ta)


def main(seed: int = V.SEED_DEFAULT):
    t0 = time.time()
    fal = V.Falsifier(FALSIFIER)
    asm = R1.get_asm()
    rows = []

    def run_cell(r, T, ptype, arm, sd, Vm, Vm_np, gated=False):
        rng = np.random.default_rng(seed + 7 * sd + r)
        pg = PromptGen(r, 4 * r, rng, head=0)
        Ztr, Zte = pg.tokens(1500, T, ptype, rng), pg.tokens(750, T, ptype, rng)
        Str, Ste = vec_f(pg.state(Ztr)[0], r), vec_f(pg.state(Zte)[0], r)

        if arm == "A":
            D, _ = dictionary("trained_AoA", r, Vm, asm)
            tr, te = fit(D, Ztr, Str, Zte, Ste, seed + sd, gated=gated)
        elif arm == "B":
            D, _ = dictionary("optimised", r, Vm, asm)
            tr, te = fit(D, Ztr, Str, Zte, Ste, seed + sd, gated=gated)
        else:                                   # arm C: joint
            g = torch.Generator().manual_seed(seed + 31 * sd + r)
            tb = nn.Parameter(((torch.rand(3, 32, 32, generator=g) * 2 - 1)
                               * math.pi).to(V.DEVICE))
            ta = nn.Parameter(((torch.rand(3, 32, 32, generator=g) * 2 - 1)
                               * math.pi).to(V.DEVICE))
            tr, te = fit(None, Ztr, Str, Zte, Ste, seed + sd, gated=gated,
                         theta=(tb, ta), Vm=Vm, asm=asm)
        rows.append(dict(experiment="R2", arm=arm, gated=gated, r=r,
                         context_length=T, prompt_type=ptype, seed=sd,
                         train_rel_err=tr, heldout_rel_err=te, source="synthetic"))
        print(f"  arm {arm}{'+gate' if gated else '':5s} r={r:2d} T={T:4d} "
              f"{ptype:11s} seed={sd}  heldout={te:.4f}   ({time.time()-t0:.0f}s)")
        return te

    modes = {r: (torch.tensor(np.load(V.HERE / f"mode_basis_r{r}.npy"),
                              dtype=torch.complex64, device=V.DEVICE),
                 np.load(V.HERE / f"mode_basis_r{r}.npy")) for r in (16, 32)}

    # ── main decomposition: r x arm, T = 64, gaussian, 5 seeds ──────────
    print("[R2] main A->B->C decomposition")
    for r in (16, 32):
        Vm, Vm_np = modes[r]
        for arm in ("A", "B", "C"):
            for sd in range(N_SEEDS):
                run_cell(r, 64, "gaussian", arm, sd, Vm, Vm_np)

    # ── context-length sweep (3 seeds) ──────────────────────────────────
    print("[R2] context-length sweep")
    Vm, Vm_np = modes[32]
    for T in (4, 16, 256):
        for arm in ("A", "B", "C"):
            for sd in range(2):
                run_cell(32, T, "gaussian", arm, sd, Vm, Vm_np)

    # ── prompt-type check (3 seeds) ─────────────────────────────────────
    print("[R2] prompt-type check")
    for ptype in ("heavy_tail", "repeated"):
        for arm in ("A", "B", "C"):
            for sd in range(2):
                run_cell(32, 64, ptype, arm, sd, Vm, Vm_np)

    df = pd.DataFrame(rows)
    out_dir = V.RESULTS_ROOT / "R2_writer_arms"
    out_dir.mkdir(parents=True, exist_ok=True)

    agg = V.agg_seeds(df[(df.context_length == 64) & (df.prompt_type == "gaussian")],
                      ["r", "arm", "gated"], ["heldout_rel_err"])
    print("\n", agg.round(4).to_string(index=False))

    def cell(r, arm, gated=False):
        s = agg[(agg.r == r) & (agg.arm == arm) & (agg.gated == gated)]
        if not len(s):
            return (float("nan"),) * 3
        return (float(s.heldout_rel_err_mean.iloc[0]),
                float(s.heldout_rel_err_ci_lo.iloc[0]),
                float(s.heldout_rel_err_ci_hi.iloc[0]))

    # ── falsifier: does arm C get below ~0.4? ───────────────────────────
    cvals = {r: cell(r, "C")[0] for r in (16, 32)}
    c_fails = any(v > 0.4 for v in cvals.values())

    # ── if C fails, test the gated update before concluding ─────────────
    gate_vals = {}
    if c_fails:
        print("[R2] arm C did not clear 0.4 -- testing the GATED update")
        for r in (16, 32):
            Vm, Vm_np = modes[r]
            for sd in range(N_SEEDS):
                run_cell(r, 64, "gaussian", "C", sd, Vm, Vm_np, gated=True)
        df = pd.DataFrame(rows)
        agg = V.agg_seeds(df[(df.context_length == 64) & (df.prompt_type == "gaussian")],
                          ["r", "arm", "gated"], ["heldout_rel_err"])
        gate_vals = {r: cell(r, "C", True)[0] for r in (16, 32)}

    agg.to_csv(out_dir / "data_aggregate.csv", index=False)

    fal.evaluate(
        triggered=c_fails,
        evidence=(f"arm C held-out error (T=64, gaussian) = "
                  f"{ {k: round(v,3) for k,v in cvals.items()} } vs threshold 0.4"
                  + (f"; gated variant = { {k: round(v,3) for k,v in gate_vals.items()} }"
                     if gate_vals else "")))

    # ── log-log slope vs T, per arm ─────────────────────────────────────
    slopes = {}
    for arm in ("A", "B", "C"):
        s = df[(df.arm == arm) & (df.r == 32) & (df.prompt_type == "gaussian") &
               (~df.gated)].groupby("context_length").heldout_rel_err.mean()
        if len(s) >= 2:
            slopes[f"loglog_slope_arm{arm}_r32"] = float(
                np.polyfit(np.log(s.index.values), np.log(s.values), 1)[0])

    res = dict(slopes)
    for r in (16, 32):
        for arm in ("A", "B", "C"):
            m, lo, hi = cell(r, arm)
            res[f"heldout_r{r}_arm{arm}_mean"] = m
            res[f"heldout_r{r}_arm{arm}_ci_lo"] = lo
            res[f"heldout_r{r}_arm{arm}_ci_hi"] = hi
        a, b, c = cell(r, "A")[0], cell(r, "B")[0], cell(r, "C")[0]
        res[f"gap_conditioning_r{r}_AtoB"] = a - b
        res[f"gap_training_r{r}_BtoC"] = b - c
        res[f"gap_total_r{r}_AtoC"] = a - c
        if gate_vals:
            m, lo, hi = cell(r, "C", True)
            res[f"heldout_r{r}_armC_gated_mean"] = m
            res[f"heldout_r{r}_armC_gated_ci_lo"] = lo
            res[f"heldout_r{r}_armC_gated_ci_hi"] = hi

    # ── figures ─────────────────────────────────────────────────────────
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    x = np.arange(2)
    w = 0.22
    for i, arm in enumerate(("A", "B", "C")):
        mu = [cell(r, arm)[0] for r in (16, 32)]
        er = [[mu[j] - cell(r, arm)[1] for j, r in enumerate((16, 32))],
              [cell(r, arm)[2] - mu[j] for j, r in enumerate((16, 32))]]
        ax.bar(x + (i - 1) * w, mu, w, yerr=er, capsize=4,
               label={"A": "A frozen AoA", "B": "B frozen optimised",
                      "C": "C joint"}[arm])
    if gate_vals:
        mu = [cell(r, "C", True)[0] for r in (16, 32)]
        ax.plot(x, mu, "k*", ms=14, label="C + gated update")
    ax.axhline(0.4, color="r", ls="--", label="falsifier threshold 0.4")
    ax.set_xticks(x); ax.set_xticklabels(["r=16", "r=32"])
    ax.set_ylabel("held-out $||S-\\hat S||_F/||S||_F$")
    ax.set_title("R2: A→B→C decomposition (T=64, mean ± 95% CI, 5 seeds)")
    ax.grid(alpha=.3, axis="y"); ax.legend(fontsize=8)
    V.savefig(fig, out_dir, "arms_decomposition")

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for arm in ("A", "B", "C"):
        s = df[(df.arm == arm) & (df.r == 32) & (df.prompt_type == "gaussian") &
               (~df.gated)].groupby("context_length").heldout_rel_err.agg(["mean", "std"])
        ax.errorbar(s.index, s["mean"], yerr=s["std"], marker="o", capsize=3, label=f"arm {arm}")
    ax.set_xscale("log"); ax.set_xlabel("context length T")
    ax.set_ylabel("held-out relative error"); ax.grid(alpha=.3); ax.legend()
    ax.set_title("R2: error vs context length, r=32")
    V.savefig(fig, out_dir, "error_vs_context_length")

    summary = dict(
        experiment="R2_writer_arms", status="ran",
        falsifier=fal.text, falsifier_triggered=fal.triggered,
        falsifier_evidence=fal.evidence,
        config=dict(r_list=[16, 32], arms=["A_frozen_AoA", "B_frozen_optimised",
                                           "C_joint"],
                    n_seeds=N_SEEDS, context_lengths=[4, 16, 64, 256],
                    prompt_types=["gaussian", "heavy_tail", "repeated"],
                    grid=GRID, epochs=30, lr=3e-3, batch_size=256, seed=seed,
                    device=V.DEVICE,
                    gated_tested=bool(gate_vals)),
        results=res,
        units={"heldout_rel_err": "relative Frobenius",
               "gap_*": "difference in relative Frobenius error",
               "loglog_slope": "d log err / d log T"},
        runtime_s=time.time() - t0,
        notes=(
            "The A->B->C decomposition is the result: A->B is the CONDITIONING "
            "component (same training regime, better dictionary), B->C is the "
            "TRAINING-REGIME component (same dictionary quality, jointly trained). "
            "Arm C trains the masks and the writer together, rebuilding the "
            "dictionary through physics.py's ASM at every step, which is the same "
            "regime X5 succeeds in. "
            "Round 1 found the log-log slope of error vs T was ~0 (no accumulation); "
            "loglog_slope_arm* here confirms whether that survives. "
            "SYNTHETIC context states; the real-activation version of arm C is in "
            "R3."),
    )
    V.write_outputs("R2_writer_arms", summary, df, None)
    print(f"[R2] done in {time.time()-t0:.1f} s")
    return df


if __name__ == "__main__":
    main()
