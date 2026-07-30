"""R4 -- Audit the X5 baseline, then test the inductive-bias claim.

Round 1 showed the factored optical model at 0.998 beating the unconstrained
full-state baseline at 0.930. That is surprising and, if real, is a better story
than "we lose a little to compression". It is also exactly what an under-trained
baseline looks like -- round 1 already caught one instance of this, where `full`
sat at 0.65 with 400 steps and moved to 0.930 with 1500.

PRE-REGISTERED FALSIFIER (round 2 does not state one for R4, so this is the
natural one and it is fixed before running):
    If a properly tuned `full` baseline reaches accuracy whose 95% CI overlaps
    or exceeds the factored optical model's, the "factored beats full" result
    was an artefact of under-training and must be withdrawn.

Order of work, per the brief:
  1. Audit `full` properly: learning-rate sweep, early stopping on a validation
     split, same step budget, >= 5 seeds. Report its BEST achievable accuracy.
  2. Only if the gap survives, probe the regulariser hypothesis by sweeping
     training-set size (a regulariser should help most in the low-data regime).
  3. Re-report the X5 sweep with CIs, LEADING WITH M = 64 -- at r = 16, M = 256
     is r^2, i.e. no compression at all, so quoting it as the headline
     understates the result.
  4. Add the R1-optimised stack as an extra arm at M = 16.

Run:  python run_R4_x5_audit.py
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.io import loadmat

import v3_py as V

sys.path.insert(0, str(V.REPO_ROOT / "train"))
import r1_dictionary as R1                              # noqa: E402
import x5_assoc_recall as X5                            # noqa: E402

FALSIFIER = ("If a properly tuned `full` baseline reaches accuracy whose 95% CI "
             "overlaps or exceeds the factored optical model's, the "
             "'factored beats full' result was an artefact of under-training and "
             "must be withdrawn.")

R = 16
N_SEEDS = 5
GROUPING = {1024: 1, 256: 2, 64: 4, 16: 8}


def train_eval_val(mode, r, M, steps, seed, lr, device="cpu",
                   n_train=None, early_stop=True, **kw):
    """X5 training with a validation split and early stopping.

    Round 1's train_eval had neither, which is precisely the gap the audit
    exists to close: `full` has far more parameters in its readout path and is
    the arm most likely to be mis-tuned by a fixed step count.
    """
    torch.manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    task = X5.AssocRecall(device=device)
    model = X5.Recaller(mode, r, M, **kw).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    gen_val = torch.Generator(device=device).manual_seed(seed + 555)
    a_v, q_v, y_v = task.batch(2048, gen_val)

    best_val, best_state, since = -1.0, None, 0
    bs = 256
    for step in range(steps):
        model.train()
        # `n_train` caps the number of DISTINCT episodes the model ever sees,
        # for the low-data probe. None = fresh episodes every step (round 1).
        if n_train is None:
            a, q, y = task.batch(bs, gen)
        else:
            g2 = torch.Generator(device=device).manual_seed(seed + 999)
            pool = task.batch(n_train, g2)
            idx = torch.randint(0, n_train, (bs,), generator=gen, device=device)
            a, q, y = pool[0][idx], pool[1][idx], pool[2][idx]
        opt.zero_grad()
        F.cross_entropy(model(a, q), y).backward()
        opt.step()

        if early_stop and (step + 1) % 100 == 0:
            model.eval()
            with torch.no_grad():
                v = (model(a_v, q_v).argmax(1) == y_v).float().mean().item()
            if v > best_val:
                best_val, best_state, since = v, \
                    {k: t.clone() for k, t in model.state_dict().items()}, 0
            else:
                since += 1
                if since >= 5:               # 500 steps without improvement
                    break
    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    gen_te = torch.Generator(device=device).manual_seed(seed + 10_000)
    with torch.no_grad():
        a, q, y = task.batch(4096, gen_te)
        pred = model(a, q).argmax(1)
        acc = (pred == y).float().mean().item()
        a1, qq, _ = task.batch(4096, gen_te)
        a2, _, _ = task.batch(4096, gen_te)
        y1 = a1.gather(1, qq.unsqueeze(1)).squeeze(1)
        y2 = a2.gather(1, qq.unsqueeze(1)).squeeze(1)
        diff = y1 != y2
        joint = ((model(a1, qq).argmax(1) == y1) &
                 (model(a2, qq).argmax(1) == y2))[diff].float().mean().item()
    return acc, joint, best_val


def build_operators(kind):
    """(A, B) for the trained-AoA stack (round 1) or the R1-optimised stack."""
    Vm = torch.tensor(np.load(V.HERE / f"mode_basis_r{R}.npy"), dtype=torch.complex64)
    asm = R1.get_asm()
    if kind == "trained_AoA":
        d = loadmat(str(V.REPO_ROOT / "room_editor" / "exports" /
                        "FullD2NN-K3L40-AoA-chamber_fixed-Ap32.mat"))
        th = np.stack([d[f"theta_{k+1}"] for k in range(3)]).astype(np.float32)
        tb, ta = torch.tensor(th), torch.tensor(th[::-1].copy())
    else:
        o = loadmat(str(V.RESULTS_ROOT / "R1_dictionary_design" / "optimised_masks.mat"))
        tb = torch.tensor(o[f"theta_B_r{R}"], dtype=torch.float32)
        ta = torch.tensor(o[f"theta_A_r{R}"], dtype=torch.float32)
    with torch.no_grad():
        # X5's Recaller wants A (r x M_cell) and B (M_cell x r) separately,
        # so rebuild them the same way x5_assoc_recall.build_AB does.
        Am, Bm = X5.build_AB(R, np.load(V.HERE / f"mode_basis_r{R}.npy"),
                             tb.detach().cpu().numpy().astype(np.float64).transpose(1, 2, 0),
                             ta.detach().cpu().numpy().astype(np.float64).transpose(1, 2, 0))
    return Am, Bm


def main(seed: int = V.SEED_DEFAULT, steps: int = 1500):
    t0 = time.time()
    fal = V.Falsifier(FALSIFIER)
    rows = []

    dev = V.DEVICE
    Am_tr, Bm_tr = build_operators("trained_AoA")
    Am_tr, Bm_tr = Am_tr.to(dev), Bm_tr.to(dev)
    par = X5.verify_against_matlab(Am_tr, Bm_tr, R,
                                   V.RESULTS_ROOT / "X3_memory_block" / "AB_export.mat")
    print(f"[R4] operator parity vs MATLAB: {par}")
    assert par["A_rel_err"] < 1e-3 and par["B_rel_err"] < 1e-3

    def add(**kw):
        rows.append(dict(experiment="R4", **kw))
        print(f"  {kw.get('model'):22s} M={kw.get('M')} lr={kw.get('lr')} "
              f"seed={kw.get('seed')}  acc={kw.get('accuracy'):.4f}")

    # ── 1. audit the `full` baseline: learning-rate sweep ───────────────
    print("[R4] step 1 -- learning-rate sweep for the `full` baseline")
    LRS = [1e-3, 3e-3, 1e-2]
    for lr in LRS:
        for sd in range(N_SEEDS):
            acc, joint, val = train_eval_val("full", R, 1, steps, seed + sd, lr, device=dev)
            add(model="full", M=0, lr=lr, seed=sd, accuracy=acc,
                paired_joint_accuracy=joint, best_val=val, stack="n/a",
                n_train=np.nan, phase="lr_sweep")

    df = pd.DataFrame(rows)
    best_lr = float(df[df.model == "full"].groupby("lr").accuracy.mean().idxmax())
    full_acc = V.mean_ci(df[(df.model == "full") & (df.lr == best_lr)].accuracy.values)
    print(f"[R4] best `full` lr={best_lr}, accuracy={full_acc[0]:.4f} "
          f"[{full_acc[1]:.4f}, {full_acc[2]:.4f}]")

    # ── 3. re-report the X5 sweep with CIs (also gives the optical arm) ──
    print("[R4] step 3 -- X5 sweep with CIs")
    for M, blk in GROUPING.items():
        G = X5.grouping_matrix(blk, device=dev)
        for mode in ("optical", "digital"):
            kw = dict(Am=Am_tr, Bm=Bm_tr, G=G) if mode == "optical" else {}
            for sd in range(N_SEEDS):
                acc, joint, val = train_eval_val(mode, R, M, steps, seed + sd,
                                                 3e-3, device=dev, **kw)
                add(model=mode, M=M, lr=3e-3, seed=sd, accuracy=acc,
                    paired_joint_accuracy=joint, best_val=val,
                    stack="trained_AoA", n_train=np.nan, phase="sweep")
    for sd in range(N_SEEDS):
        acc, joint, val = train_eval_val("none", R, 1, steps, seed + sd, 3e-3, device=dev)
        add(model="none", M=0, lr=3e-3, seed=sd, accuracy=acc,
            paired_joint_accuracy=joint, best_val=val, stack="n/a",
            n_train=np.nan, phase="sweep")

    # ── 4. R1-optimised stack at the hard point, M = 16 ─────────────────
    print("[R4] step 4 -- R1-optimised stack at M=16")
    Am_op, Bm_op = build_operators("optimised")
    Am_op, Bm_op = Am_op.to(dev), Bm_op.to(dev)
    G16 = X5.grouping_matrix(GROUPING[16], device=dev)
    for sd in range(N_SEEDS):
        acc, joint, val = train_eval_val("optical", R, 16, steps, seed + sd, 3e-3,
                                         device=dev, Am=Am_op, Bm=Bm_op, G=G16)
        add(model="optical_optimised_stack", M=16, lr=3e-3, seed=sd, accuracy=acc,
            paired_joint_accuracy=joint, best_val=val, stack="optimised",
            n_train=np.nan, phase="optimised_stack")

    df = pd.DataFrame(rows)
    opt64 = V.mean_ci(df[(df.model == "optical") & (df.M == 64)].accuracy.values)

    # ── falsifier: does tuned `full` catch the factored optical model? ──
    gap_survives = not V.ci_overlap(full_acc[1:], opt64[1:]) and full_acc[0] < opt64[0]
    fal.evaluate(
        triggered=not gap_survives,
        evidence=(f"tuned full = {full_acc[0]:.4f} [{full_acc[1]:.4f}, {full_acc[2]:.4f}] "
                  f"at lr={best_lr}; optical M=64 = {opt64[0]:.4f} "
                  f"[{opt64[1]:.4f}, {opt64[2]:.4f}]; CIs "
                  f"{'overlap' if V.ci_overlap(full_acc[1:], opt64[1:]) else 'separate'}"))

    # ── 2. regulariser probe, only if the gap survived ──────────────────
    if gap_survives:
        print("[R4] step 2 -- gap survived; probing the regulariser hypothesis")
        for n_tr in (256, 1024, 4096):
            for mode, kw in (("full", {}),
                             ("optical", dict(Am=Am_tr, Bm=Bm_tr,
                                              G=X5.grouping_matrix(GROUPING[64], device=dev)))):
                for sd in range(N_SEEDS):
                    M = 0 if mode == "full" else 64
                    acc, joint, val = train_eval_val(
                        mode, R, M if M else 1, steps, seed + sd,
                        best_lr if mode == "full" else 3e-3, n_train=n_tr,
                        device=dev, **kw)
                    add(model=mode, M=M, lr=best_lr if mode == "full" else 3e-3,
                        seed=sd, accuracy=acc, paired_joint_accuracy=joint,
                        best_val=val, stack="trained_AoA", n_train=n_tr,
                        phase="lowdata")
        df = pd.DataFrame(rows)
    else:
        print("[R4] step 2 SKIPPED -- the gap did not survive the audit, so there "
              "is no inductive-bias effect to explain.")

    out_dir = V.RESULTS_ROOT / "R4_x5_audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    agg = V.agg_seeds(df, ["model", "M", "lr", "n_train", "phase", "stack"],
                      ["accuracy", "paired_joint_accuracy"])
    agg.to_csv(out_dir / "data_aggregate.csv", index=False)
    print("\n", agg.round(4).to_string(index=False))

    # ── figures ─────────────────────────────────────────────────────────
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    for mode in ("optical", "digital"):
        s = df[(df.model == mode) & (df.phase == "sweep")]
        g = s.groupby("M").accuracy.agg(["mean"])
        lo = [V.mean_ci(s[s.M == m].accuracy.values)[1] for m in g.index]
        hi = [V.mean_ci(s[s.M == m].accuracy.values)[2] for m in g.index]
        ax.errorbar(g.index, g["mean"],
                    yerr=[g["mean"] - lo, np.array(hi) - g["mean"]],
                    marker="o", capsize=4, label=mode)
    ax.axhline(full_acc[0], color="k", ls="--",
               label=f"tuned full = {full_acc[0]:.3f}")
    ax.axhspan(full_acc[1], full_acc[2], color="k", alpha=.12)
    ax.axhline(0.125, color="r", ls="-.", label="chance")
    s = df[df.model == "optical_optimised_stack"]
    if len(s):
        m, lo, hi = V.mean_ci(s.accuracy.values)
        ax.errorbar([16], [m], yerr=[[m - lo], [hi - m]], marker="*", ms=16,
                    color="C3", capsize=4, label="optical, R1-optimised stack")
    ax.axvline(R * R, color="gray", ls=":", lw=1)
    ax.text(R * R, 0.3, "  $M=r^2$ (no compression)", rotation=90,
            fontsize=7, color="gray")
    ax.set_xscale("log"); ax.set_xlabel("M (addressable plane coefficients)")
    ax.set_ylabel("held-out accuracy"); ax.grid(alpha=.3); ax.legend(fontsize=8)
    ax.set_title("R4: X5 sweep with 95% CIs (5 seeds), audited `full` baseline")
    V.savefig(fig, out_dir, "audited_sweep")

    if gap_survives:
        fig, ax = plt.subplots(figsize=(7.2, 4.4))
        for mode in ("full", "optical"):
            s = df[(df.phase == "lowdata") & (df.model == mode)]
            g = s.groupby("n_train").accuracy.mean()
            ax.plot(g.index, g.values, "-o", label=mode)
        ax.set_xscale("log"); ax.set_xlabel("distinct training episodes")
        ax.set_ylabel("held-out accuracy"); ax.grid(alpha=.3); ax.legend()
        ax.set_title("R4: does the factorisation act as a regulariser?")
        V.savefig(fig, out_dir, "lowdata_regulariser")

    res = {"best_full_lr": best_lr,
           "full_tuned_mean": full_acc[0], "full_tuned_ci_lo": full_acc[1],
           "full_tuned_ci_hi": full_acc[2],
           "optical_M64_mean": opt64[0], "optical_M64_ci_lo": opt64[1],
           "optical_M64_ci_hi": opt64[2],
           "gap_survives_audit": bool(gap_survives)}
    for M in GROUPING:
        for mode in ("optical", "digital"):
            s = df[(df.model == mode) & (df.M == M) & (df.phase == "sweep")]
            if len(s):
                m, lo, hi = V.mean_ci(s.accuracy.values)
                res[f"{mode}_M{M}_mean"] = m
                res[f"{mode}_M{M}_ci_lo"] = lo
                res[f"{mode}_M{M}_ci_hi"] = hi
    s = df[df.model == "optical_optimised_stack"]
    if len(s):
        m, lo, hi = V.mean_ci(s.accuracy.values)
        res["optical_M16_optimised_stack_mean"] = m
        res["optical_M16_optimised_stack_ci_lo"] = lo
        res["optical_M16_optimised_stack_ci_hi"] = hi
        b = V.mean_ci(df[(df.model == "optical") & (df.M == 16) &
                         (df.phase == "sweep")].accuracy.values)
        res["optical_M16_baseline_stack_mean"] = b[0]
        res["optimised_stack_improves_M16"] = bool(m > b[0])

    summary = dict(
        experiment="R4_x5_audit", status="ran",
        falsifier=fal.text, falsifier_triggered=fal.triggered,
        falsifier_evidence=fal.evidence,
        config=dict(r=R, M_grouping=GROUPING, n_seeds=N_SEEDS, steps=steps,
                    lr_sweep=LRS, early_stopping="val 2048 episodes, patience 5 x 100 steps",
                    seed=seed, device=V.DEVICE, headline_M=64,
                    headline_rationale="M=64 is 4x compression at r=16; M=256 IS r^2, "
                                       "i.e. no compression, so it understates the result"),
        results=res,
        units={"accuracy": "fraction correct",
               "paired_joint_accuracy": "fraction correct on BOTH"},
        runtime_s=time.time() - t0,
        notes=(
            "The `full` baseline is now tuned: learning rate swept over "
            f"{LRS}, early stopping on a held-out validation split, same step "
            "budget, 5 seeds. Round 1 quoted a single un-tuned run. "
            "Step 2 (the regulariser probe) runs ONLY if the gap survives the "
            "audit -- explaining an artefact would be worse than not explaining "
            "it. "
            "The M=16 comparison against the R1-optimised stack tests whether "
            "better dictionary conditioning buys accuracy at the compressed end, "
            "which is where round 1's optical arm was weakest (0.849)."),
    )
    V.write_outputs("R4_x5_audit", summary, df, None)
    print(f"[R4] done in {time.time()-t0:.1f} s")
    return df


if __name__ == "__main__":
    main()
