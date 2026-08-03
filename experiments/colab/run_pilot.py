#!/usr/bin/env python
"""Stage -1: digital surrogate ladder for trained attention heads.

    python run_pilot.py --smoke                  # L1, ~2 min
    python run_pilot.py --profile local          # L1..L5, <= 30 min
    python run_pilot.py --profile colab          # the full grid
    python run_pilot.py --profile local --stage L3 L5

The profile changes the grid, never the method. Any run that would breach the
local budget refuses to start and prints the Colab command instead.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np                       # noqa: E402

from s1lib import config as cfg          # noqa: E402
from s1lib import contract, extract, prereg, progress as prog, runner  # noqa: E402
from s1lib import students as st         # noqa: E402
from s1lib import teachers as tch        # noqa: E402

STAGES = {
    "L1": ("smoke: 200 sentences, R in {4,16}, 1 seed, 1 teacher", 120.0),
    # 2400s, up from the brief's 480s. NOT a number inflated to silence a
    # guard -- the stage legitimately outgrew the estimate. The brief costed a
    # single-regime L2 with one ridge value chosen per rung. It now runs two
    # data regimes (centered + mean-shifted) and selects ridge per complexity
    # AND per block, which is n_blocks x len(grid) refits per cell instead of
    # one per rung. Measured end to end on a 20-core machine: 2138.7s.
    "L2": ("synthetic known-answer validation, centered + mean-shifted regimes", 2400.0),
    "L2S": ("starvation sweep: S4 advantage vs capacity fraction", 2400.0),
    "L3": ("BERT-tiny extraction, 10k sentences, layer 1 + reconstruction assert", 180.0),
    # 300s, measured 150s. The brief costed S0+S1 alone; guard 3 adds an
    # SGD cross-check over a learning-rate grid on 262k parameters.
    "L4": ("S0/S1 closed form + guard-3 SGD cross-check", 300.0),
    # 360s was set when L5 meant a single R=64 point. It now sweeps ranks
    # ascending (4, 16, 64) across two teachers, and its cost is dominated by
    # hardware that varies by two orders of magnitude: at R=64 one S4 cell is
    # ~6 min on an A100 and ~5 h on a CPU. 2400s keeps the 2x guard meaningful
    # on the A100 path it is meant for, without turning a completed run into a
    # spurious BudgetExceeded traceback after every fit has already landed.
    "L5": ("ladder slice: T1+T3, ranks ascending, all four rungs, 1 seed, ALS",
           2400.0),
}

IMPLEMENTED = {"L1", "L2", "L2S", "L3", "L4", "L5"}


# ---------------------------------------------------------------------------
# L1 -- smoke
# ---------------------------------------------------------------------------


def stage_L1(args, outroot: Path) -> dict:
    """End-to-end plumbing check on the real model, at 200 sentences.

    This is not a result. Every row is stamped status="smoke" and the rank grid
    and ALS budget are cut down to fit 2 minutes. Its job is to prove the path
    from sentences to a fitted ladder runs at all.
    """
    profile = cfg.SMOKE
    fit_cfg = cfg.SMOKE_FIT
    model_key = args.model or profile.models[0]
    cfg.check_local_allows(profile, model_key)

    layer = args.layer if args.layer is not None else profile.layers[0]
    head = args.head if args.head is not None else profile.heads[0]
    outdir = outroot / "L1_smoke"

    print(f"  model={model_key} layer={layer} head={head} "
          f"n_sentences={profile.n_sentences} max_len={profile.max_len}")

    data = extract.extract(model_key, layer, head, profile.n_sentences,
                           profile.max_len, dtype=profile.cache_dtype,
                           cache_dir=args.cache_dir, force=args.force_extract)
    meta = data["meta"]
    print(f"    reconstruction: max|ours-model| = "
          f"{meta['reconstruction']['max_abs_attn_err']:.3e} "
          f"(tol {meta['reconstruction']['tol']:.0e}) PASS")
    print(f"    padding fraction {meta['padding_fraction']:.3f}, "
          f"mean real tokens {meta['mean_real_tokens']:.1f}")
    print(f"    split sizes: " + ", ".join(
        f"{k}={len(v)}" for k, v in data["splits"].items()))

    views = runner.views_by_split(data["H"], data["mask"], data["t_idx"],
                                  data["Y"][profile.teachers[0]], data["splits"])

    base_row = {"model": model_key, "layer": layer, "head": head,
                "is_positive_control": layer == 0,
                "profile": "smoke", "stage": "L1"}
    ckpt = contract.Checkpoint(outdir / "checkpoint.jsonl", enabled=args.resume)

    rows, ridge_trace = runner.run_ladder(
        views=views,
        teachers_Y={t: data["Y"][t] for t in profile.teachers},
        base_row=base_row, students=profile.students, ranks=profile.ranks,
        seeds=profile.seeds, fit_cfg=fit_cfg, checkpoint=ckpt, status="smoke",
        pca_k_grid=profile.pca_k_grid)

    summary = {
        "status": "ran",
        "purpose": ("Plumbing check only. Rows are stamped status='smoke', use a "
                    "cut-down ALS/ridge budget and 200 sentences, and must not be "
                    "quoted as results."),
        "extraction": meta,
        "config": cfg.config_digest(profile, fit_cfg),
        "guards": {
            "identical_budget_per_rung": True,
            "fit_config_shared_object": True,
            "ridge_selected_on_validation": True,
            "ridge_reference_rank": fit_cfg.ridge_reference_rank,
            "ridge_grid": list(fit_cfg.ridge_grid),
            "students_see_H_only": True,
            "mask_shared_teacher_and_student": True,
            "s1_closed_form_vs_sgd": {"status": "not_run",
                                      "not_run_reason": "guard 3 lands in L4"},
            "parameter_matched_s3": {"status": "not_run",
                                     "not_run_reason": "guard 4 is a colab-tier arm"},
            "n_seeds": len(profile.seeds),
            "seeds_ci": {"status": "not_run",
                         "not_run_reason": "guard 5 needs >=5 seeds; smoke runs 1"},
            "controls": {"status": "not_run",
                         "not_run_reason": "guard 6 is a colab-tier arm"},
        },
        "headline_S4_minus_S3": runner.headline_gap(rows),
    }
    contract.write_outputs(outdir, "stage_minus1_L1_smoke", rows, summary,
                           extra_frames={"ridge_selection": ridge_trace})
    return {"rows": len(rows), "outdir": str(outdir)}


# ---------------------------------------------------------------------------
# L2 -- synthetic known-answer validation (Part 4). Run this FIRST.
# ---------------------------------------------------------------------------


def _synthetic_views(cfgs: dict, rng, manifold_k=None, mean_shift=0.0,
                     with_bias=False, anisotropy=1.0):
    """Synthetic states + a head, split 70/15/15."""
    d, L, N = cfgs["d"], cfgs["L"], cfgs["N"]
    n_real = rng.integers(cfgs["min_real_tokens"], L + 1, size=N)
    H, mask = tch.synthetic_states(N, L, d, rng, manifold_k=manifold_k,
                                   n_real=n_real, mean_shift=mean_shift,
                                   anisotropy=anisotropy)
    t_idx = np.zeros(N, dtype=np.int64)
    head = tch.Head.synthetic(d, cfgs["d_head"], rng, with_bias=with_bias)

    Y = tch.teacher_outputs(H, mask, t_idx, head, causal=False)
    idx = rng.permutation(N)
    a, b = int(0.70 * N), int(0.85 * N)
    splits = {"train": idx[:a], "val": idx[a:b], "test": idx[b:]}
    return H, mask, t_idx, Y, splits, head


def stage_L2(args, outroot: Path) -> dict:
    """Synthetic known-answer validation, in two data regimes.

    `centered` -- i.i.d. N(0, I) states, bias-free head. Teacher T1 is then
    exactly cubic and S4's trilinear term is literally its functional form. The
    pre-registered expectations (s1lib/prereg.py) are statements about THIS
    regime and are gated on: if they fail, the harness is broken, not the
    science. Note what it can and cannot show -- a purely odd teacher against
    even quadratics under a symmetric measure is a parity identity, so the
    quadratic rungs' failure here is true by construction.

    `shifted` -- non-zero state mean, anisotropic covariance, head biases
    carried. This breaks the parity symmetry, so how much of the cubic the
    quadratic rungs recover becomes an empirical quantity. Reported as a
    measurement, not gated on. It is also the regime that resembles real
    post-LayerNorm hidden states, so it is the calibrated prior for reading the
    real-data gap.
    """
    S = cfg.SYNTHETIC_COLAB if args.profile == "colab" else cfg.SYNTHETIC
    fit_cfg = cfg.L2_FIT
    outdir = outroot / "L2_synthetic"
    rng = np.random.default_rng(S["seed"])

    exact_R = st.s4_exact_rank(S["d_head"])
    print(f"  d={S['d']} d_head={S['d_head']} L={S['L']} N={S['N']}")
    print(f"  S4 represents T1 exactly at R = rank(A)*d_head = {exact_R}"
          f"  (swept ranks reach {max(S['ranks'])})")

    # Everything that would invalidate a resumed row: the synthetic dimensions
    # and the fitting budget. A d_head change is exactly the case that silently
    # corrupted a run before this existed.
    fp = contract.config_fingerprint(synthetic=S, fit=fit_cfg.digest())
    ckpt = contract.Checkpoint(outdir / "checkpoint.jsonl", enabled=args.resume,
                               config_fp=fp)
    students = ["S0", "S1", "S2", "S3", "S4"]
    tracker = prog.Progress(outdir, run_label=f"L2 synthetic ({args.profile})")

    # Two data regimes. `centered` is the identity check: with mu = 0 and a
    # bias-free head the teacher is purely odd and quadratics are even, so their
    # failure is a symmetry theorem and the run only validates the harness.
    # `shifted` breaks that symmetry -- non-zero state mean, anisotropic
    # covariance, head biases carried -- which is the realistic regime (real
    # post-LayerNorm states are anisotropic with a large mean component) and the
    # one that turns E2 into an actual measurement and gives a calibrated prior
    # for reading the real-data gap.
    ARMS = {
        "centered": dict(mean_shift=0.0, with_bias=False, anisotropy=1.0),
        "shifted": dict(mean_shift=3.0, with_bias=True, anisotropy=10.0),
    }
    # Locally, only `centered` -- it is the gated one, and per-complexity
    # per-block ridge selection made the stage far more expensive than the
    # brief's 8-minute estimate (selection is now n_blocks * len(grid) refits
    # per complexity, not one per rung). Running both arms breaches the 30 min
    # laptop budget, so the shifted arm is a Colab-tier measurement. Override
    # with --arms.
    default_arms = ("centered", "shifted") if args.profile == "colab" else ("centered",)
    keep = args.arms or default_arms
    ARMS = {k: v for k, v in ARMS.items() if k in keep}

    rows, ridge_trace, per_arm, views_c = [], [], {}, None
    for arm, kw in ARMS.items():
        arng = np.random.default_rng(S["seed"] + (0 if arm == "centered" else 101))
        H, mask, t_idx, Y, splits, head = _synthetic_views(S, arng, **kw)
        print(f"\n  [{arm}] mean_shift={kw['mean_shift']} "
              f"anisotropy={kw['anisotropy']} head_bias={head.has_bias} "
              f"rank(A)={head.rank_A()}")
        print(f"  [{arm}] split: " +
              ", ".join(f"{k}={len(v)}" for k, v in splits.items()))

        v = runner.views_by_split(H, mask, t_idx, Y["T1"], splits)
        if arm == "centered":
            views_c = v
        base_row = {"model": "synthetic", "layer": -1, "head": 0,
                    "is_positive_control": False, "profile": args.profile,
                    "stage": "L2", "manifold_k": None, "regime": arm,
                    "mean_shift": kw["mean_shift"], "anisotropy": kw["anisotropy"],
                    "head_has_bias": head.has_bias}
        tracker.set_stage(
            f"L2:{arm}",
            total=sum(runner.count_cells(students, S["ranks"], (0,),
                                         S["pca_k_grid"], {"T1": None})
                      for _ in ARMS))
        r, tr = runner.run_ladder(
            views=v, teachers_Y={"T1": Y["T1"]}, base_row=base_row,
            students=students, ranks=S["ranks"], seeds=(0,), fit_cfg=fit_cfg,
            checkpoint=ckpt, pca_k_grid=S["pca_k_grid"], arm=arm,
            progress=tracker)
        rows.extend(r)
        ridge_trace.extend(tr)
        per_arm[arm] = r

    # The pre-registered expectations are statements about the centered regime;
    # the shifted arm is reported as a measurement, not gated on.
    rows = runner.add_residual_fractions(rows)
    checks = _check_synthetic(per_arm.get("centered", rows), exact_R, S,
                              fit_cfg, views_c or v)
    checks_shifted = _summarise_arm(per_arm.get("shifted", []))

    summary = {
        "status": "ran",
        "purpose": ("Known-answer validation of the ladder on a synthetic bias-free head "
                    "with i.i.d. Gaussian states. Not a claim about real attention."),
        "config": {"synthetic": S, "fit": fit_cfg.digest(),
                   "s4_exact_rank_for_T1": exact_R,
                   "head_bias_free": not head.has_bias, "rank_A": head.rank_A()},
        "preregistration": prereg.block(),
        "prereg_outcomes": checks,
        "shifted_regime": checks_shifted,
        "headline_S4_minus_S3": runner.headline_gap(rows),
        "guards": {
            "identical_budget_per_rung": True,
            "fit_config_shared_object": True,
            "ridge_selected_on_validation": True,
            "students_see_H_only": True,
            "mask_shared_teacher_and_student": True,
            "ladder_is_nested": True,
            "s2_is_closed_form_pca_quadratic": True,
        },
    }
    summary["progress"] = tracker.snapshot()
    contract.write_outputs(outdir, "stage_minus1_L2_synthetic", rows, summary,
                           extra_frames={"ridge_selection": ridge_trace})

    print("\n  pre-registered expectations:")
    for k, v in checks.items():
        print(f"    {v['verdict']:<6s} {k}: {v['detail']}")
    if any(v["verdict"] == "FAIL" for v in checks.values()):
        raise SystemExit(
            "\n  L2 FAILED a pre-registered expectation. The work order says do not "
            "proceed until the synthetic validation passes. Stopping.\n")
    return {"rows": len(rows), "outdir": str(outdir)}


def _summarise_arm(rows) -> dict:
    """Best VNME per rung in a regime, plus the quadratic-vs-trilinear gap.

    Reported, not gated. In the shifted regime the parity identity no longer
    holds, so how much of the cubic the quadratic rungs recover is an empirical
    quantity -- and it is the calibrated prior for reading the real-data gap.
    """
    if not rows:
        return {"status": "not_run", "not_run_reason": "shifted arm not requested"}
    import pandas as pd

    df = pd.DataFrame(rows)
    best = {s: float(g["vnme"].min()) for s, g in df.groupby("student")}
    out = {"best_vnme_by_rung": best,
           "n_hit_cap": int(df.get("als_hit_cap", pd.Series(dtype=bool)).sum()),
           "n_ridge_at_grid_edge": int(
               df.get("ridge_at_grid_edge", pd.Series(dtype=bool)).sum())}
    if "S3" in best and "S4" in best:
        out["gap_S3_minus_S4"] = best["S3"] - best["S4"]
        out["ratio_S3_over_S4"] = (best["S3"] / best["S4"]
                                   if best["S4"] > 0 else float("inf"))
    if "S1" in best and "S3" in best:
        # How much of the cubic the quadratic class recovers *beyond* affine.
        out["quadratic_gain_over_affine"] = best["S1"] - best["S3"]
    return out


def _check_synthetic(rows, exact_R, S, fit_cfg, views) -> dict:
    """Evaluate the Part 4 expectations against what actually happened.

    E1/E2/E4 are evaluated on the CENTERED arm only, and that is not a
    convenience -- it is what the expectations are statements about. All three
    rest on the parity argument: under a symmetric measure an even function
    class is orthogonal to an odd teacher, so the quadratic rungs can add
    exactly nothing over affine. The shifted arm deliberately breaks that
    symmetry (that is its whole purpose), and there S2 and S3 beat S1 by design
    -- 0.2525 and 0.1237 against 0.3091. Pooling the arms and taking a min made
    E2 read the shifted arm's intended behaviour as a failure of the centered
    arm's prediction. The shifted numbers are still reported below, as context
    rather than as a test.
    """
    import pandas as pd

    df_all = pd.DataFrame(rows)
    df = df_all[df_all["arm"] == "centered"] if "arm" in df_all else df_all
    if not len(df):                      # single-arm run: fall back, don't crash
        df = df_all
    out = {"_evaluated_on_arm": "centered",
           "_arm_note": ("parity holds only under the symmetric measure; the "
                         "shifted arm is reported as context, not tested")}

    def best(student, frame=None):
        f = df if frame is None else frame
        g = f[f["student"] == student]
        return float(g["vnme"].min()) if len(g) else float("nan")

    # E1 -- S4 near machine precision at or above the exact rank.
    g4 = df[(df["student"] == "S4") & (df["complexity"] >= exact_R)]
    v4 = float(g4["vnme"].min()) if len(g4) else float("nan")
    thr = prereg.SYNTHETIC_EXPECTATIONS["E1_S4_near_machine_precision"]["threshold_vnme"]
    out["E1_S4_near_machine_precision"] = {
        "verdict": "PASS" if v4 <= thr else "FAIL",
        "value": v4, "threshold": thr,
        "detail": f"best S4 VNME at R>={exact_R} is {v4:.3e} (need <= {thr:.0e})",
    }

    # E2 -- EQUALITY with the affine rung, not a plateau band (revision #8).
    spec = prereg.SYNTHETIC_EXPECTATIONS["E2_quadratic_rungs_equal_affine"]
    rtol = spec["rel_tol"]
    v1, v2, v3 = best("S1"), best("S2"), best("S3")
    d2 = abs(v2 - v1) / v1 if v1 else np.inf
    d3 = abs(v3 - v1) / v1 if v1 else np.inf
    ok2 = (d2 <= rtol) and (d3 <= rtol)
    out["E2_quadratic_rungs_equal_affine"] = {
        "verdict": "PASS" if ok2 else "FAIL",
        "s1_vnme": v1, "s2_vnme": v2, "s3_vnme": v3,
        "s2_rel_dev": d2, "s3_rel_dev": d3, "rel_tol": rtol,
        "detail": (f"S1 {v1:.7f}; S2 {v2:.7f} (dev {d2:.2e}); "
                   f"S3 {v3:.7f} (dev {d3:.2e}); need <= {rtol:.0e} -- by parity "
                   f"an even function class can add exactly nothing to an odd "
                   f"teacher, so equality with S1 IS the known answer"),
        "caveat": spec["caveat"],
    }

    # The shifted arm, recorded so the contrast is visible rather than implied.
    sh = df_all[df_all["arm"] == "shifted"] if "arm" in df_all else df_all.iloc[:0]
    if len(sh):
        s1s, s2s, s3s = (best("S1", sh), best("S2", sh), best("S3", sh))
        out["E2_context_shifted_arm"] = {
            "verdict": "NOT_A_TEST",
            "s1_vnme": s1s, "s2_vnme": s2s, "s3_vnme": s3s,
            "detail": (f"shifted S1 {s1s:.7f}; S2 {s2s:.7f}; S3 {s3s:.7f} -- the "
                       f"quadratic rungs beat affine here BECAUSE the mean shift "
                       f"breaks the symmetry that makes parity bite. This is the "
                       f"expected behaviour of the shifted arm, not a failure of E2."),
        }

    # E3 -- PCA-quadratic recovers an exactly representable quadratic target.
    out["E3_pca_quadratic_recovers_representable"] = _check_pca_recovery(
        views, S, fit_cfg)

    # E4 -- the rank threshold is sharp.
    below = df[(df["student"] == "S4") & (df["complexity"] < exact_R)]
    v_below = float(below["vnme"].min()) if len(below) else float("nan")
    sharp = np.isfinite(v_below) and np.isfinite(v4) and v_below > 1e3 * max(v4, 1e-300)
    out["E4_rank_threshold_is_sharp"] = {
        "verdict": "PASS" if sharp else "FAIL",
        "best_below": v_below, "best_at_or_above": v4,
        "detail": (f"best S4 VNME below R={exact_R} is {v_below:.3e} vs "
                   f"{v4:.3e} at or above (need >=1000x separation)"),
    }
    return out


def _check_pca_recovery(views, S, fit_cfg) -> dict:
    """E3: a quadratic target that IS representable must be recovered once K >= true dim.

    The states here are deliberately NOT the isotropic ones the rest of L2 uses.
    On i.i.d. Gaussian H the covariance of X is essentially flat -- the top six
    singular values sit within 2% of each other -- so "the top-K principal
    subspace" is not identifiable at all: two randomized SVDs of the *same*
    matrix return subspaces overlapping by 0.02 (min principal cosine). A target
    built in one such subspace is simply not representable in another, and an
    earlier version of this check failed for exactly that reason. That was a
    flaw in the check, not in S2.

    So E3 uses manifold states, H = G R with G k-dimensional. Then vec(H) lies
    exactly in a (k * L)-dimensional subspace and every remaining direction has
    *zero* variance, which makes the support unambiguous and makes "K >= the
    true dimension" a well-posed condition. Any quadratic form in X is then
    representable once K >= k * L, and must not be before.
    """
    from s1lib.metrics import evaluate

    rng = np.random.default_rng(S["seed"] + 1)
    d, L, N = S["d"], S["L"], S["N"]
    k = 2
    true_dim = k * L                       # dimension of the support of vec(H)

    n_real = np.full(N, L)                 # no masking: keep the support exact
    H, mask = tch.synthetic_states(N, L, d, rng, manifold_k=k, n_real=n_real)
    t_idx = np.zeros(N, dtype=np.int64)

    D = 3
    X = H.reshape(N, -1)
    Q = rng.standard_normal((D, X.shape[1], X.shape[1])) / X.shape[1]
    Q = Q + np.transpose(Q, (0, 2, 1))
    Y = np.einsum("np,cpq,nq->nc", X, Q, X)

    idx = rng.permutation(N)
    a, b = int(0.70 * N), int(0.85 * N)
    sp = {"train": idx[:a], "val": idx[a:b], "test": idx[b:]}
    tv = runner.views_by_split(H, mask, t_idx, Y, sp)

    res = {}
    for K in (true_dim // 2, true_dim, 2 * true_dim):
        model, _ = st.fit("S2", K, tv["train"], seed=0, lam=1e-10, fit_cfg=fit_cfg)
        m = evaluate(tv["test"].Y, model.predict(tv["test"]),
                     tv["train"].Y.mean(axis=0))
        res[f"K={K}"] = m["vnme"]

    thr = prereg.SYNTHETIC_EXPECTATIONS[
        "E3_pca_quadratic_recovers_representable"]["threshold_vnme"]
    ok = (res[f"K={true_dim}"] <= thr and res[f"K={2 * true_dim}"] <= thr
          and res[f"K={true_dim // 2}"] > thr)
    return {
        "verdict": "PASS" if ok else "FAIL",
        "manifold_k": k, "true_subspace_dim": true_dim,
        "vnme_by_K": res, "threshold": thr,
        "detail": (f"manifold k={k}, so vec(H) support is k*L={true_dim}; VNME " +
                   ", ".join(f"{kk}:{vv:.2e}" for kk, vv in res.items()) +
                   f" (need <= {thr:.0e} once K>={true_dim}, and worse below it)"),
    }


# ---------------------------------------------------------------------------
# L2S -- the starvation sweep. What the trilinear term buys when STARVED.
# ---------------------------------------------------------------------------


def stage_L2S(args, outroot: Path) -> dict:
    """How the S4 advantage decays as capacity falls below the exact rank.

    Why this exists. L2's headline -- S4 34x better than S3 in the shifted
    regime -- was measured with S4 at R = rank(A)*d_head, i.e. FULL capacity,
    enough rank to represent the teacher exactly. Real data is nowhere near
    that: on BERT-tiny the exact rank is 4096 and the sweep tops out at 64, so
    S4 runs at 1/64 of what it needs. "How much better with everything" and
    "how much better when starved" are different questions, and only the second
    is being asked.

    This sweep answers the second, cheaply, BEFORE the real number exists.
    d_head = 8 makes the exact rank 64, so R = 1 is 1/64 of it -- exactly the
    capacity fraction real BERT-tiny operates at. The starved end is therefore
    a like-for-like proxy, and the curve through it says what to expect.

    Shifted regime only: under parity S3 is pinned at the affine base and the
    "advantage" is a symmetry artefact rather than a capacity effect.
    """
    S = cfg.SYNTHETIC_STARVED
    fit_cfg = cfg.L2_FIT
    outdir = outroot / "L2S_starvation"
    exact_R = st.s4_exact_rank(S["d_head"])

    print(f"  d={S['d']} d_head={S['d_head']} L={S['L']} N={S['N']}")
    print(f"  exact rank = rank(A)*d_head = {exact_R}")
    print("  capacity fractions swept: " + ", ".join(
        f"R={r} ({cfg.capacity_fraction(r, exact_R):.1%})" for r in S["ranks"]))
    print(f"  real BERT-tiny runs at 64/4096 = {64/4096:.2%} -- the R=1 point")

    rng = np.random.default_rng(S["seed"] + 101)
    H, mask, t_idx, Y, splits, head = _synthetic_views(
        S, rng, mean_shift=3.0, with_bias=True, anisotropy=10.0)
    print(f"  head bias={head.has_bias} rank(A)={head.rank_A()}")

    v = runner.views_by_split(H, mask, t_idx, Y["T1"], splits)
    base_row = {"model": "synthetic_starved", "layer": -1, "head": 0,
                "is_positive_control": False, "profile": args.profile,
                "stage": "L2S", "regime": "shifted",
                "s4_exact_rank_for_T1": exact_R}
    fp = contract.config_fingerprint(synthetic=S, fit=fit_cfg.digest(),
                                     regime="shifted")
    ckpt = contract.Checkpoint(outdir / "checkpoint.jsonl",
                               enabled=args.resume, config_fp=fp)
    tracker = prog.Progress(outdir, run_label="L2S starvation sweep")
    students = ["S0", "S1", "S3", "S4"]
    tracker.set_stage("L2S", total=runner.count_cells(
        students, S["ranks"], (0,), S["pca_k_grid"], {"T1": None}))

    rows, ridge_trace = runner.run_ladder(
        views=v, teachers_Y={"T1": Y["T1"]}, base_row=base_row,
        students=students, ranks=S["ranks"], seeds=(0,), fit_cfg=fit_cfg,
        checkpoint=ckpt, pca_k_grid=S["pca_k_grid"], arm="shifted",
        progress=tracker)

    rows = runner.add_residual_fractions(rows)
    for r in rows:
        r["capacity_fraction"] = cfg.capacity_fraction(
            r.get("complexity") or 0, exact_R)

    curve = runner.headline_gap(rows)
    summary = {
        "status": "ran",
        "purpose": ("How the S4 advantage decays with capacity. Calibrates what "
                    "to expect from L5, where S4 runs at 1.6% of the rank it "
                    "would need."),
        "exact_rank": exact_R,
        "real_data_capacity_fraction": 64 / 4096,
        "advantage_vs_capacity": curve,
        "config": {"synthetic": S, "fit": fit_cfg.digest(), "regime": "shifted"},
        "preregistration": prereg.block(),
        "progress": tracker.snapshot(),
    }
    contract.write_outputs(outdir, "stage_minus1_L2S_starvation", rows, summary,
                           extra_frames={"ridge_selection": ridge_trace})

    print()
    print("  " + "=" * 68)
    print("  ADVANTAGE vs CAPACITY  (shifted regime)")
    print("  " + "=" * 68)
    print(f"    {'R':>4s} {'capacity':>9s} {'S3':>10s} {'S4':>10s} "
          f"{'ratio':>8s} {'tri share of affine resid':>26s}")
    for k, e in sorted((curve.items() if "status" not in curve else []),
                       key=lambda kv: kv[1].get("s3_vnme_mean", 0), reverse=True):
        R = int(k.split("_R")[-1])
        print(f"    {R:>4d} {cfg.capacity_fraction(R, exact_R):>8.1%} "
              f"{e['s3_vnme_mean']:>10.5f} {e['s4_vnme_mean']:>10.5f} "
              f"{e['ratio_s3_over_s4']:>7.2f}x "
              f"{e['trilinear_share_of_affine_residual']:>25.1%}")
    return {"rows": len(rows), "outdir": str(outdir)}


# ---------------------------------------------------------------------------
# L3 -- BERT-tiny extraction, with the reconstruction assertion
# ---------------------------------------------------------------------------


def stage_L3(args, outroot: Path) -> dict:
    """Extract layer inputs and all four teachers for BERT-tiny, and cache them.

    Both layers are extracted, but they are NOT equivalent evidence:

      layer 1  -- the result. hidden_states[1] into encoder.layer[1].
      layer 0  -- a POSITIVE CONTROL, not a result. At layer 0 the hidden state
                  is embedding+position(+segment) then LayerNorm, so at a fixed
                  position h_j lives on a finite set of size |V| and h (x) h is
                  exactly linear in a one-hot code. Success there is guaranteed
                  by construction and says nothing about the manifold
                  hypothesis. It only proves the harness works.

    Every row carries `is_positive_control` so the distinction survives into
    the CSV rather than living in prose.

    Nothing is fitted here. The stage exists to (a) verify the teachers against
    the model's own attention and (b) write the .npz cache that every later
    grid reads, so extraction is paid once.
    """
    profile = cfg.profile_for(args.profile)
    model_key = args.model or "bert-tiny"
    cfg.check_local_allows(profile, model_key)
    layers = (args.layer,) if args.layer is not None else profile.layers
    head = args.head if args.head is not None else profile.heads[0]
    outdir = outroot / "L3_extraction"

    spec = cfg.MODELS[model_key]
    print(f"  model={model_key} layers={layers} head={head} "
          f"n_sentences={profile.n_sentences} max_len={profile.max_len}")
    print(f"  d_model={spec['d_model']} d_head={spec['d_head']} "
          f"causal={spec['causal']} query={spec['query_position']}")

    rows, metas = [], {}
    for layer in layers:
        tag = "positive control" if layer == 0 else "RESULT"
        print(f"\n  --- layer {layer}  [{tag}] ---")
        data = extract.extract(model_key, layer, head, profile.n_sentences,
                               profile.max_len, dtype=profile.cache_dtype,
                               cache_dir=args.cache_dir, force=args.force_extract)
        m = data["meta"]
        metas[layer] = m
        rec = m["reconstruction"]
        print(f"    reconstruction max|ours-model| = {rec['max_abs_attn_err']:.3e} "
              f"(tol {rec['tol']:.0e})  PASS")
        print(f"    rank(A)={m['rank_A']}  ->  S4 represents T1 exactly at "
              f"R={m['s4_exact_rank_for_T1']}")
        print(f"    padding {m['padding_fraction']:.3f}, mean real tokens "
              f"{m['mean_real_tokens']:.1f}, corpus {m['corpus']['n_kept']} kept "
              f"({m['corpus']['n_dropped_near_duplicate']} near-dups dropped)")
        print(f"    splits: " + ", ".join(f"{k}={len(v)}"
                                          for k, v in data["splits"].items()))

        for t, Y in data["Y"].items():
            Y = np.asarray(Y, dtype=np.float64)
            rows.append({
                "model": model_key, "layer": layer, "head": head,
                "is_positive_control": layer == 0,
                "layer_role": tag, "teacher": t,
                "n_sentences": m["n_sentences"], "max_len": m["max_len"],
                "d_model": m["d_model"], "d_head": m["d_head"],
                "rank_A": m["rank_A"],
                "s4_exact_rank_for_T1": m["s4_exact_rank_for_T1"],
                "head_has_bias": m["head_has_bias"],
                "layer_input_definition": m["layer_input_definition"],
                "reconstruction_max_abs_err": rec["max_abs_attn_err"],
                "reconstruction_tol": rec["tol"],
                "padding_fraction": m["padding_fraction"],
                "mean_real_tokens": m["mean_real_tokens"],
                "n_train": len(data["splits"]["train"]),
                "n_val": len(data["splits"]["val"]),
                "n_test": len(data["splits"]["test"]),
                # Target scale, so a later NMSE/VNME can be sanity-checked
                # against the thing it normalises by.
                "target_rms": float(np.sqrt((Y ** 2).mean())),
                "target_var_about_mean": float(((Y - Y.mean(0)) ** 2).mean()),
                "cache_path": data["path"],
                "status": "ran",
            })

    summary = {
        "status": "ran",
        "purpose": ("Extraction and teacher verification only -- nothing is fitted. "
                    "Writes the .npz cache every later grid reads."),
        "layers": {str(k): v for k, v in metas.items()},
        "layer_0_is_a_positive_control": prereg.CAVEATS[
            "layer_0_is_a_positive_control"],
        "config": {"profile": profile.name, "model": model_key,
                   "n_sentences": profile.n_sentences,
                   "max_len": profile.max_len, "cache_dtype": profile.cache_dtype},
        "preregistration": prereg.block(),
        "guards": {
            "teacher_verified_against_model_attentions": True,
            "students_see_H_only": True,
            "mask_shared_teacher_and_student": True,
            "split_by_sentence_before_tokenisation": True,
            "near_duplicates_filtered_before_splitting": True,
        },
    }
    contract.write_outputs(outdir, "stage_minus1_L3_extraction", rows, summary)
    return {"rows": len(rows), "outdir": str(outdir)}


# ---------------------------------------------------------------------------
# L4 -- S0 and S1 in closed form, plus guard 3's SGD cross-check
# ---------------------------------------------------------------------------


def _sgd_linear(Xtr, Ytr, Xva, Yva, lr, epochs=60, batch=256, patience=8,
                seed=0):
    """Adam on yhat = A X + b. Deliberately a plain, ordinary training loop.

    Guard 3 exists to catch a broken optimiser, so this must be the same kind
    of loop the rest of the field would write -- if it disagrees with the exact
    ridge solution, the loop is what is wrong, and that is the finding.
    """
    rng = np.random.default_rng(seed)
    n, p = Xtr.shape
    D = Ytr.shape[1]
    A = np.zeros((D, p))
    b = Ytr.mean(axis=0).copy()
    mA = np.zeros_like(A); vA = np.zeros_like(A)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    b1, b2, eps, t = 0.9, 0.999, 1e-8, 0
    best, best_state, bad = np.inf, (A.copy(), b.copy()), 0

    for _ in range(epochs):
        for idx in np.array_split(rng.permutation(n), max(1, n // batch)):
            xb, yb = Xtr[idx], Ytr[idx]
            r = xb @ A.T + b - yb                       # (B, D)
            gA = (r.T @ xb) * (2.0 / len(idx))
            gb = r.mean(axis=0) * 2.0
            t += 1
            for g, m, v, w in ((gA, mA, vA, A), (gb, mb, vb, b)):
                m *= b1; m += (1 - b1) * g
                v *= b2; v += (1 - b2) * g * g
                w -= lr * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps)
        vl = float(np.mean((Xva @ A.T + b - Yva) ** 2))
        if vl < best - 1e-12:
            best, best_state, bad = vl, (A.copy(), b.copy()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    return best_state


def stage_L4(args, outroot: Path) -> dict:
    """S0 (mean predictor) and S1 (affine) in closed form, and S1 again by SGD.

    Guard 3: "S1 in closed form (ridge) as well as by SGD; report both. If they
    disagree, the training loop is wrong." S1 is convex with an exact solution,
    so the closed form is ground truth and SGD is the thing under test. This is
    the cheapest available check that the optimiser machinery is not quietly
    under-fitting -- which is the failure mode that cost this project a
    published claim.
    """
    profile = cfg.profile_for(args.profile)
    fit_cfg = cfg.DEFAULT_FIT
    model_key = args.model or "bert-tiny"
    layers = (args.layer,) if args.layer is not None else profile.layers
    head = args.head if args.head is not None else profile.heads[0]
    teacher = "T1"
    outdir = outroot / "L4_baselines"

    rows, compare = [], []
    for layer in layers:
        data = extract.extract(model_key, layer, head, profile.n_sentences,
                               profile.max_len, dtype=profile.cache_dtype,
                               cache_dir=args.cache_dir)
        v = runner.views_by_split(data["H"], data["mask"], data["t_idx"],
                                  data["Y"][teacher], data["splits"])
        base = {"model": model_key, "layer": layer, "head": head,
                "is_positive_control": layer == 0, "teacher": teacher,
                "profile": profile.name, "stage": "L4"}
        print(f"\n  --- layer {layer} "
              f"[{'positive control' if layer == 0 else 'RESULT'}] ---")

        for student in ("S0", "S1"):
            lam, tr = runner.select_ridge(student, v, fit_cfg, seed=0, rank=0)
            res = runner.fit_cell(student, 0, v, 0,
                                  {k: x for k, x in lam.items()
                                   if not k.startswith("_")}, fit_cfg)
            row = {**base, "student": student, "complexity": 0,
                   "complexity_axis": "none", "seed": 0, "arm": "closed_form",
                   **res}
            rows.append(row)
            print(f"    {student:3s} closed form   VNME={row['vnme']:.6f}  "
                  f"R2={row['r2']:.6f}  cos={row['cosine']:.4f}")

        # Guard 3: the same S1, by SGD.
        ytm = v["train"].Y.mean(axis=0)
        best = None
        for lr in (3e-4, 1e-3, 3e-3):
            A, b = _sgd_linear(v["train"].X, v["train"].Y,
                               v["val"].X, v["val"].Y, lr=lr)
            m = evaluate_pred(v["val"].Y, v["val"].X @ A.T + b, ytm)
            if best is None or m["vnme"] < best[0]:
                best = (m["vnme"], lr, A, b)
        _, lr, A, b = best
        t_sgd = evaluate_pred(v["test"].Y, v["test"].X @ A.T + b, ytm)
        closed = [r for r in rows if r["student"] == "S1"
                  and r["layer"] == layer][0]
        rel = abs(t_sgd["vnme"] - closed["vnme"]) / max(closed["vnme"], 1e-300)
        rows.append({**base, "student": "S1", "complexity": 0,
                     "complexity_axis": "none", "seed": 0, "arm": "sgd",
                     "ridge": f"sgd_lr={lr:g}", "status": "ran",
                     "nmse": t_sgd["nmse"], "vnme": t_sgd["vnme"],
                     "r2": t_sgd["r2"], "cosine": t_sgd["cosine"],
                     "r2_coord_min": t_sgd["r2_coord_min"],
                     "r2_coord_median": t_sgd["r2_coord_median"],
                     "n_train": v["train"].N, "n_test": v["test"].N})
        print(f"    S1  SGD (lr={lr:g})  VNME={t_sgd['vnme']:.6f}  "
              f"-> relative gap to closed form {rel:.3%}")
        compare.append({"layer": layer, "closed_form_vnme": closed["vnme"],
                        "sgd_vnme": t_sgd["vnme"], "sgd_lr": lr,
                        "relative_gap": rel,
                        "sgd_worse_by_more_than_5pct": bool(rel > 0.05)})

    disagree = [c for c in compare if c["sgd_worse_by_more_than_5pct"]]
    summary = {
        "status": "ran",
        "purpose": "S0/S1 baselines in closed form; guard 3 SGD cross-check on S1.",
        "guard_3_s1_closed_form_vs_sgd": {
            "comparisons": compare,
            "verdict": "AGREE" if not disagree else "DISAGREE",
            "reading": ("S1 is convex, so the closed form is ground truth. A "
                        "disagreement means the training loop is wrong, not that "
                        "SGD found something better."),
        },
        "config": cfg.config_digest(profile, fit_cfg),
        "preregistration": prereg.block(),
    }
    contract.write_outputs(outdir, "stage_minus1_L4_baselines", rows, summary)
    if disagree:
        print("\n  GUARD 3 DISAGREEMENT -- the SGD loop is under-fitting:")
        for c in disagree:
            print(f"    layer {c['layer']}: closed {c['closed_form_vnme']:.6f} "
                  f"vs sgd {c['sgd_vnme']:.6f} ({c['relative_gap']:.1%})")
    return {"rows": len(rows), "outdir": str(outdir)}


def evaluate_pred(y_true, y_pred, ytm):
    from s1lib.metrics import evaluate
    return evaluate(y_true, y_pred, ytm)


# ---------------------------------------------------------------------------
# L5 -- one ladder slice on real data. THE STOP-AND-REPORT POINT.
# ---------------------------------------------------------------------------


def stage_L5(args, outroot: Path) -> dict:
    """The first real S4 - S3 gap.

    The brief stops here on purpose: this number decides whether the Colab grid
    is worth queueing at all.

    Read it as GAP-AT-R and nothing else. On this head rank(A) = 64 and
    d_head = 64, so S4 represents T1 exactly only at R = 4096 -- sixty-four
    times the largest rank swept here. Every rung in this slice is far below
    the exact-representation regime, which is the point: section 10 makes R the
    measure of optical complexity, and real hardware has finite modes. What is
    measured is what the trilinear term buys AT AN ACHIEVABLE MODE COUNT. It is
    not a statement about the function class at unbounded R -- that question is
    a theorem and is already settled.

    Layer 1 only. Layer 0 is a positive control and belongs in the Colab grid;
    spending the local slice on it would produce a result that is true by
    construction.
    """
    profile = cfg.profile_for(args.profile)
    fit_cfg = cfg.DEFAULT_FIT
    model_key = args.model or "bert-tiny"
    cfg.check_local_allows(profile, model_key)
    layer = args.layer if args.layer is not None else 1
    head = args.head if args.head is not None else profile.heads[0]
    # BOTH teachers, not T1 alone. T1 is attention with the normalisation
    # stripped, so its output carries an overall scale that moves with the
    # input and an affine map picks that up for free -- measured, S1 reaches
    # R^2 0.93 on T1 at layer 1. T3 divides that scale out and leaves only the
    # contextual part. Testing on T1 alone would therefore flatter the
    # quadratic rungs and make the trilinear term look less necessary than it
    # is. The pair is the measurement; either alone is not.
    teachers = tuple(args.teachers) if args.teachers else ("T1", "T3")
    ranks = tuple(args.ranks) if args.ranks else profile.ranks
    outdir = outroot / "L5_ladder_slice"

    data = extract.extract(model_key, layer, head, profile.n_sentences,
                           profile.max_len, dtype=profile.cache_dtype,
                           cache_dir=args.cache_dir)
    m = data["meta"]
    exact_R = m["s4_exact_rank_for_T1"]
    print(f"  model={model_key} layer={layer} head={head} teachers={teachers}")
    print(f"  ranks={ranks}  seeds={profile.seeds}")
    frac = cfg.capacity_fraction(max(ranks), exact_R)
    print(f"  rank(A)={m['rank_A']} d_head={m['d_head']}  ->  S4 exact at "
          f"R={exact_R}; largest swept rank is {max(ranks)} = {frac:.2%} of it")
    print(f"  S4 is STARVED here. Read every number as gap-at-R, and compare")
    print(f"  against the synthetic starvation sweep at the same capacity "
          f"fraction, not against the full-capacity L2 headline.")
    print(f"  splits: " + ", ".join(f"{k}={len(v)}"
                                    for k, v in data["splits"].items()))

    views = runner.views_by_split(data["H"], data["mask"], data["t_idx"],
                                  data["Y"][teachers[0]], data["splits"])
    base_row = {"model": model_key, "layer": layer, "head": head,
                "is_positive_control": layer == 0, "profile": profile.name,
                "stage": "L5", "s4_exact_rank_for_T1": exact_R}
    fp = contract.config_fingerprint(
        model=model_key, layer=layer, head=head, teachers=teachers,
        n_sentences=profile.n_sentences, max_len=profile.max_len,
        fit=fit_cfg.digest())
    ckpt = contract.Checkpoint(outdir / "checkpoint.jsonl",
                               enabled=args.resume, config_fp=fp)
    tracker = prog.Progress(outdir, run_label=f"L5 ladder slice ({profile.name})")
    students = ["S0", "S1", "S2", "S3", "S4"]
    tracker.set_stage("L5", total=runner.count_cells(
        students, ranks, profile.seeds, profile.pca_k_grid,
        {t: None for t in teachers}))

    rows, ridge_trace = runner.run_ladder(
        views=views, teachers_Y={t: data["Y"][t] for t in teachers},
        base_row=base_row, students=students, ranks=ranks,
        seeds=profile.seeds, fit_cfg=fit_cfg, checkpoint=ckpt,
        pca_k_grid=profile.pca_k_grid, progress=tracker)

    # Express every rung against the affine residual before summarising. On
    # real data affine already explains most of the target, so absolute VNME
    # movement understates what a rung actually contributed.
    rows = runner.add_residual_fractions(rows)
    for r in rows:
        r["capacity_fraction"] = cfg.capacity_fraction(
            r.get("complexity") or 0, exact_R)
    gap = runner.headline_gap(rows)
    summary = {
        "status": "ran",
        "purpose": ("THE HEADLINE. First S4-S3 gap on a real trained head. "
                    "Decides whether the Colab grid is worth queueing."),
        "headline_S4_minus_S3": gap,
        "how_to_read_it": (
            f"Gap-at-R. rank(A)*d_head = {exact_R} on this head, so S4 is "
            f"operating far below the rank at which it could represent T1 "
            f"exactly. This measures what the trilinear term buys at an "
            f"achievable optical mode count, not what the function class can do "
            f"at unbounded R."),
        "extraction": m,
        "config": cfg.config_digest(profile, fit_cfg),
        "preregistration": prereg.block(),
        "progress": tracker.snapshot(),
        "guards": {
            "identical_budget_per_rung": True,
            "ridge_per_complexity_per_block": True,
            "convergence_based_stopping": True,
            "students_see_H_only": True,
            "mask_shared_teacher_and_student": True,
            "n_seeds": len(profile.seeds),
            "seeds_ci": {"status": "not_run",
                         "not_run_reason": "guard 5 needs >=5 seeds; local slice runs 1"},
            "parameter_matched_s3": {"status": "not_run",
                                     "not_run_reason": "guard 4 is a colab-tier arm"},
            "controls": {"status": "not_run",
                         "not_run_reason": "guard 6 is a colab-tier arm"},
            "full_budget_ridge_recheck_on_headline_cells": {
                "status": "not_run",
                "not_run_reason": ("standing rule from the selection-protocol "
                                   "validation; due before the gap is quoted")},
        },
    }
    contract.write_outputs(outdir, "stage_minus1_L5_ladder_slice", rows, summary,
                           extra_frames={"ridge_selection": ridge_trace})

    print("\n  " + "=" * 68)
    print("  HEADLINE -- S4 vs S3, gap at R")
    print("  " + "=" * 68)
    for k, e in (gap.items() if isinstance(gap, dict) and "status" not in gap
                 else []):
        print(f"    {k}")
        print(f"       affine baseline VNME      {e['affine_vnme']:.6f}")
        print(f"       S3 {e['s3_vnme_mean']:.6f}   S4 {e['s4_vnme_mean']:.6f}"
              f"   ratio {e['ratio_s3_over_s4']:.2f}x")
        print(f"       of what affine LEFT:  S3 explained "
              f"{e['s3_frac_of_affine_residual']:.1%}, S4 "
              f"{e['s4_frac_of_affine_residual']:.1%}")
        print(f"       -> the trilinear term is worth "
              f"{e['trilinear_share_of_affine_residual']:.1%} of the affine "
              f"residual")
    n_cap = sum(1 for r in rows if r.get("als_hit_cap"))
    print(f"\n    {n_cap}/{len(rows)} fits hit the sweep cap"
          + ("  -- those values are bounds, not converged" if n_cap else ""))
    return {"rows": len(rows), "outdir": str(outdir)}


# ---------------------------------------------------------------------------
# stages not yet implemented -- declared, never faked
# ---------------------------------------------------------------------------


def stage_pending(name: str, args, outroot: Path) -> dict:
    outdir = outroot / f"{name}_pending"
    desc = STAGES[name][0]
    summary = {
        "status": "not_run",
        "not_run_reason": f"stage {name} is not implemented yet "
                          f"(step 1 of the work order delivers the skeleton and L1)",
        "description": desc,
        "config": {"profile": args.profile},
    }
    contract.write_outputs(outdir, f"stage_minus1_{name}", [], summary)
    print(f"  [{name}] NOT RUN -- {summary['not_run_reason']}")
    return {"rows": 0, "outdir": str(outdir)}


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """The CLI, separable from main() so a caller can validate argv cheaply.

    The notebook's shell lines are checked against this parser before a run
    starts. Mangled line continuations have twice reached Colab as an argument
    literally named "n" ("unknown stage(s): ['n']"), which costs an upload
    round-trip to discover; parsing them here costs a second.
    """
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--profile", default="local", choices=sorted(cfg.PROFILES))
    p.add_argument("--smoke", action="store_true", help="run L1 only")
    p.add_argument("--stage", nargs="+", metavar="Lx", help="run only these stages")
    p.add_argument("--model", default=None, choices=sorted(cfg.MODELS))
    p.add_argument("--layer", type=int, default=None)
    p.add_argument("--head", type=int, default=None)
    p.add_argument("--outdir", default=None,
                   help="results root; point at Drive on Colab so a disconnect "
                        "does not lose the run")
    p.add_argument("--cache-dir", default=None,
                   help="extracted-tensor cache; extraction is a local-tier job "
                        "and this cache is what you upload")
    p.add_argument("--force-extract", action="store_true")
    p.add_argument("--no-resume", dest="resume", action="store_false",
                   help="ignore the checkpoint and refit every cell")
    p.add_argument("--ranks", nargs="+", type=int, default=None,
                   help="override the rank grid (e.g. --ranks 4 16 64). Ranks "
                        "run in order and each cell is checkpointed, so the "
                        "cheap ones land first and a long run stays useful "
                        "even if it is cut short.")
    p.add_argument("--teachers", nargs="+", default=None,
                   choices=["T1", "T1b", "T2", "T3"],
                   help="L5 teachers (default: T1 and T3)")
    p.add_argument("--arms", nargs="+", default=None,
                   choices=["centered", "shifted"],
                   help="L2 data regimes to run (default: both)")
    p.add_argument("--list-stages", action="store_true")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    if args.list_stages:
        for k, (desc, budget) in STAGES.items():
            flag = "" if k in IMPLEMENTED else "   [not implemented yet]"
            print(f"  {k}  {budget:6.0f}s  {desc}{flag}")
        return 0

    profile = cfg.profile_for(args.profile)
    if args.model:
        cfg.check_local_allows(profile, args.model)

    stages = args.stage or (["L1"] if args.smoke else list(STAGES))
    unknown = [s for s in stages if s not in STAGES]
    if unknown:
        raise SystemExit(f"unknown stage(s): {unknown}; choose from {list(STAGES)}")

    outroot = Path(args.outdir or cfg.RESULTS_ROOT)
    outroot.mkdir(parents=True, exist_ok=True)

    # Budgets are per (stage, profile), not per stage. The same stage costs
    # different amounts under different profiles -- `local` L2 runs the centered
    # arm alone, `colab` L2 runs both regimes -- so a single global number is
    # either too tight for one or too loose for the other. The profile's own
    # stage_budgets_s wins when it names the stage.
    def budget_for(name):
        return profile.stage_budgets_s.get(name, STAGES[name][1])

    planned = sum(budget_for(s) for s in stages)
    print(f"\nStage -1 surrogate ladder")
    print(f"  profile   {profile.name}")
    print(f"  stages    {' '.join(stages)}")
    print(f"  budget    {planned:.0f}s planned"
          + (f", {profile.total_budget_s:.0f}s allowed" if profile.total_budget_s else ""))
    print(f"  outdir    {outroot}")

    if profile.total_budget_s and planned > profile.total_budget_s:
        raise SystemExit(
            f"\n  REFUSED: the requested stages budget {planned:.0f}s, which "
            f"exceeds the {profile.total_budget_s:.0f}s limit for "
            f"--profile {profile.name}.\n"
            f"  Run on Colab instead:\n\n"
            f"      python run_pilot.py --profile colab\n")

    t0 = time.perf_counter()
    for name in stages:
        desc, budget = STAGES[name][0], budget_for(name)
        with contract.Stage(name, desc, budget):
            if name in IMPLEMENTED:
                globals()[f"stage_{name}"](args, outroot)
            else:
                stage_pending(name, args, outroot)

    total = time.perf_counter() - t0
    print(f"\n{'=' * 72}\ntotal wall time {total:.1f}s"
          + (f" of {profile.total_budget_s:.0f}s allowed" if profile.total_budget_s else "")
          + f"\n{'=' * 72}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
