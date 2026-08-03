"""Fit the ladder over a grid, with the fair-comparison guards applied.

Guard 1 -- identical fitting budget per rung. Every rung is fitted through the
           same `fit_cfg` object. There is no per-rung argument.
Guard 2 -- ridge chosen on validation, per (rung, teacher), at one reference
           rank, then frozen for the sweep. The chosen value and the grid are
           recorded on every row.
Guard 3 -- S1 is additionally fitted by SGD and the two are compared.
Guard 4 -- S3 is additionally run at R' = 1.5R, so the S4/S3 comparison has a
           genuinely parameter-matched comparator.

Guards 3, 4, 5 (seeds/CIs) and 6 (controls) attach at the grid level and are
driven by the profile; this module provides the per-cell machinery they use.
"""

from __future__ import annotations

import time

import numpy as np

from . import config as cfg
from . import students as st
from .metrics import evaluate


def views_by_split(H, mask, t_idx, Y, splits) -> dict:
    """Build the three Views. Padded rows are zeroed inside make_views."""
    return {
        name: st.make_views(H[idx], t_idx[idx], Y[idx], mask[idx], row_index=idx)
        for name, idx in splits.items()
    }


def select_ridge(student: str, views: dict, fit_cfg, seed: int,
                 rank: int | None = None) -> tuple[float, list]:
    """Guard 2: pick lambda on validation at the reference complexity, freeze.

    Selection is on validation VNME -- the same quantity reported on test, so
    the criterion and the headline are not measuring different things.
    """
    R = rank if rank is not None else fit_cfg.ridge_reference_rank
    sel_cfg = fit_cfg.for_selection()
    grid = fit_cfg.ridge_grid
    trace = []

    # Which feature blocks this rung has, so each can get its own penalty.
    probe = st.REGISTRY[student](max(R, 1))
    probe.init_scale = fit_cfg.als_init_scale
    probe.prepare(views["train"])
    probe.init(np.random.default_rng(0), views["train"])
    names = list(probe.feature_blocks(views["train"]))
    if not names:                                   # S0: nothing to penalise
        return {}, trace

    def score(lams):
        model, fr = st.fit(student, R, views["train"], seed, dict(lams), sel_cfg)
        m = evaluate(views["val"].Y, model.predict(views["val"]),
                     views["train"].Y.mean(axis=0))
        return m["vnme"], fr

    # Coordinate descent over blocks. A joint grid search is len(grid)^n_blocks
    # fits; sweeping one block at a time is n_blocks * len(grid) and is enough
    # here because the blocks are close to orthogonal in what they explain --
    # the affine base and the higher-order terms are fitted jointly, so each
    # block's best penalty barely moves when another block's changes.
    lams = {n: 1.0 for n in names}
    best_score = np.inf
    for _ in range(fit_cfg.ridge_coord_passes):
        improved = False
        for name in names:
            for lam in grid:
                cand = dict(lams, **{name: lam})
                v, fr = score(cand)
                trace.append({"student": student, "rank": R, "block": name,
                              "ridge": lam, "val_vnme": v,
                              "select_sweeps": fr.sweeps,
                              "select_hit_cap": fr.hit_cap})
                if np.isfinite(v) and v < best_score - 1e-12:
                    best_score, lams[name], improved = v, lam, True
        if not improved:
            break

    # A penalty sitting at an end of the grid means the grid, not validation,
    # chose it -- the optimum is probably outside. Flagged PER BLOCK, because a
    # per-block scheme can pin one block while another sits comfortably
    # interior, and a single summary flag would hide exactly that.
    # Revision #10: S0 has nothing to regularise, so its selection is arbitrary
    # and would fire the flag on every run. Revision #16: past the exact rank a
    # redundant block's validation criterion goes FLAT -- the trilinear term
    # alone represents the teacher, so the affine base's optimal contribution is
    # zero and ties break at whichever rail comes first. That is expected, not a
    # pin, so the flag is suppressed when the criterion is flat across the grid
    # rather than crying wolf.
    def is_flat(n):
        vals = [e["val_vnme"] for e in trace
                if e["block"] == n and np.isfinite(e["val_vnme"])]
        rng_ = (max(vals) - min(vals)) if vals else 0.0
        base = min(vals) if vals else 1.0
        return bool(base > 0 and rng_ / base < fit_cfg.ridge_flat_tol)

    # Extend a railed block's grid outward, in the direction it railed, until
    # the optimum comes off the end or the round budget runs out. Only railed
    # blocks pay, and only on the side that pinned -- a widened fixed grid
    # would charge every block for range almost none of them need.
    #
    # The step is the grid's own geometric ratio, so an extended grid has the
    # same resolution as the original. That matters: a coarse grid already cost
    # us once, when an optimum at 0.1 fell between grid points 1e-4 and 1.0 and
    # made an exact solve look worse than SGD.
    # Effectively zero ridge, but strictly positive so the normal
    # equations stay SPD. The affine block on real data selects here.
    RIDGE_FLOOR = 1e-16
    lo, hi = {n: grid[0] for n in names}, {n: grid[-1] for n in names}
    ratio = ((grid[-1] / grid[0]) ** (1.0 / (len(grid) - 1))) if len(grid) > 1 else 10.0
    n_extend = {n: 0 for n in names}

    for _ in range(getattr(fit_cfg, "ridge_extend_rounds", 0)):
        moved = False
        for name in names:
            if student in cfg.RIDGE_EDGE_EXEMPT or is_flat(name):
                continue
            # `low` must not stay true once the floor has been probed, or every
            # remaining round re-scores the same value and pushes candidates
            # below the floor -- pure waste, and it stalled the L1 smoke inside
            # S1's selection. There is nothing beneath RIDGE_FLOOR to try, so a
            # block sitting there is done extending downward.
            low = lams[name] <= lo[name] and lo[name] > RIDGE_FLOOR
            high = lams[name] >= hi[name]
            if not (low or high):
                continue
            # A block pinned LOW is saying "less regularisation", and that has a
            # limit: zero. Walking toward it at the grid's own spacing is what
            # made L1 blow a 120s budget past 900s -- from 1e-4 it takes many
            # rounds at ratio 3.16 to reach the 1e-12..1e-18 the affine block
            # actually wants. So probe the limit directly, plus one intermediate
            # point to keep some resolution. RIDGE_FLOOR is "no ridge" in every
            # way that matters here while keeping the normal equations strictly
            # SPD, which exact zero would not.
            #
            # A block pinned HIGH has no such limit, so it still steps outward
            # -- but by ratio^2 per point, covering range faster than before.
            if low:
                cands = [lo[name] / ratio ** 2, RIDGE_FLOOR]
                lo[name] = RIDGE_FLOOR      # nothing below this to try
            else:
                cands = [hi[name] * ratio ** 2, hi[name] * ratio ** 4]
                hi[name] = cands[-1]
            n_extend[name] += 1
            for lam in cands:
                v, fr = score(dict(lams, **{name: lam}))
                trace.append({"student": student, "rank": R, "block": name,
                              "ridge": lam, "val_vnme": v,
                              "select_sweeps": fr.sweeps,
                              "select_hit_cap": fr.hit_cap,
                              "from_extension": True})
                if np.isfinite(v) and v < best_score - 1e-12:
                    best_score, lams[name], moved = v, lam, True
        if not moved:
            break

    flat = {n: is_flat(n) for n in names}
    # Judge the edge against the EXTENDED bounds: a block that railed, was
    # extended, and then settled interior is no longer grid-limited, while one
    # still pinned after every extension genuinely is.
    #
    # RIDGE_FLOOR is excluded: a block that settles there is not grid-limited,
    # it is telling us it wants no regularisation at all, and there is no
    # optimum hiding below zero for a wider grid to find. That is a converged
    # answer, and flagging it would be the same crying-wolf the flat-block
    # suppression exists to prevent.
    at_edge = {n: bool(((lams[n] <= lo[n] and lo[n] > RIDGE_FLOOR)
                        or lams[n] >= hi[n])
                       and student not in cfg.RIDGE_EDGE_EXEMPT
                       and not flat[n])
               for n in names}
    for e in trace:
        e["selected_ridge_block"] = lams[e["block"]]
        e["ridge_at_grid_edge"] = at_edge[e["block"]]
    lams["_at_edge"] = any(at_edge.values())
    lams["_at_edge_blocks"] = ",".join(n for n, f in at_edge.items() if f)
    lams["_flat_blocks"] = ",".join(n for n, f in flat.items() if f)
    # Recorded so a rail in the results can be told apart from a rail that was
    # extended away, without re-running anything.
    lams["_extend_rounds"] = ",".join(f"{n}:{k}" for n, k in n_extend.items() if k)
    lams["_effective_grid"] = ",".join(
        f"{n}:[{lo[n]:.3g},{hi[n]:.3g}]" for n in names)
    return lams, trace


def fit_cell(student: str, rank: int, views: dict, seed: int, lam: float,
             fit_cfg) -> dict:
    """One (student, rank, seed) fit, evaluated on val and test."""
    t0 = time.perf_counter()
    model, fr = st.fit(student, rank, views["train"], seed, lam, fit_cfg)
    fit_s = time.perf_counter() - t0

    ytm = views["train"].Y.mean(axis=0)
    test = evaluate(views["test"].Y, model.predict(views["test"]), ytm)
    val = evaluate(views["val"].Y, model.predict(views["val"]), ytm)

    return {
        "ridge": (";".join(f"{k}={v:g}" for k, v in sorted(lam.items()))
                  if isinstance(lam, dict) else lam),
        "als_sweeps": fr.sweeps,
        "als_converged": bool(fr.converged),
        # Convergence-based stopping means these three decide whether a curve's
        # shape is real. Non-monotonicity that survives convergence is a finding;
        # non-monotonicity among rows with als_hit_cap=True is an artefact.
        "als_final_rel_change": fr.final_rel_change,
        "als_hit_cap": bool(fr.hit_cap),
        # Which restart won, and the spread across them. A rung that only ever
        # succeeds from one lucky start is not being fitted reliably, and that
        # has to be visible in the CSV rather than inferred.
        "als_restart_chosen": fr.restart,
        "als_n_restarts": fr.n_restarts,
        "als_restart_sse_spread": (max(fr.restart_sse) / min(fr.restart_sse)
                                   if fr.restart_sse and min(fr.restart_sse) > 0
                                   else np.nan),
        "solver": fr.solver,
        "n_params": fr.n_params,
        "n_projection_params": fr.n_projection_params,
        "n_train": views["train"].N,
        "n_val": views["val"].N,
        "n_test": views["test"].N,
        "nmse": test["nmse"],
        "vnme": test["vnme"],
        "r2": test["r2"],
        "r2_coord_min": test["r2_coord_min"],
        "r2_coord_median": test["r2_coord_median"],
        "r2_coord_max": test["r2_coord_max"],
        "cosine": test["cosine"],
        "cosine_median": test["cosine_median"],
        "val_vnme": val["vnme"],
        "val_r2": val["r2"],
        "train_sse": fr.train_sse,
        "fit_seconds": fit_s,
        "status": "ran",
    }


def count_cells(students, ranks, seeds, pca_k_grid, teachers_Y) -> int:
    """Total fits this grid will do, so progress has a denominator."""
    n = 0
    for _ in teachers_Y:
        for s in students:
            grid, _ = complexity_for(s, ranks, pca_k_grid)
            n += len(grid) * len(seeds)
    return n


def run_ladder(views: dict, teachers_Y: dict, base_row: dict, students, ranks,
               seeds, fit_cfg, checkpoint=None, status: str = "ran",
               pca_k_grid=cfg.PCA_K_GRID_LOCAL, verbose: bool = True,
               arm: str = "main", progress=None) -> tuple[list, list]:
    """Fit every (teacher, student, complexity, seed) cell.

    `teachers_Y` maps teacher id -> (N, D) targets for the *full* extraction;
    the Views are rebuilt per teacher because only Y changes.
    """
    rows, ridge_trace = [], []

    for teacher, Yfull in teachers_Y.items():
        tviews = _retarget(views, Yfull)

        for student in students:
            grid, axis = complexity_for(student, ranks, pca_k_grid)
            if verbose:
                print(f"    {teacher} {student}  ({axis} sweep, ridge selected "
                      f"per complexity from {len(fit_cfg.ridge_grid)} values)")

            # Ridge is re-selected on validation at EVERY complexity, for every
            # rung. Guard 2's "choose once at a reference rank, then freeze" was
            # written for the SGD case, where the worry is per-configuration
            # learning-rate drift. It is wrong for ridge, and wrong in a
            # direction that matters.
            #
            # The nested rungs sit on a shared affine base. A nested model with
            # honestly-selected shrinkage degrades gracefully toward its
            # sub-model -- worst case it shrinks the extra terms to zero and
            # recovers S1. Landing above the mean predictor means the shrinkage
            # was never on the menu. Concretely: at K=4 S2 carries 10 quadratic
            # monomials, at K=64 it carries 2080; under a bias-free Gaussian
            # teacher the true coefficients on all of them are zero, so the
            # right lambda is enormous, and one picked at K=4 badly
            # under-regularises K=64. Measured: S2 0.911 -> 1.061, S3 0.936 ->
            # 1.102, while S4 -- the only rung fitting real signal -- improved
            # monotonically to 1.4e-05. The rungs whose true coefficients are
            # zero were the ones that degraded, which is the signature.
            #
            # That biases the quadratic rungs to look artificially bad, i.e. it
            # flatters the trilinear rung and the chi(3) plane. Fairness is
            # preserved by using the same grid and the same selection procedure
            # everywhere -- not by using the same lambda value.
            for C in grid:
                def _row_for(seed):
                    return {**base_row, "teacher": teacher, "student": student,
                            "rank": C if axis == "rank" else None,
                            "pca_k": C if axis == "pca_k" else None,
                            "complexity": C, "complexity_axis": axis,
                            "seed": seed, "arm": arm}

                # Skip selection when every seed at this complexity is already
                # checkpointed. Selection ran BEFORE the per-seed resume test,
                # so a resume re-selected ridge for cells it was about to
                # discard -- and selection is 82-94% of a cell's cost, which
                # made resuming nearly as expensive as starting over. On L5 that
                # was ~4 hours of A100 time before the run reached new work.
                # The cached row already carries its chosen `ridge_per_block`,
                # so nothing is lost by not recomputing it.
                if (checkpoint is not None
                        and all(checkpoint.has(_row_for(s)) for s in seeds)):
                    for seed in seeds:
                        cached = checkpoint.get(_row_for(seed))
                        rows.append(cached)
                        if progress is not None:
                            progress.record(cached)
                        if verbose:
                            print(f"      {axis[0].upper()}={C:<5} resumed "
                                  f"from checkpoint (selection skipped)")
                    continue

                lam, tr2 = select_ridge(student, tviews, fit_cfg,
                                        seed=seeds[0], rank=C)
                for e in tr2:
                    e.update({"teacher": teacher, "student": student,
                              "complexity": C, "complexity_axis": axis,
                              **{k: base_row[k] for k in
                                 ("model", "layer", "head")}})
                ridge_trace.extend(tr2)
                for seed in seeds:
                    row = {**base_row, "teacher": teacher, "student": student,
                           "rank": C if axis == "rank" else None,
                           "pca_k": C if axis == "pca_k" else None,
                           "complexity": C, "complexity_axis": axis,
                           "seed": seed, "arm": arm}
                    if checkpoint is not None and checkpoint.has(row):
                        cached = checkpoint.get(row)
                        rows.append(cached)
                        if progress is not None:
                            progress.record(cached)
                        if verbose:
                            print(f"      {axis[0].upper()}={C:<5} resumed "
                                  f"from checkpoint")
                        continue
                    blocks = {k: v for k, v in lam.items()
                              if not k.startswith("_")}
                    res = fit_cell(student, C, tviews, seed, blocks, fit_cfg)
                    row.update(res)
                    row["status"] = status
                    row["ridge_grid"] = ",".join(f"{g:g}" for g in fit_cfg.ridge_grid)
                    row["ridge_selection_scope"] = "per_complexity_per_block"
                    row["select_max_sweeps"] = fit_cfg.select_max_sweeps
                    row["ridge_per_block"] = ";".join(
                        f"{k}={v:g}" for k, v in sorted(blocks.items()))
                    row["ridge_at_grid_edge"] = bool(lam.get("_at_edge", False))
                    row["ridge_at_grid_edge_blocks"] = lam.get("_at_edge_blocks", "")
                    row["ridge_extend_rounds"] = lam.get("_extend_rounds", "")
                    row["ridge_effective_grid"] = lam.get("_effective_grid", "")
                    row["als_max_sweeps"] = fit_cfg.als_max_sweeps
                    row["als_tol"] = fit_cfg.als_tol
                    if checkpoint is not None:
                        checkpoint.put(row)
                        checkpoint.write_partial_csv()
                    rows.append(row)

                    fl = progress.record(row) if progress is not None else []
                    if verbose:
                        lbl = "-" if axis == "none" else f"{axis[0].upper()}={C}"
                        warn = f"  <-- {','.join(fl)}" if fl else ""
                        eta = ""
                        if progress is not None and progress.eta_s():
                            eta = (f" | {progress.done}/{progress.total} "
                                   f"eta {progress._hms(progress.eta_s())}")
                        print(f"      {lbl:<9s} seed={seed}  "
                              f"VNME={row['vnme']:.4e}  R2={row['r2']:.6f}  "
                              f"cos={row['cosine']:.4f}  "
                              f"[{row['solver']}, {row['als_sweeps']} sweeps, "
                              f"{row['fit_seconds']:.1f}s]{eta}{warn}")

                    # Stop a grid that is producing garbage rather than burn
                    # hours discovering it at the end. Everything fitted so far
                    # is already checkpointed, so this loses nothing.
                    if progress is not None:
                        level, reasons = progress.health()
                        if level == "stop":
                            progress.note("ABORTED: " + "; ".join(reasons))
                            raise GridUnhealthy(
                                "Stopping: the grid is not worth finishing as "
                                "configured.\n  " + "\n  ".join(reasons) +
                                "\n  Completed fits are checkpointed; fix the "
                                "cause and re-run the same command to resume.")
    return rows, ridge_trace


class GridUnhealthy(RuntimeError):
    """Raised mid-grid when the health signal says to stop early."""


def _retarget(views: dict, Yfull: np.ndarray) -> dict:
    """Same H, same mask, same split -- only the teacher target changes.

    H is reused by reference, so switching teacher does not re-zero or re-copy
    the states, and cannot silently change the masking between teachers.
    """
    return {
        name: st.Views(H=v.H, t_idx=v.t_idx,
                       Y=np.asarray(Yfull, dtype=np.float64)[v.row_index],
                       n_real=v.n_real, row_index=v.row_index)
        for name, v in views.items()
    }


def complexity_for(student: str, ranks, pca_k_grid):
    """The complexity grid for a rung, and what that axis means.

    The rungs no longer share one axis. S3/S4 sweep ALS rank R; S2 sweeps the
    PCA dimension K (its fit is a closed-form ridge with no rank at all);
    S0/S1 have no axis. Collapsing these into a single "rank" column would
    silently compare quantities that are not the same thing.
    """
    cls = st.REGISTRY[student]
    if cls.complexity_axis == "none":
        return (0,), "none"
    if cls.complexity_axis == "pca_k":
        return tuple(pca_k_grid), "pca_k"
    if student == "S2_als":
        return tuple(R for R in ranks if R <= cfg.S2_MAX_RANK), "rank"
    return tuple(ranks), "rank"


def add_residual_fractions(rows: list) -> list:
    """Express each rung against the AFFINE residual, not against the raw target.

    On real data S1 already reaches VNME 0.067 at layer 1 (R^2 = 0.93), so a
    plain affine map of the flattened state predicts most of the head's output
    and the entire quadratic-vs-trilinear argument lives in the remaining 7%.
    Reported as absolute VNME that is a trap: a rung improving 0.067 -> 0.057
    reads as "0.01, negligible" when it is a seventh of everything that was
    left to explain.

    frac_of_affine_residual_explained = 1 - VNME_rung / VNME_S1

    1.0 means the rung explained all of what affine could not; 0.0 means it
    added nothing over affine; negative means it did worse than affine.
    """
    by_ctx = {}
    for r in rows:
        if r.get("student") == "S1":
            key = (r.get("model"), r.get("layer"), r.get("head"),
                   r.get("teacher"), r.get("arm"), r.get("seed"))
            by_ctx[key] = r.get("vnme")
    for r in rows:
        key = (r.get("model"), r.get("layer"), r.get("head"),
               r.get("teacher"), r.get("arm"), r.get("seed"))
        base = by_ctx.get(key)
        # fall back to any S1 in the same teacher/arm if seeds differ
        if base is None:
            for (m, l, h, t, a, _s), v in by_ctx.items():
                if (m, l, h, t, a) == key[:5]:
                    base = v
                    break
        r["affine_vnme"] = base
        if base and np.isfinite(base) and base > 0 and r.get("vnme") is not None:
            r["frac_of_affine_residual_explained"] = 1.0 - r["vnme"] / base
        else:
            r["frac_of_affine_residual_explained"] = np.nan
    return rows


def headline_gap(rows: list) -> dict:
    """The number this experiment exists to produce: S4 vs S3, per teacher/rank.

    With the nested ladder this difference is unambiguously what the extra
    Hadamard factor buys: S4 contains S3 exactly, on the same affine base and
    the same quadratic term, so everything else is shared.
    """
    import pandas as pd

    # Do NOT filter to arm == "main". L2S runs arm="shifted" and L2 runs
    # "centered"/"shifted"; hardcoding "main" silently returned an empty frame
    # and printed a blank summary table while the data underneath was fine.
    # Group by arm instead, so every arm gets its own curve.
    df = pd.DataFrame(rows)
    if df.empty or not {"S3", "S4"}.issubset(set(df.get("student", []))):
        return {"status": "not_run", "not_run_reason": "S3 and S4 not both present"}

    out = {}
    sub = df[df["student"].isin(["S3", "S4"])]
    keys = ["teacher", "complexity"] + (["arm"] if "arm" in sub else [])
    for gk, g in sub.groupby(keys):
        teacher, R = gk[0], gk[1]
        arm = gk[2] if len(gk) > 2 else "main"
        s3 = g[g["student"] == "S3"]["vnme"].to_numpy()
        s4 = g[g["student"] == "S4"]["vnme"].to_numpy()
        if not len(s3) or not len(s4):
            continue
        # Tolerate callers that did not run add_residual_fractions: the
        # residual framing is an enrichment, not a precondition for the gap.
        if "affine_vnme" in g:
            a_ = g["affine_vnme"].dropna()
            aff = float(a_.iloc[0]) if len(a_) else float("nan")
        else:
            s1 = df[(df["student"] == "S1") & (df["teacher"] == teacher)]["vnme"]
            aff = float(s1.iloc[0]) if len(s1) else float("nan")
        m3, m4 = float(np.mean(s3)), float(np.mean(s4))
        entry = {
            "s3_vnme_mean": m3,
            "s4_vnme_mean": m4,
            "gap_vnme": m3 - m4,
            "ratio_s3_over_s4": (m3 / m4) if m4 > 0 else np.inf,
            # The framing that matters once affine already explains most of the
            # target: what fraction of what affine LEFT did each rung clean up,
            # and how much of that leftover did the trilinear term add?
            "affine_vnme": aff,
            "s3_frac_of_affine_residual": (1.0 - m3 / aff)
            if np.isfinite(aff) and aff > 0 else np.nan,
            "s4_frac_of_affine_residual": (1.0 - m4 / aff)
            if np.isfinite(aff) and aff > 0 else np.nan,
            "trilinear_share_of_affine_residual": ((m3 - m4) / aff)
            if np.isfinite(aff) and aff > 0 else np.nan,
            "n_seeds": int(min(len(s3), len(s4))),
        }
        if len(s3) >= 2 and len(s4) >= 2:
            from .metrics import welch
            entry["welch"] = welch(s3, s4)
        else:
            entry["welch"] = {"status": "not_run",
                              "not_run_reason": "fewer than 2 seeds per arm"}
        out[f"{teacher}_R{R}" + (f"_{arm}" if arm != "main" else "")] = entry
    return out
