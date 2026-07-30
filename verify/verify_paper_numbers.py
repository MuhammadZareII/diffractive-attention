#!/usr/bin/env python3
"""Re-derive every headline number in papers/design-constraints/main_v4.tex
from the released CSVs.

    python verify/verify_paper_numbers.py            # table + exit status
    python verify/verify_paper_numbers.py --verbose  # show the locator for each

Exit status is 0 only if nothing FAILED. NOT_IN_CSV does not fail the run --
it is an audit signal, and the list it produces is deliberately part of the
output: any paper number that cannot be re-derived from released data is
something we need to know before a preprint goes out.

Dependencies: pandas, numpy. No project code is imported, on purpose -- this
script must be able to contradict the pipeline that produced the numbers.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RES = Path(__file__).resolve().parent.parent / "results" / "v3_results"

PASS, FAIL, MISSING = "PASS", "FAIL", "NOT_IN_CSV"
rows: list[tuple] = []


def load(rel: str) -> pd.DataFrame:
    p = RES / rel
    if not p.exists():
        raise FileNotFoundError(rel)
    # bits_label holds '8', '6' and 'none'; let pandas keep it as text so the
    # 'none' rows are not silently turned into NaN.
    return pd.read_csv(p, dtype={"bits_label": str})


def check(claim: str, paper_value, locator, tol=0.02, unit=""):
    """`locator` returns the value re-derived from CSV, or raises."""
    try:
        got = locator()
    except Exception as e:  # noqa: BLE001 - any failure means "not derivable"
        rows.append((claim, paper_value, "-", MISSING, f"{type(e).__name__}: {e}"))
        return
    if got is None or (isinstance(got, float) and not np.isfinite(got)):
        rows.append((claim, paper_value, "-", MISSING, "locator returned nothing"))
        return
    if isinstance(paper_value, bool) or isinstance(got, (bool, np.bool_)):
        ok = bool(got) == bool(paper_value)
        rel = ""
    else:
        denom = abs(paper_value) if paper_value else 1.0
        rel = abs(got - paper_value) / denom
        ok = rel <= tol
        rel = f"{rel*100:.2f}%"
    rows.append((claim, paper_value, got, PASS if ok else FAIL, rel + unit))


def one(df, **eq):
    m = np.ones(len(df), bool)
    for k, v in eq.items():
        m &= (df[k] == v)
    sub = df[m]
    if len(sub) == 0:
        raise LookupError(f"no row matching {eq}")
    return sub


def gmean(x):
    x = np.asarray(x, float)
    x = x[(x > 0) & np.isfinite(x)]
    if x.size == 0:
        raise ValueError("no positive values")
    return float(np.exp(np.mean(np.log(x))))


# ══════════════════════════════════════════════════════════════════════════
# X1 — mode basis
# ══════════════════════════════════════════════════════════════════════════
def x1():
    d = load("X1_mode_basis/data.csv")
    # The usable-mode count is THRESHOLD-DEPENDENT: at z = 100 mm it is
    # 215 / 239 / 252 for epsilon = 0.01 / 0.05 / 0.10. The paper quotes the
    # epsilon = 0.05 column, so epsilon is pinned here rather than left to row
    # order -- taking the first match silently returned the 0.01 value.
    EPS = 0.05
    check("X1 usable modes at z = 100 mm (eps = 0.05)", 239,
          lambda: float(one(d, z_mm=100.0, epsilon=EPS).usable_modes.iloc[0]))
    check("X1 participation ratio at z = 100 mm", 313.4,
          lambda: float(one(d, z_mm=100.0, epsilon=EPS).participation_ratio.iloc[0]))
    check("X1 usable modes at z = 171.4 mm (eps = 0.05)", 123,
          lambda: float(one(d, z_mm=171.4, epsilon=EPS).usable_modes.iloc[0]))
    check("X1 usable-mode count is threshold-dependent (eps = 0.01)", 215,
          lambda: float(one(d, z_mm=100.0, epsilon=0.01).usable_modes.iloc[0]))


# ══════════════════════════════════════════════════════════════════════════
# X3 — memory block
# ══════════════════════════════════════════════════════════════════════════
def x3():
    d = load("X3_memory_block/data.csv")
    # 'flat' is excluded from the span claim and this is not a convenience:
    # at r = 32 the flat stack spans only 819 of 1024 directions, so the
    # identity holds for every NON-DEGENERATE family, not for every row.
    s = d.dropna(subset=["rank_span_Sp"])
    check("X3 rank span{S_p} = r^2 (non-flat families)", True,
          lambda: bool((s.loc[s.mask_family != "flat", "rank_span_Sp"]
                        == s.loc[s.mask_family != "flat", "r_squared"]).all()))
    check("X3 flat is the documented exception at r = 32", 819.0,
          lambda: float(one(s, r=32, mask_family="flat").rank_span_Sp.iloc[0]))
    # the column is 'mask_family' with value 'trained' -- not 'trained_AoA',
    # which is the name used in the R-series files
    for r, val in ((16, 0.941), (32, 0.935)):
        check(f"X3 coherence, trained-AoA, r = {r}", val,
              lambda r=r: float(one(s, r=r, mask_family="trained")
                                .coherence.iloc[0]))


# ══════════════════════════════════════════════════════════════════════════
# Table 2 — conditioning at grid 128, w = 0 stack
# ══════════════════════════════════════════════════════════════════════════
def table2():
    d = load("R10_throughput_audit/data.csv")
    spec = [
        ("trained_AoA", 16, 36.4, 0.941, 0.755),
        ("optimised",   16, 225.7, 0.613, 0.161),
        ("trained_AoA", 32, 74.4, 0.935, 0.741),
        ("optimised",   32, 540.1, 0.504, 0.160),
    ]
    for fam, r, er, coh, thr in spec:
        tag = f"{fam.replace('_', '-')} r = {r}"
        check(f"Table 2 effective rank, {tag}", er,
              lambda f=fam, r=r: float(one(d, family=f, r=r).effective_rank.iloc[0]))
        check(f"Table 2 coherence, {tag}", coh,
              lambda f=fam, r=r: float(one(d, family=f, r=r).coherence.iloc[0]))
        check(f"Table 2 throughput_B, {tag}", thr,
              lambda f=fam, r=r: float(one(d, family=f, r=r).throughput_B.iloc[0]))


# ══════════════════════════════════════════════════════════════════════════
# Amplification, and the float32-tolerance reconciliation
# ══════════════════════════════════════════════════════════════════════════
def amplification():
    d = load("R8_mask_objective/data.csv")
    check("amplification ||m||/||S||, trained-AoA r = 16", 157.6,
          lambda: float(one(d, family="trained_AoA", r=16).pinv_frob_over_r.iloc[0]))
    check("amplification ||m||/||S||, trained-AoA r = 32", 1.6e5,
          lambda: float(one(d, family="trained_AoA", r=32).pinv_frob_over_r.iloc[0]),
          tol=0.05)

    # At float32 tolerance the r = 32 figure drops by ~25x: that reconciliation
    # is the reason the paper quotes two very different amplification numbers.
    r7 = load("R7_regularised_writer/data.csv")
    def at_tol():
        s = one(r7, source="synthetic", r=32, family="trained_AoA", reg="truncate")
        s = s[np.isclose(s.param, 1.22e-4)]
        if len(s) == 0:
            raise LookupError("tol 1.22e-4 not in the R7 grid")
        return float(s.coef_amplification.mean())
    check("amplification at tol 1.22e-4, trained-AoA r = 32", 6.4e3, at_tol, tol=0.15)


# ══════════════════════════════════════════════════════════════════════════
# Closed-form writer additivity
# ══════════════════════════════════════════════════════════════════════════
def additivity():
    d = load("R6_closed_form_writer/data.csv")
    cand = [c for c in d.columns if "additive" in c.lower()]
    if not cand:
        raise LookupError("no additive column in R6")
    col = cand[0]
    check("closed-form writer additive error, r = 16", 6.4e-15,
          lambda: float(one(d, r=16)[col].abs().max()), tol=0.5)
    check("closed-form writer additive error, r = 32", 8.7e-12,
          lambda: float(one(d, r=32)[col].abs().max()), tol=0.5)

    r7 = load("R7_regularised_writer/data.csv")
    check("additivity under regularisation", 1.7e-13,
          lambda: float(r7.additive_matches_direct.abs().max()), tol=0.5)


# ══════════════════════════════════════════════════════════════════════════
# Table 4 — regularised writer
# ══════════════════════════════════════════════════════════════════════════
def table4():
    h = load("R7_regularised_writer/data_headline.csv")
    d = load("R7_regularised_writer/data.csv")
    for r, vals in ((16, (0.0294, 0.0072, 0.0052)), (32, (0.548, 0.221, 0.124))):
        for fam, v in zip(("trained_AoA", "random", "optimised"), vals):
            check(f"Table 4 regularised 8-bit, {fam.replace('_','-')} r = {r}", v,
                  lambda f=fam, r=r: float(one(h, source="synthetic", r=r,
                                               family=f).q8.iloc[0]), tol=0.03)
    # the r = 32 interval the paper prints
    check("Table 4 CI lower, optimised r = 32", 0.111,
          lambda: float(one(h, source="synthetic", r=32,
                            family="optimised").q8_lo.iloc[0]), tol=0.05)
    check("Table 4 CI upper, optimised r = 32", 0.139,
          lambda: float(one(h, source="synthetic", r=32,
                            family="optimised").q8_hi.iloc[0]), tol=0.05)

    for fam, v in zip(("trained_AoA", "random", "optimised"), (84.0, 9.10, 0.188)):
        check(f"unregularised 8-bit, {fam.replace('_','-')} r = 32", v,
              lambda f=fam: float(one(h, source="synthetic", r=32,
                                      family=f).q8_at_machine_prec.iloc[0]), tol=0.03)

    for fam, v in zip(("trained_AoA", "random", "optimised"), (0.478, 0.206, 0.110)):
        def tik(f=fam):
            s = one(d, source="synthetic", r=32, family=f, reg="tikhonov",
                    context_length=64)
            return float(min(gmean(g.q8_iq) for _, g in s.groupby("param")))
        check(f"Table 4 Tikhonov 8-bit, {fam.replace('_','-')} r = 32", v, tik,
              tol=0.03)


# ══════════════════════════════════════════════════════════════════════════
# Gate D — calibrated error model
# ══════════════════════════════════════════════════════════════════════════
def gate_d():
    v = load("GateD_error_model/data_validation.csv")
    x = load("GateD_error_model/data_r_exponent.csv")
    base = dict(convention="perprompt_iq", bits=8, predictor="kappa_F")
    check("Gate D c (8-bit, kappa_F, per-prompt I/Q)", 3.2e-4,
          lambda: float(one(v, **base, split="in_sample").c.iloc[0]), tol=0.05)
    held = v[(v.convention == "perprompt_iq") & (v.bits == 8)
             & (v.predictor == "kappa_F") & (v.split != "in_sample")]
    check("Gate D worst held-out median |rel err|", 0.109,
          lambda: float(held.median_abs_rel_err.max()), tol=0.05)
    check("Gate D min held-out log-correlation", 0.998,
          lambda: float(held.log_corr.min()), tol=0.005)
    check("Gate D max held-out log-correlation", 1.000,
          lambda: float(held.log_corr.max()), tol=0.005)
    check("Gate D log-MSE, kappa_F, per-prompt I/Q", 0.0038,
          lambda: float(one(x, convention="perprompt_iq", bits=8,
                            predictor="kappa_F").log_mse.iloc[0]), tol=0.05)
    check("Gate D log-MSE, ||D^+||_F, per-prompt I/Q", 0.756,
          lambda: float(one(x, convention="perprompt_iq", bits=8,
                            predictor="pinv_frob").log_mse.iloc[0]), tol=0.05)


# ══════════════════════════════════════════════════════════════════════════
# Compressibility — synthetic (X4) against real GPT-2 (R3)
# ══════════════════════════════════════════════════════════════════════════
def compressibility():
    """The paper's arrows here are r = 16 -> r = 32 within the REAL GPT-2
    ensemble (R3), not synthetic -> real. Mean over all 12 layers x 24
    head groups at context length 128."""
    r3 = load("R3_real_activations/data.csv")

    def pick(col, r):
        s = r3[r3.r == r]
        if len(s) == 0:
            raise LookupError(f"no r = {r} rows")
        return float(s[col].mean())

    check("M99/r^2, real GPT-2, r = 16", 0.452,
          lambda: pick("M_99_over_r_squared", 16), tol=0.02)
    check("M99/r^2, real GPT-2, r = 32", 0.314,
          lambda: pick("M_99_over_r_squared", 32), tol=0.02)
    check("M90/r^2, real GPT-2, r = 16", 0.073,
          lambda: pick("M_90_over_r_squared", 16), tol=0.03)
    check("M90/r^2, real GPT-2, r = 32", 0.034,
          lambda: pick("M_90_over_r_squared", 32), tol=0.03)
    check("debiased effective rank, real GPT-2, r = 16", 14.0,
          lambda: pick("effective_rank_debiased", 16), tol=0.03)
    check("debiased effective rank, real GPT-2, r = 32", 21.3,
          lambda: pick("effective_rank_debiased", 32), tol=0.03)


# ══════════════════════════════════════════════════════════════════════════
# R13 — end-to-end, Table 5 and the bit-depth flatness
# ══════════════════════════════════════════════════════════════════════════
def r13():
    a = load("R13_end_to_end_K_sweep/data_agg.csv")
    cells = [(16, 16, 0.3244), (16, 64, 0.6672), (16, 256, 0.8386),
             (16, 1024, 0.9330), (32, 1024, 0.2666)]
    for K, M, v in cells:
        check(f"R13 optical accuracy, K = {K}, M = {M}, 8 bit", v,
              lambda K=K, M=M: float(one(a, K=K, M=M, bits_label="8",
                                         **{"mode": "optical"}).acc_logit.iloc[0]),
              tol=0.03)
    for bl, v in (("8", 0.3245), ("6", 0.3263), ("none", 0.3287)):
        check(f"R13 bit-depth flatness, K = 16, M = 16, {bl}", v,
              lambda bl=bl: float(one(a, K=16, M=16, bits_label=bl,
                                      **{"mode": "optical"}).acc_logit.iloc[0]),
              tol=0.03)


# ══════════════════════════════════════════════════════════════════════════
# X6 — resources
# ══════════════════════════════════════════════════════════════════════════
def x6():
    d = load("X6_resources/data.csv")
    cand = [c for c in d.columns
            if "mac" in c.lower() or "multiply" in c.lower() or "flop" in c.lower()]

    def macs(r):
        if not cand:
            raise LookupError("no MAC/FLOP column in X6_resources/data.csv "
                              "(writer cost is stated in the paper only)")
        return float(one(d, r=r)[cand[0]].iloc[0])

    check("writer cost, r = 16 [MACs]", 262144, lambda: macs(16))
    check("writer cost, r = 32 [MACs]", 1048576, lambda: macs(32))
    check("O/E/O conversions per token per block", 2,
          lambda: float(d.oeo_per_token_per_block.iloc[0]))
    check("O/E/O conversions per token, whole model", 28,
          lambda: float(d.oeo_per_token_total_model.iloc[0]))


# ══════════════════════════════════════════════════════════════════════════
# Integrity guards -- these must hold for the released tree to be trustworthy
# ══════════════════════════════════════════════════════════════════════════
def integrity():
    d = pd.read_csv(RES / "R12_calibrated_objective" / "data.csv")
    check("R12 non-physical rows are flagged excluded", True,
          lambda: bool(d.loc[d.family == "random", "excluded"].all()))
    check("R12 no unflagged row has throughput_B > 1", True,
          lambda: bool((d.loc[~d.excluded.astype(bool), "throughput_B"] <= 1.0).all()))
    for n in ("R12_calibrated_objective", "R14_mu_robust"):
        check(f"{n} carries NON_REPRODUCIBLE.md", True,
              lambda n=n: (RES / n / "NON_REPRODUCIBLE.md").exists())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    if not RES.exists():
        print(f"results tree not found at {RES}", file=sys.stderr)
        return 2

    for fn in (x1, x3, table2, amplification, additivity, table4, gate_d,
               compressibility, r13, x6, integrity):
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            rows.append((f"[{fn.__name__}] whole group", "-", "-", MISSING,
                         f"{type(e).__name__}: {e}"))

    w = max(len(r[0]) for r in rows) + 2
    print(f"\n{'claim'.ljust(w)}{'paper':>13}  {'from CSV':>13}  status")
    print("-" * (w + 46))
    for claim, want, got, status, note in rows:
        fw = f"{want:.6g}" if isinstance(want, (int, float)) and not isinstance(want, bool) else str(want)
        fg = f"{got:.6g}" if isinstance(got, (int, float)) and not isinstance(got, bool) else str(got)
        line = f"{claim.ljust(w)}{fw:>13}  {fg:>13}  {status}"
        if status != PASS or args.verbose:
            line += f"   {note}"
        print(line)

    n_pass = sum(r[3] == PASS for r in rows)
    n_fail = sum(r[3] == FAIL for r in rows)
    n_miss = sum(r[3] == MISSING for r in rows)
    print("-" * (w + 46))
    print(f"{len(rows)} checks: {n_pass} PASS, {n_fail} FAIL, {n_miss} {MISSING}")
    if n_miss:
        print(f"\n{MISSING} means the number is in the paper but could not be "
              f"re-derived from released data:")
        for claim, _, _, status, note in rows:
            if status == MISSING:
                print(f"  - {claim}: {note}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
