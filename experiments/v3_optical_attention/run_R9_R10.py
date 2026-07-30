"""R9 -- HANDOFF section 2 at matched tolerance and precision.
R10 -- Throughput audit (reporting only; loss modelling deliberately deferred).

Also corrects R7's real-arm interval: the five "seeds" there reuse the same
deterministic prompt set, so the seed-to-seed CI collapsed to zero width. Real
variability lives across LAYERS, so the real arm is re-reported with the
across-layer spread instead. A zero-width interval that reflects no resampling
is worse than saying what was and was not varied.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from scipy.io import loadmat

import v3_py as V

R7DIR = V.RESULTS_ROOT / "R7_regularised_writer"
FAMS = ["trained_AoA", "random", "optimised"]


def fix_real_intervals():
    df = pd.read_csv(R7DIR / "data.csv")
    hdf = pd.read_csv(R7DIR / "data_headline.csv")
    rows = []
    for r in (16, 32):
        for fam in FAMS:
            s = df[(df.source == "real") & (df.r == r) & (df.family == fam) &
                   (df.reg == "truncate") & (df.context_length == 64)]
            if not len(s):
                continue
            g = s.groupby("param").q8_iq.mean()
            tol = g.idxmin()
            per_layer = s[s.param == tol].groupby("layer").q8_iq.mean().values
            m, lo, hi = V.geo_mean_ci(per_layer)
            rows.append(dict(source="real", r=r, family=fam, best_tol=float(tol),
                             q8=m, q8_lo=lo, q8_hi=hi, n_layers=len(per_layer),
                             layer_min=float(per_layer.min()),
                             layer_max=float(per_layer.max())))
    fixed = pd.DataFrame(rows)
    fixed.to_csv(R7DIR / "data_real_layer_spread.csv", index=False)
    print("=== R7 real arm, spread across LAYERS (not seeds) ===")
    print(fixed.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    return fixed


def r9():
    print("\n" + "=" * 78)
    print("R9 -- HANDOFF section 2: does conditioning optimisation bring r=32")
    print("      amplification into the r=16 range, at matched tolerance?")
    print("=" * 78)
    dd = pd.read_csv(R7DIR / "data_dictionaries.csv")
    hd = pd.read_csv(R7DIR / "data_headline.csv")
    hd = hd[hd.source == "synthetic"]

    rows = []
    for r in (16, 32):
        for fam in FAMS:
            d = dd[(dd.r == r) & (dd.family == fam)].iloc[0]
            h = hd[(hd.r == r) & (hd.family == fam)].iloc[0]
            rows.append(dict(
                r=r, family=fam,
                cond=d["cond"], sigma_max=d.sigma_max, sigma_min=d.sigma_min,
                D_frob_sq=d.D_frob_sq,
                amp_machine_prec=d.pinv_frob_over_r,
                amp_at_operating_tol=h.amp, operating_tol=h.best_tol,
                q8_min=h.q8, residual_at_tol=h.residual,
                throughput_B=d.throughput_B, throughput_A=d.throughput_A))
    df = pd.DataFrame(rows)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4g}"))

    r16 = df[(df.r == 16)].amp_machine_prec
    lo16, hi16 = float(r16.min()), float(r16.max())
    o32 = df[(df.r == 32) & (df.family == "optimised")].iloc[0]
    t32 = df[(df.r == 32) & (df.family == "trained_AoA")].iloc[0]
    print(f"\n  r=16 amplification range (all families): {lo16:.0f} .. {hi16:.0f}")
    print(f"  r=32 optimised, machine precision       : {o32.amp_machine_prec:.0f} "
          f"({o32.amp_machine_prec/hi16:.0f}x above the r=16 range)")
    print(f"  r=32 trained-AoA, machine precision      : {t32.amp_machine_prec:.0f}")
    print(f"  -> optimisation improves r=32 amplification "
          f"{t32.amp_machine_prec/o32.amp_machine_prec:.0f}x vs trained-AoA")
    print(f"  r=32 optimised at operating tol {o32.operating_tol:g}: "
          f"amp {o32.amp_at_operating_tol:.0f}, 8-bit {o32.q8_min:.3f}")

    verdict = ("neither reading in HANDOFF section 2 verbatim: amplification does "
               "NOT fall into the r=16 range (~140-180); it lands at "
               f"{o32.amp_machine_prec:.0f}, {o32.amp_machine_prec/hi16:.0f}x above it. "
               "But it does not 'stay near 1e5' either -- it is "
               f"{t32.amp_machine_prec/o32.amp_machine_prec:.0f}x better than the "
               "trained-AoA stack. Combined with R7's regularisation the 8-bit "
               f"error at r=32 reaches {o32.q8_min:.3f}, so r=32 becomes usable "
               "through conditioning AND regularisation together, not either alone.")
    print("\n  VERDICT: " + verdict)

    out = V.RESULTS_ROOT / "R9_matched_tolerance"
    out.mkdir(parents=True, exist_ok=True)
    summary = dict(
        experiment="R9_matched_tolerance", status="ran",
        falsifier="(R9 is the HANDOFF section-2 question, not a falsifier test)",
        falsifier_triggered=None,
        config=dict(source="R7 dictionaries and headline, matched tolerance and "
                           "float64 precision", families=FAMS, r_list=[16, 32],
                    grid=128, note="grid 128 = X3/R6 convention; see Gate C for the "
                                   "grid-64 comparison"),
        results=dict(
            r16_amp_range_lo=lo16, r16_amp_range_hi=hi16,
            r32_optimised_amp=float(o32.amp_machine_prec),
            r32_trained_amp=float(t32.amp_machine_prec),
            improvement_vs_trained=float(t32.amp_machine_prec / o32.amp_machine_prec),
            ratio_to_r16_range=float(o32.amp_machine_prec / hi16),
            r32_optimised_q8_min=float(o32.q8_min),
            verdict=verdict),
        units={"amp": "dimensionless ||m||/||S||", "q8_min": "relative Frobenius"},
        runtime_s=0.0,
        notes=("R1's own table reported optimised r=32 amplification as WORSE than "
               "trained-AoA (7661 arithmetic / 6530 geometric vs 6023). That "
               "comparison was invalid for two independent reasons, both fixed "
               "here: R1's numbers were saturated against its own complex64 "
               "pseudo-inverse tolerance (Finding 1), and R1 evaluated at "
               "embedding grid 64 where the r=32 optimised operator is a "
               "materially different object -- Gate C measures 237% difference in "
               "pinv_frob between grid 64 and 128 at r=32, against 1% at r=16."),
    )
    V.write_outputs("R9_matched_tolerance", summary, df, None)
    return df


def r10(r9df):
    print("\n" + "=" * 78)
    print("R10 -- throughput audit (reporting only)")
    print("=" * 78)
    dd = pd.read_csv(R7DIR / "data_dictionaries.csv")
    t = dd[["r", "family", "throughput_B", "throughput_A", "D_frob_sq",
            "sigma_max", "coherence", "effective_rank"]].copy()
    t["thrB_rel_to_trained"] = np.nan
    for r in (16, 32):
        base = float(t[(t.r == r) & (t.family == "trained_AoA")].throughput_B.iloc[0])
        t.loc[t.r == r, "thrB_rel_to_trained"] = t.loc[t.r == r, "throughput_B"] / base
    print(t.to_string(index=False, float_format=lambda x: f"{x:.4g}"))

    spread = float(t.throughput_B.max() / t.throughput_B.min())
    print(f"\n  throughput_B spread across all families: {spread:.1f}x")
    for r in (16, 32):
        s = t[t.r == r]
        tr = float(s[s.family == 'trained_AoA'].throughput_B.iloc[0])
        op = float(s[s.family == 'optimised'].throughput_B.iloc[0])
        ct = float(s[s.family == 'trained_AoA'].coherence.iloc[0])
        co = float(s[s.family == 'optimised'].coherence.iloc[0])
        print(f"  r={r}: coherence {ct:.3f} -> {co:.3f} "
              f"({ct/co:.1f}x better) bought with throughput_B "
              f"{tr:.3f} -> {op:.3f} ({tr/op:.1f}x less energy retained)")

    out = V.RESULTS_ROOT / "R10_throughput_audit"
    out.mkdir(parents=True, exist_ok=True)
    summary = dict(
        experiment="R10_throughput_audit", status="ran",
        falsifier="(reporting only -- no hypothesis under test)",
        falsifier_triggered=None,
        config=dict(source="R7_regularised_writer/data_dictionaries.csv",
                    definition_B="||B||_F^2 / r",
                    definition_A="||A||_F^2 / M_cell"),
        results={f"throughput_B_r{int(row.r)}_{row.family}": float(row.throughput_B)
                 for _, row in t.iterrows()} |
                {f"throughput_A_r{int(row.r)}_{row.family}": float(row.throughput_A)
                 for _, row in t.iterrows()} |
                {"throughput_B_spread": spread},
        units={"throughput_B": "fraction of launched modal energy reaching the plane",
               "throughput_A": "mean per-cell energy reaching the readout modes"},
        runtime_s=0.0,
        notes=(
            "WHAT THIS IMPLIES: main_v3.tex section 3 assumption 1 states that "
            "insertion loss is not modelled and therefore not reported, and R1's "
            "objective (effective rank, mutual coherence) is scale-invariant. "
            "Those two facts together mean the optimiser could improve coherence "
            "by discarding optical energy at zero cost in its own objective, and "
            "the numbers here show it did: at r = 16 coherence improves 2.4x while "
            "throughput_B falls 4.7x. "
            "WHAT THIS DOES NOT IMPLY: nothing here is a loss model, an SNR budget "
            "or an energy figure, and none is added in this round -- that is a "
            "scoping decision for the author. The table states what was measured; "
            "whether a 4.7x throughput reduction is affordable depends on a link "
            "budget this programme has not built."),
    )
    V.write_outputs("R10_throughput_audit", summary, t, None)
    return t


if __name__ == "__main__":
    fix_real_intervals()
    d9 = r9()
    r10(d9)
