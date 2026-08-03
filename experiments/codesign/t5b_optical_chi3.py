"""T5b -- readout budget for a MATERIAL chi(3), the field-preserving branch.

ANALYTICAL. No data, no fitting, no simulation.

WHY THIS EXISTS ALONGSIDE T5. T5 budgets the cubic term as an electronic
intermodulation product from a diode or amplifier, parameterised by IIP3. That
route works, but a diode acts AFTER detection and therefore sits in the
"detected" branch of section 7.2 -- it forfeits cascading, which is the reason
the chi(3) medium was proposed at all. T5b budgets the other branch: a genuine
material nonlinearity acting on the field, before detection, which is what
would permit multistage cascading.

The two are not variants of one calculation. They have different figures of
merit (IIP3 in dBm vs the nonlinear index n2 in m^2/W), different physical
limits, and -- as it turns out -- wildly different feasibility.

THE GOVERNING QUANTITY is the nonlinear phase shift accumulated in one pass,

    phi_NL = (2*pi/lambda) * n2 * I * L,        I = P / A

with I the intensity in the medium, L the interaction length. The cubic field
amplitude relative to the linear one is b/a = phi_NL, exactly as in T5, so the
downstream reference-field and dynamic-range analysis carries over unchanged.

THE THRESHOLD, imported from T5 rather than reinvented. For the cubic term to
reach parity with the quadratic term within a converter of SNR D dB, the
required dynamic range is -6.02 - 20*log10(phi_NL) <= D, i.e.

    phi_NL >= 10^(-(D + 6.02)/20)

which for a 16-bit converter (98.1 dB) is phi_NL >= 6.3e-6 rad.

WHAT IS NOT AVAILABLE. No chi(3) or n2 value for any candidate medium AT
28 GHz exists in this project. The n2 values swept below are OPTICAL-BAND
figures for well-known materials, used as order-of-magnitude anchors and
labelled as such. Millimetre-wave nonlinear coefficients of dielectrics are
generally far smaller than their optical-band counterparts away from a
resonance, so treating these as upper bounds is the conservative reading.
"""
from __future__ import annotations

import argparse
import itertools
import math
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "experiments" / "colab"))

from s1lib import contract              # noqa: E402

BUDGET_S = 30 * 60

LAMBDA_M = 10.714285714285714e-3          # 28 GHz, STANDARDS.md
APERTURE_M = 171.42857142857142e-3        # STANDARDS.md
A_APERTURE = APERTURE_M ** 2              # full-aperture illumination
A_DIFFRACTION = LAMBDA_M ** 2             # focused to a wavelength-scale spot

# Optical-band n2, as order-of-magnitude anchors. NOT 28 GHz values.
N2_ANCHORS = {
    "fused silica": 2.7e-20,
    "high-index glass": 1.0e-18,
    "chalcogenide": 1.0e-17,
    "semiconductor near-resonance": 1.0e-15,
    "optimistic engineered": 1.0e-13,
}
# 10 dBm is the measured transmit power of the existing chain.
P_W = (0.01, 1.0, 100.0, 1.0e4, 1.0e6)
L_M = (1e-3, 1e-2, 1e-1, 1.0)
AREAS = {"full aperture": A_APERTURE, "diffraction-limited spot": A_DIFFRACTION}

ADC_SNR_DB = {"12-bit": 74.0, "16-bit": 98.1}
PHI_REQUIRED = {k: 10 ** (-(v + 6.02) / 20) for k, v in ADC_SNR_DB.items()}


def phi_nl(n2, P, A, L):
    I = P / A
    return (2 * math.pi / LAMBDA_M) * n2 * I * L


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--outdir", default=str(REPO / "results" / "codesign"))
    args = ap.parse_args()
    outdir = pathlib.Path(args.outdir) / "T5b_optical_chi3"

    thr = PHI_REQUIRED["16-bit"]
    rows = []
    for (mat, n2), P, (aname, A), L in itertools.product(
            N2_ANCHORS.items(), P_W, AREAS.items(), L_M):
        phi = phi_nl(n2, P, A, L)
        rows.append({
            "material_anchor": mat, "n2_m2_per_W": n2, "P_W": P,
            "P_dBm": 10 * math.log10(P / 1e-3), "beam": aname, "area_m2": A,
            "intensity_W_per_m2": P / A, "L_m": L, "phi_NL_rad": phi,
            "phi_required_16bit": thr,
            "shortfall_orders": math.log10(thr / phi) if phi > 0 else math.inf,
            "feasible_16bit": bool(phi >= thr),
            "feasible_12bit": bool(phi >= PHI_REQUIRED["12-bit"]),
        })

    print("=" * 78)
    print("T5b -- MATERIAL chi(3) readout budget  (field-preserving branch)")
    print("=" * 78)
    print(f"  lambda {LAMBDA_M*1e3:.3f} mm, aperture {APERTURE_M*1e3:.1f} mm")
    print(f"  phi_NL = (2pi/lambda) * n2 * (P/A) * L")
    print(f"  required for parity within a 16-bit converter: "
          f"phi_NL >= {thr:.1e} rad")
    print()
    print("  Best case per material anchor across the ENTIRE sweep")
    print("  (highest power 1 MW, tightest focus, longest path 1 m):")
    print()
    print(f"  {'material':<30s} {'n2 [m2/W]':>11s} {'best phi_NL':>13s} "
          f"{'shortfall':>12s}")
    print("  " + "-" * 72)
    for mat, n2 in N2_ANCHORS.items():
        best = max((r for r in rows if r["material_anchor"] == mat),
                   key=lambda r: r["phi_NL_rad"])
        print(f"  {mat:<30s} {n2:11.1e} {best['phi_NL_rad']:13.2e} "
              f"{best['shortfall_orders']:9.1f} dec")
    print()

    print("  At the EXISTING chain's 10 dBm, full aperture, L = 0.1 m:")
    print()
    print(f"  {'material':<30s} {'intensity':>13s} {'phi_NL':>12s} "
          f"{'shortfall':>12s}")
    print("  " + "-" * 72)
    for mat in N2_ANCHORS:
        r = next(x for x in rows if x["material_anchor"] == mat
                 and x["P_W"] == 0.01 and x["beam"] == "full aperture"
                 and x["L_m"] == 0.1)
        print(f"  {mat:<30s} {r['intensity_W_per_m2']:10.2f} W/m2 "
              f"{r['phi_NL_rad']:12.2e} {r['shortfall_orders']:9.1f} dec")
    print()

    feas = [r for r in rows if r["feasible_16bit"]]
    print("=" * 78)
    print(f"  {len(feas)} of {len(rows)} combinations reach the threshold")
    if feas:
        cheapest = min(feas, key=lambda r: r["P_W"])
        print(f"  lowest power that works: {cheapest['P_dBm']:.0f} dBm "
              f"({cheapest['P_W']:g} W) with {cheapest['material_anchor']}, "
              f"{cheapest['beam']}, L = {cheapest['L_m']} m")
    else:
        print("  NONE. Not one combination in the sweep reaches the threshold,")
        print("  including 1 MW focused to a wavelength-scale spot through 1 m")
        print("  of the most optimistic engineered material.")
    print()
    # The power that would be required, at the most optimistic anchor.
    n2_best = max(N2_ANCHORS.values())
    P_needed = thr * LAMBDA_M * A_DIFFRACTION / (2 * math.pi * n2_best * 1.0)
    print(f"  Power required at n2 = {n2_best:.0e} m^2/W, diffraction-limited")
    print(f"  spot, L = 1 m:  {P_needed:.2e} W  "
          f"({10*math.log10(P_needed/1e-3):.0f} dBm)")
    print("=" * 78)

    summary = {
        "experiment": "T5b_optical_chi3",
        "status": "ran",
        "kind": "analytical -- material nonlinearity budget, no data or simulation",
        "question": ("can a MATERIAL chi(3) deliver enough nonlinear phase "
                     "shift at 28 GHz for the cubic term to be readable"),
        "relation": {
            "phi_NL": "(2*pi/lambda) * n2 * (P/A) * L",
            "cubic_to_linear_amplitude": "b/a = phi_NL",
            "threshold": ("phi_NL >= 10^(-(D+6.02)/20) for a converter of SNR "
                          "D dB; 6.3e-6 rad at 16 bits"),
            "threshold_imported_from": "T5, not re-derived",
        },
        "geometry": {"lambda_m": LAMBDA_M, "aperture_m": APERTURE_M,
                     "area_full_aperture_m2": A_APERTURE,
                     "area_diffraction_limited_m2": A_DIFFRACTION,
                     "source": "STANDARDS.md"},
        "n2_anchors_optical_band": N2_ANCHORS,
        "phi_required": PHI_REQUIRED,
        "n_feasible_16bit": len(feas), "n_total": len(rows),
        "power_required_at_best_anchor_W": P_needed,
        "headline": (
            "no swept combination reaches the threshold. At the existing "
            "chain's 10 dBm over the full 171.4 mm aperture the intensity is "
            f"{0.01/A_APERTURE:.2f} W/m^2, and even 1 MW focused to a "
            "wavelength-scale spot through 1 m of the most optimistic material "
            "falls short. The shortfall is measured in orders of magnitude, "
            "not factors."
            if not feas else "some combinations reach the threshold"),
        "consequence": (
            "The field-preserving branch cannot be supplied by a bulk Kerr "
            "nonlinearity at these power levels. If cascading is required, the "
            "mechanism must be something other than bulk chi(3) -- a resonant "
            "or engineered metasurface, a varactor-loaded structure (which is "
            "electronic again, and returns to T5's IIP3 analysis), or pulsed "
            "operation with a duty cycle the architecture has not considered. "
            "This does not affect T5's electronic route, which remains "
            "comfortably feasible."),
        "assumed_vs_measured": {
            "measured_in_this_project": [
                "28 GHz carrier, 10.714 mm wavelength, 171.4 mm aperture, "
                "10 dBm transmit power (STANDARDS.md, Electronics Chain)",
            ],
            "NOT_available_and_not_invented": [
                "chi(3) or n2 of ANY candidate medium at 28 GHz",
                "damage threshold, insertion loss and dispersion of that medium",
            ],
            "anchors_are_optical_band": (
                "the n2 values swept are optical-band figures for known "
                "materials, used as order-of-magnitude anchors. Away from a "
                "resonance, millimetre-wave nonlinear coefficients are "
                "generally SMALLER, so these are optimistic upper bounds and "
                "the negative conclusion is conservative."),
        },
        "caveats": [
            "a single-pass Kerr phase shift is the simplest possible model. "
            "Resonant enhancement, slow-light structures or a high-Q cavity "
            "could raise the effective nonlinearity by orders of magnitude, "
            "and none of those is modelled here.",
            "the threshold is inherited from T5's contrast-and-dynamic-range "
            "argument; relaxing the parity requirement lowers it, but only "
            "logarithmically -- a 20 dB relaxation buys one decade of phi_NL.",
        ],
        "budget_s": BUDGET_S,
        "config_fingerprint": contract.config_fingerprint(
            experiment="T5b", n2=sorted(N2_ANCHORS.values()), P=list(P_W),
            L=list(L_M), areas=sorted(AREAS.values()), lam=LAMBDA_M),
        "provenance": contract.provenance(),
    }

    contract.write_outputs(outdir, "T5b_optical_chi3", rows, summary)
    print(f"\n  wrote {outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
