"""T5 -- nonlinear readout budget.  ANALYTICAL. No data, no fitting, no sim.

QUESTION. Can the third-order term be read out, and with WHICH electronics and
at WHAT drive power? The deliverable is a feasible region, not a single verdict.

WHERE THE THIRD ORDER COMES FROM. Not a bulk optical Kerr medium. In this
system the cubic term is an INTERMODULATION product of an electronic
nonlinearity -- a detector diode or an amplifier driven near compression. The
governing figure of merit is therefore the third-order intercept IIP3, and the
whole problem is a standard RF intermodulation budget rather than a
photonics-style gamma|u|^2 calculation.

For a memoryless nonlinearity y = a1 x + a3 x^3 driven at per-tone power P_in,
the third-order product sits at

    P_IM3 = 3 P_in - 2 IIP3        (all dBm)

so its level RELATIVE to the wanted linear term is

    P_IM3 - P_in = 2 (P_in - IIP3)  dBc

which is the quantity that decides everything downstream. The amplitude ratio
of cubic to linear field is b/a = 10^((P_in - IIP3)/10).

THE SQUEEZE, AND IT BINDS FROM BOTH SIDES.
  * too little drive -> the IM3 product falls below the receiver noise floor;
  * too much drive   -> the element compresses, higher odd orders (5th, 7th)
    stop being negligible and the clean cubic model is no longer valid.
The usable window is bounded above by P_1dB ~ IIP3 - 9.6 dB. This is the
classic spurious-free-dynamic-range squeeze, SFDR = (2/3)(IIP3 - MDS).

STILL REQUIRED: A REFERENCE. Square-law detection of u + (cubic) gives only
even powers -- |u|^2, |u|^4, |u|^6 -- with no isolated cubic term. Interference
with a reference r rescues the odd order as 2Re[r* L3]. That part of the
argument is unchanged by the nonlinearity being electronic; what changes is how
its magnitude is parameterised.

ARCHITECTURAL CONSEQUENCE, worth stating plainly. A diode or amplifier
nonlinearity acts AFTER detection. Section 7.2 of the proposal distinguishes a
"detected" branch (products from square-law detection, optical-to-electronic
conversion at every block boundary) from a "field-preserving" branch (products
formed in a nonlinear medium before detection, permitting cascading). Sourcing
the cubic term from a diode places it firmly in the DETECTED branch: it is
cheap, but it forfeits the cascading advantage the chi(3) medium existed to
provide. The upside is that no exotic element need be fabricated at all -- the
detector diode already produces IM3, so the question becomes whether the
existing chain's IM3 is large enough to USE, which is a characterisation
measurement rather than a materials search.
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
KTB_DBM_PER_HZ = -174.0                 # kT at 290 K, dBm/Hz
P1DB_BELOW_IIP3 = 9.6                   # standard third-order relation

# --- sweep axes -------------------------------------------------------------
# IIP3 spans a Schottky detector diode (low) through a linear driver amp (high).
IIP3_DBM = (-10.0, 0.0, 10.0, 20.0, 30.0)
PIN_DBM = (-40.0, -30.0, -20.0, -10.0, 0.0)     # per-tone drive
NF_DB = (3.0, 5.0, 10.0)                        # 5.0 is the measured chain
BW_HZ = (1e5, 1e6, 1e7)                         # 1e6 is the measured chain
ADC_BITS = (12, 14, 16)                         # 12/16 are the measured chain

SNR_MARGIN_DB = 10.0        # how far the IM3 product must clear the floor
CONTRAST = 1.0              # cubic term must reach parity with the quadratic

# Measured configuration of the existing chain, for reference points.
MEASURED = {"NF_dB": 5.0, "B_Hz": 1e6, "adc_bits": 16, "P_TX_dBm": 10.0,
            "source": "Indoor Experiment/experiments/Electronics Chain "
                      "Experiment/mcu_head_results.json::rx_cfg",
            "measured_chain_snr_dB": 101.86}


def adc_snr_dB(bits):
    return 6.02 * bits + 1.76


def evaluate_point(iip3, pin, nf, bw, bits):
    """One (element, drive, receiver) combination."""
    floor = KTB_DBM_PER_HZ + 10 * math.log10(bw) + nf      # MDS, dBm
    p_im3 = 3 * pin - 2 * iip3                             # dBm
    snr_im3 = p_im3 - floor                                # dB
    b_over_a = 10 ** ((pin - iip3) / 10.0)                 # amplitude ratio

    p1db = iip3 - P1DB_BELOW_IIP3
    compressed = pin > p1db

    # Reference field needed for the cubic term to reach `CONTRAST` against the
    # quadratic term, and the dynamic range that costs (see the derivation in
    # the module docstring of the previous revision, retained in the summary).
    rho = CONTRAST / (2 * b_over_a) if b_over_a > 0 else math.inf
    frac_mod = (2 * b_over_a / rho) if rho not in (0, math.inf) else 0.0
    need_dr = -10 * math.log10(frac_mod) if frac_mod > 0 else math.inf

    sfdr = (2.0 / 3.0) * (iip3 - floor)

    snr_ok = snr_im3 >= SNR_MARGIN_DB
    dr_ok = need_dr <= adc_snr_dB(bits)
    return {
        "IIP3_dBm": iip3, "P_in_dBm": pin, "NF_dB": nf, "B_Hz": bw,
        "adc_bits": bits, "noise_floor_dBm": floor, "P_IM3_dBm": p_im3,
        "SNR_IM3_dB": snr_im3, "IM3_below_carrier_dBc": p_im3 - pin,
        "b_over_a": b_over_a, "P_1dB_dBm": p1db, "in_compression": compressed,
        "required_reference_ratio": rho, "required_dynamic_range_dB": need_dr,
        "adc_snr_dB": adc_snr_dB(bits), "SFDR_dB": sfdr,
        "snr_ok": snr_ok, "dynamic_range_ok": dr_ok,
        "feasible": bool(snr_ok and dr_ok and not compressed),
        "limiting_factor": (
            "compression -- cubic model invalid" if compressed else
            "IM3 below noise floor" if not snr_ok else
            "converter dynamic range" if not dr_ok else "none"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--outdir", default=str(REPO / "results" / "codesign"))
    args = ap.parse_args()
    outdir = pathlib.Path(args.outdir) / "T5_readout_budget"

    rows = [evaluate_point(*c) for c in
            itertools.product(IIP3_DBM, PIN_DBM, NF_DB, BW_HZ, ADC_BITS)]

    print("=" * 78)
    print("T5 -- nonlinear readout budget   (analytical, RF intermodulation)")
    print("=" * 78)
    print("  Third order = INTERMODULATION from a diode/amplifier, not a Kerr")
    print("  medium. Figure of merit is IIP3.   P_IM3 = 3*P_in - 2*IIP3 [dBm]")
    print()
    print("  Bounded from BOTH sides: too little drive -> IM3 under the noise")
    print("  floor; too much -> compression and the cubic model breaks.")
    print()

    # Slice at the measured receiver so the table is readable.
    m = [r for r in rows if r["NF_dB"] == MEASURED["NF_dB"]
         and r["B_Hz"] == MEASURED["B_Hz"] and r["adc_bits"] == MEASURED["adc_bits"]]
    floor = m[0]["noise_floor_dBm"]
    print(f"  At the MEASURED chain (NF {MEASURED['NF_dB']:.0f} dB, "
          f"B {MEASURED['B_Hz']:.0e} Hz, {MEASURED['adc_bits']}-bit): "
          f"noise floor {floor:.1f} dBm")
    print()
    print(f"  {'IIP3':>6s} {'P_in':>6s} {'P_IM3':>8s} {'dBc':>6s} "
          f"{'SNR':>7s} {'needDR':>8s}  verdict")
    print("  " + "-" * 72)
    for r in sorted(m, key=lambda r: (r["IIP3_dBm"], r["P_in_dBm"])):
        v = "FEASIBLE" if r["feasible"] else r["limiting_factor"]
        print(f"  {r['IIP3_dBm']:6.0f} {r['P_in_dBm']:6.0f} "
              f"{r['P_IM3_dBm']:8.1f} {r['IM3_below_carrier_dBc']:6.1f} "
              f"{r['SNR_IM3_dB']:7.1f} {r['required_dynamic_range_dB']:8.1f}  {v}")
    print()

    feas = [r for r in rows if r["feasible"]]
    print("=" * 78)
    print(f"  {len(feas)} of {len(rows)} swept combinations are feasible")
    if feas:
        best = min(feas, key=lambda r: r["IIP3_dBm"])
        print(f"  lowest IIP3 that works anywhere in the sweep: "
              f"{best['IIP3_dBm']:.0f} dBm "
              f"(P_in {best['P_in_dBm']:.0f} dBm, NF {best['NF_dB']:.0f} dB, "
              f"B {best['B_Hz']:.0e}, {best['adc_bits']}-bit)")
        at_meas = [r for r in feas if r["NF_dB"] == MEASURED["NF_dB"]
                   and r["B_Hz"] == MEASURED["B_Hz"]
                   and r["adc_bits"] == MEASURED["adc_bits"]]
        print(f"  feasible at the measured chain: {len(at_meas)} combinations"
              + (f", lowest IIP3 {min(r['IIP3_dBm'] for r in at_meas):.0f} dBm"
                 if at_meas else " -- NONE"))
    lim = {}
    for r in rows:
        if not r["feasible"]:
            lim[r["limiting_factor"]] = lim.get(r["limiting_factor"], 0) + 1
    print(f"  what blocks the rest: {lim}")
    print("=" * 78)

    summary = {
        "experiment": "T5_readout_budget",
        "status": "ran",
        "kind": "analytical -- RF intermodulation budget, no data or simulation",
        "physical_basis": {
            "origin_of_third_order": (
                "intermodulation in an electronic nonlinearity (detector diode "
                "or amplifier near compression), NOT a bulk optical Kerr "
                "medium. Figure of merit is IIP3."),
            "relation": "P_IM3 = 3*P_in - 2*IIP3 (dBm); IM3 relative level = "
                        "2*(P_in - IIP3) dBc",
            "amplitude_ratio": "b/a = 10^((P_in - IIP3)/10)",
            "compression_bound": f"P_1dB ~ IIP3 - {P1DB_BELOW_IIP3} dB; above "
                                 "it the cubic model is invalid",
            "sfdr": "SFDR = (2/3)(IIP3 - MDS)",
            "reference_still_required": (
                "square-law detection yields only even powers, so a reference "
                "field is still needed to rescue the odd order as 2Re[r* L3]. "
                "The reference argument is unchanged; only the "
                "parameterisation of the cubic magnitude changes."),
            "isolation_from_the_linear_beat": (
                "2Re[r* L1X] scales with r exactly as the wanted term does, so "
                "amplitude cannot separate them -- separation is by frequency, "
                "which makes this dependent on T4's carrier plan."),
        },
        "architectural_consequence": (
            "A diode or amplifier nonlinearity acts AFTER detection, placing "
            "the cubic term in the 'detected' branch of section 7.2. It "
            "forfeits the cascading advantage the field-preserving chi(3) "
            "medium was introduced to provide. The compensating upside is that "
            "no exotic element need be fabricated: the detector diode already "
            "generates IM3, so the open question becomes whether the EXISTING "
            "chain's IM3 is usable -- a characterisation measurement on "
            "hardware that exists, not a materials search."),
        "sweep_axes": {
            "IIP3_dBm": list(IIP3_DBM), "P_in_dBm": list(PIN_DBM),
            "NF_dB": list(NF_DB), "BW_Hz": list(BW_HZ),
            "adc_bits": list(ADC_BITS),
        },
        "criteria": {"snr_margin_dB": SNR_MARGIN_DB, "contrast": CONTRAST,
                     "feasible": "SNR_IM3 >= margin AND dynamic range within "
                                 "the converter AND not in compression"},
        "measured_reference_chain": MEASURED,
        "n_feasible": len(feas), "n_total": len(rows),
        "blocked_by": lim,
        "assumed_vs_measured": {
            "measured_in_this_project": [
                "receiver chain NF 5 dB, B 1 MHz, ADC 12/16-bit, chain SNR "
                "101.9 dB, P_TX 10 dBm (Electronics Chain Experiment)",
                "engine geometry 28 GHz, 32x32, 171.4 mm aperture, intensity "
                "detection (STANDARDS.md)",
            ],
            "swept_because_unknown": [
                "IIP3 of whichever element supplies the third order -- no "
                "value for the intended part exists in this project",
                "drive power at that element",
            ],
            "not_modelled": [
                "frequency dependence of IIP3 at 28 GHz",
                "the multi-carrier case: IIP3 is a two-tone convention, and T "
                "simultaneous carriers raise the intermodulation count sharply "
                "(this is T4's inventory)",
                "conversion loss and impedance match of the nonlinear element",
            ],
        },
        "caveats": [
            "IIP3 is a small-signal two-tone figure. Near compression it is "
            "not predictive, which is precisely the region where the IM3 "
            "product is largest -- hence the compression flag rather than "
            "extrapolation into it.",
            "the chain SNR of 101.9 dB was measured for a localisation task "
            "and is used here as available dynamic range. An identification, "
            "not a measurement of this readout.",
            "T4 has not run, so collision-free placement of the third-order "
            "beat is assumed, not established.",
        ],
        "budget_s": BUDGET_S,
        "config_fingerprint": contract.config_fingerprint(
            experiment="T5", iip3=list(IIP3_DBM), pin=list(PIN_DBM),
            nf=list(NF_DB), bw=list(BW_HZ), bits=list(ADC_BITS),
            margin=SNR_MARGIN_DB, contrast=CONTRAST),
        "provenance": contract.provenance(),
    }

    contract.write_outputs(outdir, "T5_readout_budget", rows, summary)
    print(f"\n  wrote {outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
