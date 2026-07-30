"""Quantiser conventions -- pinned here because they are load-bearing.

HANDOFF.md item 3 listed the bit-depth convention as a cosmetic pre-submission
chore. It is not. Round 4's Finding-3 correction shows the governing quantity
depends on which convention the hardware implements:

  * PER-PROMPT RESCALED. One gain per prompt, full scale = max|m| for that
    prompt. The realisation error is then RELATIVE and absolute dictionary gain
    cancels, so the scale-invariant Frobenius condition number
    kappa_F = ||D||_F * ||D^+||_F governs.
  * FIXED RANGE. One hardware full scale for every prompt. The error stops being
    relative, and the scale-DEPENDENT ||m||/||S|| returns as the governing
    quantity -- which would make R8's objective correct after all.

Both are implemented so R12 can optimise under each and the paper can state
which hardware assumption its design rule assumes.

Every convention records, in summary.json:
  bits per component, allocation between real and imaginary parts, whether the
  scale is per-prompt or fixed, and what the full-scale reference is.
"""
from __future__ import annotations

import numpy as np

SPECS = {
    "perprompt_iq": dict(
        allocation="real and imaginary quantised separately, b bits each",
        scale="per prompt", full_scale="max|m| over that prompt's coefficients",
        signed=True, note="= run_R6.py / R7 primary convention"),
    "perprompt_ap": dict(
        allocation="amplitude and phase quantised separately, b bits each",
        scale="per prompt",
        full_scale="max|m| for amplitude; [-pi, pi) for phase",
        signed=False, note="= X3b / R1 convention"),
    "fixedrange_iq": dict(
        allocation="real and imaginary quantised separately, b bits each",
        scale="fixed, sized to the dictionary",
        full_scale="max|m| over a disjoint calibration ensemble",
        signed=True,
        note="one hardware DAC range for all prompts, but the range is CHOSEN "
             "after seeing the dictionary. Gate D found this behaves almost "
             "exactly like per-prompt rescaling, because sizing the rail to the "
             "ensemble cancels dictionary gain just as a per-prompt gain does. "
             "It differs only to the extent that |m| varies BETWEEN prompts."),
    "fixedrange_abs": dict(
        allocation="real and imaginary quantised separately, b bits each",
        scale="fixed, independent of the dictionary",
        full_scale="a hardware rail in absolute units, times ||S||",
        signed=True,
        note="the genuinely scale-DEPENDENT case: a fixed voltage rail that was "
             "specified before the dictionary existed. A dictionary needing "
             "|m| > rail CLIPS, so ||D^+||_F becomes a hard constraint rather "
             "than a soft cost. This is the only convention under which R8's "
             "scale-dependent objective can be the right one."),
}


def quantise(m: np.ndarray, bits: int, convention: str, full_scale=None):
    """Quantise a coefficient vector under one of the pinned conventions.

    `full_scale` is required for fixedrange_iq and ignored otherwise.
    """
    if convention == "perprompt_iq":
        lv = 2 ** (bits - 1) - 1
        sc = max(np.abs(m).max(), 1e-300)
        return (np.round(m.real / sc * lv) + 1j * np.round(m.imag / sc * lv)) * sc / lv

    if convention == "perprompt_ap":
        lv = 2 ** bits - 1
        a, ph = np.abs(m), np.angle(m)
        amax = max(a.max(), 1e-300)
        aq = np.round(a / amax * lv) / lv * amax
        pq = np.round((ph + np.pi) / (2 * np.pi) * lv) / lv * 2 * np.pi - np.pi
        return aq * np.exp(1j * pq)

    if convention in ("fixedrange_iq", "fixedrange_abs"):
        if full_scale is None:
            raise ValueError(f"{convention} needs an explicit full_scale")
        lv = 2 ** (bits - 1) - 1
        sc = max(float(full_scale), 1e-300)
        q = (np.round(np.clip(m.real / sc, -1, 1) * lv)
             + 1j * np.round(np.clip(m.imag / sc, -1, 1) * lv)) * sc / lv
        return q

    raise ValueError(convention)


def ensemble_full_scale(ms) -> float:
    """Full-scale reference for the fixed-range DAC: sized for the worst prompt
    in the calibration ensemble, which is what a real design would do."""
    return float(max(np.abs(m).max() for m in ms))
