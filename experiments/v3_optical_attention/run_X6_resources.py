"""X6 -- Resource accounting, and X6b -- is frequency multiplexing still needed?

Straight bookkeeping, no simulation, using parameters established by X1-X5.

HONESTY RULE APPLIED THROUGHOUT. Every input is tagged with a `basis`:
    measured_Xn    -- came out of this programme's own experiments
    STANDARDS.md   -- fixed by the project's physical standard
    assumption     -- an engineering estimate, with the reasoning stated
No number is presented as measured when it is assumed. Where a quantity cannot
be pinned down without hardware that does not exist yet, the row says so rather
than inventing a value.

X6 emits one table. It says plainly where the optical path LOSES -- a section
that only reports wins will not be believed.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

import v3_py as V

# ── inputs, each with an explicit basis ──────────────────────────────────
IN = {
    # geometry / physics -- fixed by the project standard
    "lambda_mm":        (V.LAMBDA_MM, "mm", "STANDARDS.md §1"),
    "dx_mm":            (V.DX_MM, "mm", "STANDARDS.md §1"),
    "N_ap":             (32, "elements/side", "STANDARDS.md §2"),
    "M_cell":           (1024, "cells", "STANDARDS.md §2 (32x32)"),
    "aperture_mm":      (171.43, "mm", "STANDARDS.md §2"),
    "L_mm":             (40.0, "mm", "STANDARDS.md §4"),
    "K_side":           (3, "layers", "STANDARDS.md §4 / X3 config"),

    # measured by this programme
    "usable_modes_z120": (239, "modes", "measured_X1 (eps=0.05, z=100mm row)"),
    "dict_eff_rank_r32_trained": (74.4, "directions", "measured_X3a"),
    "dict_eff_rank_r32_random":  (330.7, "directions", "measured_X3a"),
    "coef_amplification_r32":    (1.428e5, "dimensionless", "measured_X3b (||m||/||S||)"),
    "predistort_noise_dB_3pct":  (1.66, "dB", "measured_X2 (K=5 trained, path_delay)"),

    # engineering assumptions -- reasoning in `notes`
    "decode_tokens_per_s": (50, "tokens/s", "assumption: typical interactive LLM decode rate"),
    "prefill_tokens":      (2048, "tokens", "assumption: representative prompt length"),
    "n_blocks":            (14, "blocks", "assumption: midpoint of the 12-16 block model in the brief"),
    "dac_bits":            (8, "bits", "assumption: X3b shows 8 bits is already marginal; see X6 notes"),
    "adc_bits":            (8, "bits", "assumption: matched to the DAC"),
    "cell_write_energy_pJ": (10.0, "pJ/cell/update",
                             "assumption: order-of-magnitude for a varactor-tuned mmWave "
                             "metasurface cell; NOT measured, and the dominant uncertainty "
                             "in the write-energy row"),
    "eo_conv_energy_pJ":   (100.0, "pJ/conversion",
                            "assumption: order-of-magnitude per E/O or O/E conversion at "
                            "these rates; NOT measured"),
    "insertion_loss_per_layer_dB": (0.5, "dB/layer",
                                    "assumption: lossless in simulation "
                                    "(PHYSICS_IDEALIZATIONS.md §2 -- masks are |t|=1); a "
                                    "real tunable cell always has loss, so this is a "
                                    "placeholder flagged as unmeasured"),
}


def val(k):
    return IN[k][0]


def x6_table():
    rows = []
    M_cell = val("M_cell")
    n_blocks = val("n_blocks")
    tok_s = val("decode_tokens_per_s")
    bits = val("dac_bits")

    for r in (16, 32, 64):
        # M chosen by X4/X3a: the state must be low-dimensional (X4) AND lie in
        # the well-conditioned part of the dictionary (X3a). The binding one is
        # X3a's effective rank, which for the trained stack is ~74 at r=32.
        M_x4 = {16: 103, 32: 394, 64: 1521}[r]        # X4 M_90, kv_coupled
        M_x3 = {16: 36, 32: 74, 64: 74}[r]            # X3a dictionary effective rank
        M_use = min(M_x4, M_cell)

        # ── state and write path ────────────────────────────────────────
        coeffs = M_use                                  # complex
        state_numbers = 2 * coeffs                      # I and Q
        state_bytes = state_numbers * bits / 8
        # physical cells after I/Q and grouping: a phase-only cell carries one
        # real DOF, so a complex coefficient needs two cells (or one
        # amplitude+phase cell). We cost two.
        phys_cells = 2 * coeffs
        write_bw = state_numbers * bits * tok_s         # bits/s, full rewrite per token
        prompt_write_latency_s = val("prefill_tokens") * state_numbers * bits / max(write_bw, 1)
        write_energy_per_token_J = phys_cells * val("cell_write_energy_pJ") * 1e-12

        # ── optical path ────────────────────────────────────────────────
        mask_elements = 2 * val("K_side") * M_cell      # B side + A side
        prop_mm = 2 * val("K_side") * val("L_mm")
        ap_mm = val("aperture_mm")
        volume_cm3 = (ap_mm / 10) ** 2 * (prop_mm / 10)
        insertion_dB = 2 * val("K_side") * val("insertion_loss_per_layer_dB")

        # ── electronic path ─────────────────────────────────────────────
        # one E/O to launch the token into r modes, one O/E to read r detectors
        oeo_per_token_per_block = 2
        oeo_per_token_total = oeo_per_token_per_block * n_blocks
        dac_channels = phys_cells + r                   # plane drives + mode launch
        adc_channels = r                                # mode readout
        eo_energy_per_token_J = oeo_per_token_total * val("eo_conv_energy_pJ") * 1e-12

        rows.append(dict(
            r=r, M_used=M_use, M_from_X4_M90=M_x4, M_wellconditioned_X3a=M_x3,
            state_numbers=state_numbers, state_bytes=state_bytes,
            physical_cells_after_IQ=phys_cells,
            write_bandwidth_bits_per_s=write_bw,
            full_prompt_write_latency_s=prompt_write_latency_s,
            one_token_update_latency_s=1.0 / tok_s,
            write_energy_per_token_J=write_energy_per_token_J,
            fixed_mask_elements=mask_elements,
            aperture_area_mm2=ap_mm ** 2,
            propagation_distance_mm=prop_mm,
            optical_volume_cm3=volume_cm3,
            insertion_loss_dB=insertion_dB,
            dac_channels=dac_channels, adc_channels=adc_channels,
            dac_bits=bits, adc_bits=val("adc_bits"),
            detector_count=r,
            oeo_per_token_per_block=oeo_per_token_per_block,
            oeo_per_token_total_model=oeo_per_token_total,
            n_blocks=n_blocks,
            eo_energy_per_token_J=eo_energy_per_token_J,
            calibration_coeffs_per_comb_line=r * r,
            predistortion_noise_cost_dB=val("predistort_noise_dB_3pct"),
        ))
    return pd.DataFrame(rows)


def comparison_table():
    """The five-way comparison. Units are context-state numbers per block and
    per-token traffic, which is the quantity all five share."""
    rows = []
    bits = val("dac_bits")
    T = val("prefill_tokens")
    for r in (16, 32, 64):
        M = {16: 103, 32: 394, 64: 1521}[r]
        M_cond = {16: 36, 32: 74, 64: 74}[r]
        variants = [
            ("1_exact_attention_KV", 2 * T * r,
             "grows linearly with context length -- the thing v3 exists to avoid"),
            ("2_full_linear_attention", r * r,
             "context-length independent, but the full r x r state"),
            ("3_factored_digital", M,
             "same factorisation, no optics"),
            ("4_factored_optical", M,
             "same coefficient count as (3), PLUS the optical/electronic overheads in X6"),
            ("5_digital_baseline_same_r_M", M,
             "identical numbers to (3); listed separately because it is the "
             "like-for-like control the brief asks for"),
        ]
        for name, n_numbers, note in variants:
            rows.append(dict(
                r=r, variant=name, context_numbers=n_numbers,
                bytes_at_dac_bits=n_numbers * bits / 8,
                ratio_to_full_linear=n_numbers / (r * r),
                usable_after_X3a_conditioning=(
                    M_cond if name in ("4_factored_optical",) else n_numbers),
                note=note))
    return pd.DataFrame(rows)


def main(seed: int = V.SEED_DEFAULT):
    t0 = time.time()
    df = x6_table()
    cmp_df = comparison_table()

    out_dir = V.RESULTS_ROOT / "X6_resources"
    out_dir.mkdir(parents=True, exist_ok=True)
    cmp_df.to_csv(out_dir / "data_comparison.csv", index=False)
    pd.DataFrame(
        [dict(input=k, value=v[0], unit=v[1], basis=v[2]) for k, v in IN.items()]
    ).to_csv(out_dir / "data_inputs.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    for v in sorted(cmp_df.variant.unique()):
        s = cmp_df[cmp_df.variant == v].sort_values("r")
        ax.plot(s.r, s.context_numbers, "-o", label=v)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks([16, 32, 64])
    ax.set_xticklabels(["16", "32", "64"])
    ax.set_xlabel("r"); ax.set_ylabel("context-state numbers per block")
    ax.set_title("X6: context-state size, five-way comparison")
    ax.grid(alpha=.3); ax.legend(fontsize=7)
    V.savefig(fig, out_dir, "comparison")

    res = {
        "oeo_per_token_per_block": 2,
        "oeo_per_token_total_14_blocks": int(df.oeo_per_token_total_model.iloc[0]),
        "state_numbers_r32": int(df[df.r == 32].state_numbers.iloc[0]),
        "physical_cells_r32": int(df[df.r == 32].physical_cells_after_IQ.iloc[0]),
        "optical_volume_cm3": float(df.optical_volume_cm3.iloc[0]),
        "calibration_coeffs_per_comb_line_r32": 1024,
        "well_conditioned_M_r32_trained": 74,
        "M90_required_r32_kv_coupled": 394,
    }

    summary = dict(
        experiment="X6_resources", status="ran",
        config={k: dict(value=v[0], unit=v[1], basis=v[2]) for k, v in IN.items()},
        results=res,
        units={"state_bytes": "bytes", "write_bandwidth_bits_per_s": "bit/s",
               "optical_volume_cm3": "cm^3", "insertion_loss_dB": "dB",
               "oeo_per_token_total_model": "conversions/token"},
        runtime_s=time.time() - t0,
        notes=(
            "WHERE THE OPTICAL PATH LOSES, stated plainly:\n"
            "(1) O/E/O dominates. Two conversions per token per block, 28 for a "
            "14-block model, every token. The optics removes no conversion that a "
            "digital implementation would not also avoid, because the state has to "
            "be written electronically anyway.\n"
            "(2) The factorisation saving is real but small, and conditioning eats "
            "it. X4 says M_90 ~ 394 of r^2 = 1024 at r = 32 (a 2.6x saving over the "
            "full linear-attention state). X3a says the trained dictionary supplies "
            "only ~74 well-conditioned directions. 74 < 394, so the optics cannot "
            "supply the state the model actually needs -- variant 4's "
            "`usable_after_X3a_conditioning` column is the honest capacity.\n"
            "(3) Write precision. X3b shows 8-bit quantisation already gives a "
            "5300% realisation error at r = 32 because the coefficient "
            "amplification ||m||/||S|| is ~1.4e5. The DAC row in this table is "
            "therefore optimistic, and no achievable bit depth fixes it while the "
            "dictionary stays this coherent.\n"
            "(4) Calibration. Full predistortion needs r^2 = 1024 complex "
            "coefficients PER COMB LINE (X2), plus 1.7 dB noise at 3% bandwidth.\n"
            "Against that, the genuine wins are: context-length independence "
            "(variant 1 grows with T, variants 2-5 do not) and a passive, "
            "power-free fixed optical path once written.\n"
            "cell_write_energy_pJ and eo_conv_energy_pJ are ASSUMPTIONS, not "
            "measurements; the energy rows inherit their uncertainty and should be "
            "read as order-of-magnitude only. insertion_loss_per_layer_dB is a "
            "placeholder -- the simulation is lossless by construction "
            "(PHYSICS_IDEALIZATIONS.md §2), so this programme has NOT measured it."),
    )
    V.write_outputs("X6_resources", summary, df, None)
    print(df.T.to_string())
    print("\n", cmp_df.to_string(index=False))
    return df


if __name__ == "__main__":
    main()
