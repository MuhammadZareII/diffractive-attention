"""Build v3_colab_bundle.zip for the Colab notebooks.

The archive reproduces the REPO LAYOUT rather than a flat directory:

    Indoor Experiment/experiments/v3_optical_attention/*.py
    Indoor Experiment/experiments/v3_optical_attention/mode_basis_r*.npy
    Indoor Experiment/train/physics.py
    Indoor Experiment/room_editor/exports/FullD2NN-K3L40-AoA-chamber_fixed-Ap32.mat
    D2NN LLM/paper/v3_results/X3_memory_block/AB_export.mat
    D2NN LLM/paper/v3_results/X4_context_rank/x4_subspace.mat

That matters: v3_py.py derives REPO_ROOT and RESULTS_ROOT from its own location,
so unzipping this at /content makes every path resolve exactly as it does
locally, and the round-2 scripts run on Colab with no code changes and no
environment overrides. Results are written to
`D2NN LLM/paper/v3_results/` inside Colab, ready to zip straight back.

Run:  python make_colab_bundle.py
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np

import v3_py as V

HERE = Path(__file__).resolve().parent
OUT = HERE / "v3_colab_bundle.zip"

EXP = "Indoor Experiment/experiments/v3_optical_attention"
RES = "D2NN LLM/paper/v3_results"


def export_mode_basis():
    """Pull the X1 mode basis out of the MATLAB cache into .npy so the Colab
    side can rebuild A and B with physics.py's ASM and check parity."""
    import h5py
    made = []
    z_side = 3 * 40.0                     # K_side * L_mm, matching X3
    cache = V.RESULTS_ROOT / "_cache" / f"modebasis_z{z_side:.4f}_g256.mat"
    if not cache.exists():
        print(f"  ! {cache} missing -- run run_X3_memory_block.m first")
        return made
    with h5py.File(cache, "r") as f:
        Vv = f["V"][:]
        Vc = (Vv["real"] + 1j * Vv["imag"]).T if Vv.dtype.names else Vv.T
    for r in (16, 32):
        p = HERE / f"mode_basis_r{r}.npy"
        np.save(p, Vc[:, :r])
        made.append(p)
    return made


def main():
    export_mode_basis()

    scripts = ["v3_py.py", "x5_assoc_recall.py", "r1_dictionary.py",
               "run_X4b_writer.py",
               "run_R1_dictionary_design.py", "run_R2_writer_arms.py",
               "run_R3_real_activations.py", "run_R4_x5_audit.py",
               # round 3
               "run_R7_regularised_writer.py", "run_R8_mask_objective.py",
               "run_R11_end_to_end_r32.py",
               "mode_basis_r16.npy", "mode_basis_r32.npy"]

    entries = [(HERE / s, f"{EXP}/{s}") for s in scripts]
    entries += [
        (V.REPO_ROOT / "train" / "physics.py", "Indoor Experiment/train/physics.py"),
        (V.REPO_ROOT / "room_editor" / "exports" /
         "FullD2NN-K3L40-AoA-chamber_fixed-Ap32.mat",
         "Indoor Experiment/room_editor/exports/FullD2NN-K3L40-AoA-chamber_fixed-Ap32.mat"),
        (V.RESULTS_ROOT / "X3_memory_block" / "AB_export.mat",
         f"{RES}/X3_memory_block/AB_export.mat"),
        (V.RESULTS_ROOT / "X4_context_rank" / "x4_subspace.mat",
         f"{RES}/X4_context_rank/x4_subspace.mat"),
    ]

    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for src, arc in entries:
            if src.exists():
                z.write(src, arcname=arc)
                print(f"  packed {arc}  ({src.stat().st_size/1e6:.2f} MB)")
            else:
                print(f"  ! MISSING {src} -- run the producing experiment first")

    print(f"\nwrote {OUT}  ({OUT.stat().st_size/1e6:.2f} MB)")

    # Code-only patch, so a fix can be pushed to a live Colab session without
    # re-uploading the 62 MB of .mat data that never changes between runs.
    # NOT sufficient when a .mat changes -- see the round-3 delta below.
    patch = HERE / "v3_code_patch.zip"
    with zipfile.ZipFile(patch, "w", zipfile.ZIP_DEFLATED) as z:
        for s in scripts:
            if s.endswith(".py"):
                z.write(HERE / s, arcname=f"{EXP}/{s}")
    print(f"wrote {patch}  ({patch.stat().st_size/1e3:.0f} KB, code only)")

    # Round-3 delta: everything R7/R8/R11 need and nothing they do not.
    # x4_subspace.mat is 62 of the full bundle's 66 MB and is consumed only by
    # R1/R2, so shipping it for a round-3 run wastes 93% of the upload. The
    # round-3 experiments DO need the updated AB_export.mat, which grew when
    # gates_round3.py wrote A/B_r{16,32}_optimised into it -- which is exactly
    # why the code-only patch is not enough this time.
    r3_files = [(HERE / s, f"{EXP}/{s}") for s in scripts] + [
        (V.REPO_ROOT / "train" / "physics.py", "Indoor Experiment/train/physics.py"),
        (V.RESULTS_ROOT / "X3_memory_block" / "AB_export.mat",
         f"{RES}/X3_memory_block/AB_export.mat"),
    ]
    r3 = HERE / "v3_round3_bundle.zip"
    with zipfile.ZipFile(r3, "w", zipfile.ZIP_DEFLATED) as z:
        for src, arc in r3_files:
            if src.exists():
                z.write(src, arcname=arc)
    print(f"wrote {r3}  ({r3.stat().st_size/1e6:.2f} MB, R7/R8/R11 only)")


if __name__ == "__main__":
    main()
