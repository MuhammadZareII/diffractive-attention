# Colab artifacts — which one to upload

`python make_colab_bundle.py` writes three zips. They are not interchangeable.

| file | size | contains | use it when |
|---|---|---|---|
| `v3_round3_bundle.zip` | **4.7 MB** | all round-2/3 `.py`, `physics.py`, mode bases, **`AB_export.mat`** | **running R7 / R8 / R11 (round 3)** |
| `v3_colab_bundle.zip` | 66 MB | the above **+ `x4_subspace.mat` (62 MB)** + trained mask export | running R1–R4 (round 2), which need the X4 subspace |
| `v3_code_patch.zip` | 58 KB | `.py` files only | pushing a **code** fix into a live Colab session |

## Why the code patch is not enough for round 3

`gates_round3.py` wrote `A_r{16,32}_optimised` / `B_r{16,32}_optimised` into
`AB_export.mat` (3.02 → 4.72 MB). R8 and R11 both read those operators, so a
code-only patch leaves the session with the old file and R8 fails its
`assert 'A_r32_optimised' in keys`.

Rule of thumb: **the patch is safe only when no `.mat` changed.**

## Why the full bundle is wasteful for round 3

`x4_subspace.mat` is 62 of the full bundle's 66 MB and is consumed only by R1
(X3a.5 captured fraction) and R2 (writer targets). R7, R8 and R11 never open it.
Uploading it costs 93 % of the transfer for nothing.

## Verified

`v3_round3_bundle.zip` was extracted to a clean directory and checked
standalone: paths resolve, all 12 operators present including the four
optimised, R7/R8/R11 import, R8's SVD-free objective matches the SVD form to
1.1e-14, `R11.ops(32,'optimised')` returns (32,1024)/(1024,32), and
`R8.optimise()` steps.

## Round 4 — `v3_round4_bundle.zip` (4.7 MB)

Use this one with `colab_round4.ipynb`. It contains the physics engine, the
round-3 operators (`AB_export.mat`, **unchanged since round 3**), the mode
bases, and Gate D's completed results, which R12 reads at startup.

**The round-3 bundle is not sufficient.** It predates `quantisers.py`,
`gate_D_error_model.py`, `run_R12_calibrated_objective.py` and
`run_R13_end_to_end_K_sweep.py`, and it carries no Gate D output.

**The code-only patch is not sufficient either**, despite `AB_export.mat` being
unchanged — the standing rule ("the patch is safe only when no `.mat` changed")
is necessary but not sufficient here, because R12 also needs
`GateD_error_model/summary.json` as an *input*. Ship the full round-4 bundle.

Gate D itself is CPU-only (~3 min) and already ran locally; the notebook only
reads its verdict.

## Round 4b — `v3_round4b_bundle.zip` (4.7 MB)

Use with `colab_round4b.ipynb`. R14 only, ~55–70 min on a T4. Carries the
engine, `AB_export.mat` (still unchanged since round 3), the mode bases, and
Gate D's `summary.json`. It does **not** carry R12's or R13's outputs — R14
does not read them, and shipping results a run does not consume invites
overwriting good data on the round trip.
