# results/

`v3_results/` is the experiment tree, kept as the runs produced it.
`v3_results/INDEX.md` is the master index and the right place to start: it maps
every figure and table entry to its source, and records superseded values rather
than overwriting them.

## What was changed from the original tree, and why

Three modifications. Everything else is byte-identical to the run output,
because `INDEX.md`'s traceability chain refers to these files by name, column
and row.

| # | change | files |
|---|---|---|
| 1 | Added `NON_REPRODUCIBLE.md` | `R12_calibrated_objective/`, `R14_mu_robust/` |
| 2 | Added `excluded` and `exclusion_reason` columns; added a directory README | `R12_calibrated_objective/data.csv`, `.../README.md` |
| 3 | Removed wording that presented `throughput_B >= 0.5` as a physical verdict | `INDEX.md`, `R14_mu_robust/summary.json`, `R14_mu_robust/data.csv` |

On (3): the `throughput_B >= 0.5` threshold used in rounds 3–4 was an arbitrary
round number with no link budget behind it. The column `feasible` in
`R14_mu_robust/data.csv` is now `meets_throughput_0p5`, and the words
"feasible" / "infeasible" no longer appear anywhere in this tree. Throughput is
reported as a measured quantity.

## Files not tracked in git

Excluded on **size**, not relevance. Each is regenerable from a released script,
and the round-1 output contract — *"nothing may live only in `raw.mat`"*,
enforced in `v3_py.py::write_outputs` — guarantees that no number in any paper
depends on them.

| file | size | regenerate with |
|---|---|---|
| `X1_mode_basis/raw.mat` | 96.7 MB | `experiments/v3_optical_attention/run_X1_mode_basis.m` |
| `X1_mode_basis/mode_basis.mat` | 96.7 MB | same |
| `X4_context_rank/x4_subspace.mat` | 61.7 MB | `run_X4_context_rank.py` |
| `_cache/*.mat` | 31 MB | regenerated on demand by the mode-basis code |
| `v3_round{2,3,4,4b}_results.zip` | 78.6 MB | redundant — identical to this unpacked tree |

`X3_memory_block/AB_export.mat` (6.7 MB) and `R8_mask_objective/R8_masks.mat`
(1.6 MB) **are** tracked: they are operator exports that several experiments
read directly, and they are the only way to re-evaluate those stacks.

## Provenance: which runs have a git commit and which are hash-anchored

23 experiment summaries. The anchor differs by where the run executed, and this
is worth understanding before trusting any single field.

**4 runs carry a real git commit** — `GateD_error_model` (`49067b7c30`),
`R7_regularised_writer`, `R9_matched_tolerance`, `R10_throughput_audit` (all
`e2269146df`). **All four are `git_dirty: true`**, so the commit alone does not
pin the code that ran; the source hash does.

**18 runs record `git_commit: not_a_git_repository`.** These executed in Google
Colab, which is not a git checkout. Their anchor is `engine_source_sha256`.

**1 run, `R6_closed_form_writer`, records no engine hash at all** — the weakest
provenance in the tree. Its results (writer additivity at 6.4e-15 / 8.7e-12) are
re-derived independently by `verify/verify_paper_numbers.py` and are consistent
with `R7`'s regularised additivity check, but the run itself is not anchored.

### The two `engine_source_sha256` values are two file *sets*, not two engines

| hash prefix | files hashed | runs |
|---|---|---|
| `3838bf0b016c` | all five engine sources | X1, X2, X3, X4, X4b, X5, X6, X6b, R7, R9, R10, GateD |
| `28f8d632966e` | `train/physics.py` only | R1–R4, R8, R11–R14 |

The second set is smaller because the Colab bundles ship only `physics.py` — the
four MATLAB sources are not needed there and were not uploaded, so
`engine_source_files_missing` lists them. Both sets agree on `physics.py`, which
is the file every differentiable experiment actually executes. This is a
difference in **what was hashed**, not in **what the engine was**.

## Claim tiers

Carried from `INDEX.md`; applied per experiment, not per paper.

- **demonstrated** (validated engine, in simulation) — X1, X2, X3a, X3a.5, X3b, X5
- **simulated** (ran, under stated idealisations) — X4, X4b, R2 on synthetic ensembles
- **projected** (extrapolated or assumed inputs) — X6 energy and loss rows

No claim anywhere in this repository is *measured on hardware*. Nothing has been
built.
