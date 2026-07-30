# NOT REPRODUCIBLE — R12_calibrated_objective

**This run cannot be re-evaluated by anyone, including the authors.**

## What is missing

The optimised phase masks were never written to disk. `R12_calibrated_objective` optimises
`theta_B` and `theta_A` (2 x 3 x 32 x 32 real phase arrays) through the angular
spectrum method, evaluates the resulting dictionary, and records only the
scalar metrics. The mask tensors are discarded when the process exits.

Compare `R8_mask_objective/`, which does retain `R8_masks.mat` (1.6 MB) and is
therefore fully re-checkable.

Consequence: every row in `data.csv` whose `family` begins `R12_` reports
metrics for a stack that **no longer exists**. The numbers are what the run
measured; they cannot be recomputed, audited, or used to reproduce the operator.

## What is still sound here

* The **reference** rows (`trained_AoA`, `R1_optimised`) are loaded from
  `X3_memory_block/AB_export.mat`, which is in this repository. Those rows are
  reproducible and match round 3 to every digit.
* The **conclusions** drawn from this run do not depend on re-running it — they
  are comparisons against those reference rows, and the reference side is intact.

## What would have to be re-run

1. Re-run `experiments/v3_optical_attention/run_R12_calibrated_objective.py` with mask persistence
   added — save `theta_B`, `theta_A` and the derived `A`, `B` to a `.mat`
   alongside `summary.json`, as `run_R8_mask_objective.py` does.
2. A GPU is required: the objective differentiates through the ASM. Measured
   cost was ~30 s/step on CPU against 25.3 min on a T4 for the full run.
3. Results will not be bit-identical — the optimiser is seeded, but cuBLAS
   reductions are not deterministic across driver versions.

## Status in the papers

`main_v4.tex` reports this run in the limitations section as **mis-specified**,
not as a result. Nothing in either paper's headline claims depends on it. See
`results/v3_results/INDEX.md` for the full account of what went wrong and why
the run was superseded.
