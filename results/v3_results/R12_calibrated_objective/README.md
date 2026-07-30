# R12_calibrated_objective

See `NON_REPRODUCIBLE.md` first — the optimised masks were not retained.

## Excluded rows in `data.csv`

`data.csv` carries two extra columns not produced by the original run:

| column | meaning |
|---|---|
| `excluded` | `True` if the row must not be plotted or quoted |
| `exclusion_reason` | why, in full |

**All 10 rows with `family == random` are excluded.** They were regenerated
with a broken normalisation:

* `throughput_B` = 63.95 (r = 16) and 32.13 (r = 32). Throughput is a fraction
  of input energy and **cannot exceed 1**.
* `D_frob` = 31.95 / 32.10, against round 3's 0.158 for the same construction.

Those rows report `min_q8 = 0.113` at r = 32, which if taken at face value
would be **the best writability figure anywhere in the programme**. It is an
artefact of the normalisation, not a result.

The rows are kept rather than deleted so the defect stays visible and the file
still matches the run that produced it. Any consumer must filter on
`excluded == False`. `verify/verify_paper_numbers.py` does.

The `trained_AoA` and `R1_optimised` rows in the same file are loaded from
`X3_memory_block/AB_export.mat` and match round 3 to every digit; they are fine.
