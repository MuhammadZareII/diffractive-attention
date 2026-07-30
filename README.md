# diffractive-attention

Free-space diffractive optics for the attention state of a transformer, at
28 GHz — and the two constraints that bound it.

Everything here is **numerical**. A validated propagation engine, in simulation.
No hardware was built and nothing was measured on a bench.

## What this work claims

A transformer's linear-attention state `S = Σⱼ φ(kⱼ) vⱼᵀ` can be written into a
programmable diffractive plane as `S = A diag(m) B`, and the two things that
decide whether that is practical are **not** the two you would guess. They are
the **conditioning of the physical dictionary** and the **capacity of the fixed
optical operator** — and they bind independently.

## What it does not claim

- **Not** that this has been built, measured, or works on hardware.
- **Not** that it is faster or lower-power than a GPU. The energy and loss rows
  in X6 are *projected* from assumed inputs, and are labelled as such.
- **Not** that r = 32 is usable end to end. Section "the second constraint"
  below says the opposite.
- **Not** that the optimised masks are a design anyone can reproduce — two of
  the three optimisation runs did not retain their masks. See Known issues.
- **Not** a claim about attention quality in a trained language model. The
  end-to-end task is synthetic associative recall.

## The two-constraint result, in five lines

1. **Writability is a conditioning problem, and it was mis-measured.** Evaluating
   the writer at machine precision gives 84.0 relative error at r = 32; the same
   dictionary at the minimising solve tolerance gives **0.124 [0.111, 0.139]**.
   The earlier negative verdict was an artefact of where the axis was read.
2. **One quantity governs it.** `κ_F = ‖D‖_F ‖D⁺‖_F` predicts realisation error
   with held-out log-correlation 0.998–1.000, and beats the scale-dependent
   alternative by **200×** in log-MSE — under every quantiser convention tested.
3. **Bit depth is cheap; conditioning is not.** Error falls as 2⁻ᵇ to within
   1.3 %. Going from 6 to 8 bits buys less than choosing better masks.
4. **The second constraint is capacity, not precision.** At r = 32 and 16
   key–value bindings the optical path reaches 0.324 against a digital control's
   0.827 — and the *unquantised* optical path is no better (0.329). More bits
   cannot recover it.
5. **The two are independent.** Constraint 1 is about writing a target
   accurately; constraint 2 is about whether the target is reachable at all.
   A design can satisfy either and fail the other.

## Papers

| directory | paper | status |
|---|---|---|
| `papers/scaling-law/` | `main_v2.tex` — pair-resolved scaling laws | current |
| `papers/design-constraints/` | `main_v4.tex` — state-form design constraints | current |
| `papers/superseded/` | `main.tex`, `main_v3.tex` | **do not cite**; see `NOTE.md` |

Built PDFs are attached to the GitHub Release, not tracked in git — `main.pdf`
and `main_v2.pdf` are 37 MB each.

## Where each result comes from

Every row is traceable to a script and a CSV column. `results/v3_results/INDEX.md`
is the full index; this is the short map.

| paper section | experiment | data |
|---|---|---|
| mode basis, usable modes | `run_X1_mode_basis.m` | `X1_mode_basis/data.csv` |
| cross-frequency drift | `run_X2_cross_frequency.m` | `X2_cross_frequency/data.csv` |
| memory block, `rank span{Sₚ}` | `run_X3_memory_block.m` | `X3_memory_block/data.csv` |
| context rank, compressibility | `run_X4_context_rank.py`, `run_R3_real_activations.py` | `X4_context_rank/`, `R3_real_activations/` |
| associative recall (r = 16) | `run_X5_assoc_recall.py` | `X5_assoc_recall/data.csv` |
| resources, O/E/O budget | `run_X6_resources.py` | `X6_resources/data.csv` |
| dictionary design, Table 2 | `run_R1_dictionary_design.py`, `run_R9_R10.py` | `R10_throughput_audit/data.csv` |
| closed-form writer additivity | `run_R7_real_and_finalise.py` | `R6_closed_form_writer/data.csv` |
| **regularised writer, Table 4** | `run_R7_regularised_writer.py` | `R7_regularised_writer/data_headline.csv` |
| **error model, Gate D** | `gate_D_error_model.py` | `GateD_error_model/data_validation.csv` |
| mask optimisation | `run_R8_mask_objective.py` | `R8_mask_objective/data.csv` |
| **end-to-end K sweep, Table 5** | `run_R13_end_to_end_K_sweep.py` | `R13_end_to_end_K_sweep/data_agg.csv` |
| superseded optimisation runs | `run_R12_*.py`, `run_R14_*.py` | flagged non-reproducible |

Figures: `experiments/v3_figures/` and `experiments/v4_figures/` regenerate every
figure from the CSVs. `run_all_figures_v4.m` takes 46 s and runs no simulation.

## Verify it yourself

```bash
git clone https://github.com/MuhammadZareII/diffractive-attention
cd diffractive-attention
pip install pandas numpy
python verify/verify_paper_numbers.py
```

Re-derives every headline number in `main_v4.tex` from the released CSVs and
prints a pass/fail table. It imports no project code, so it is able to
contradict the pipeline that produced the numbers.

At the `v1.0-preprint` tag:

```
68 checks: 66 PASS, 0 FAIL, 2 NOT_IN_CSV
```

The two `NOT_IN_CSV` entries are the writer MAC counts (262,144 and 1,048,576).
They are stated analytically in the paper and never emitted as a CSV column —
the script reports them as unverifiable rather than skipping them, which is the
behaviour to keep: that list is itself the audit.

## Claim tiers

Applied per experiment, from `INDEX.md`:

- **demonstrated** — validated engine, in simulation: X1, X2, X3a, X3a.5, X3b, X5
- **simulated** — ran under stated idealisations: X4, X4b, R2 (synthetic ensembles)
- **projected** — extrapolated or assumed inputs: X6 energy and loss rows

Nothing is *measured*. There is no hardware tier.

## Known issues

Four, all known and none silently packaged around.

**1. Two experiments are not reproducible.** `R12_calibrated_objective` and
`R14_mu_robust` optimised phase masks through the angular spectrum method and
never wrote the mask tensors to disk. Those stacks cannot be re-evaluated by
anyone, including the author. Each directory carries `NON_REPRODUCIBLE.md`
stating what is missing and what would have to be re-run.
`R8_mask_objective/R8_masks.mat` *was* retained, so R8 is fully checkable.
Neither non-reproducible run supports a headline claim; both are reported in
`main_v4.tex` as mis-specified.

**2. Ten rows in `R12_calibrated_objective/data.csv` are non-physical.** The
`family == random` rows were regenerated with a broken normalisation:
`throughput_B` = 63.95, and throughput is a fraction of input energy that cannot
exceed 1. Those rows report `min_q8 = 0.113` at r = 32, which would read as the
best writability figure in the programme. They are **flagged, not deleted** — the
CSV carries `excluded` and `exclusion_reason` columns, because a warning in prose
does not survive `pd.read_csv`. Filter on `excluded == False`.

**3. Provenance is uneven.** Only 4 of 23 runs carry a real git commit, and all
four are `git_dirty: true`, so the commit does not pin the code. The other 18 ran
in Colab and record `git_commit: not_a_git_repository`; their anchor is
`engine_source_sha256`. One run, `R6_closed_form_writer`, has no engine hash at
all and is the weakest-anchored result in the tree. Full breakdown, including why
two different hash values appear (two file *sets*, not two engines), is in
`results/README.md`.

**4. The `throughput_B >= 0.5` threshold has no physical justification.** It was
an arbitrary round number chosen during rounds 3–4; no link budget exists for
this system. Wording that presented it as a verdict has been removed from the
results tree and throughput is reported as a measured quantity. Where rounds 3–4
described designs as "infeasible", read: *below an arbitrary working threshold*.

## Layout

```
papers/        two current papers + superseded drafts
engine/        DECISION PENDING — see engine/README.md
experiments/   every run_*.py / run_*.m, plus the figure programme
results/       the experiment tree; start at results/v3_results/INDEX.md
verify/        verify_paper_numbers.py
briefs/        the briefs that drove each round, kept for method provenance
docs/          HANDOFF.md and project notes
```

`engine/` is intentionally empty: the 28 GHz D2NN engine is a separate
repository, and whether to vendor it, submodule it, or publish only its hashes
is an open decision. `engine/README.md` sets out the three options.

## Licence

Code (`experiments/`, `verify/`) — Apache-2.0, see `LICENSE-CODE`.
Data, papers and briefs — CC BY 4.0, see `LICENSE-DATA`.

## Citation

See `CITATION.cff`.
