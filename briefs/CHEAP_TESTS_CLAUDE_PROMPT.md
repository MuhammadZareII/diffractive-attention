# Claude Code brief — the eight short tests (§8 of `proposal_codesign`)

> Paste this whole file as the opening message. Working dir: repo root of
> `diffractive-attention`.

---

## What already exists — read before writing anything

You are **extending an existing harness**, not starting one. Survey these first.

### The stage −1 harness — `experiments/colab/`

```
run_pilot.py          CLI: --profile {smoke,local,colab}, --stage L1..L5,
                      --model --layer --head --ranks --teachers --arms
                      --outdir --cache-dir --force-extract --no-resume
test_algebra.py       known-answer checks on the machinery
make_figures.py       error-vs-complexity figures from CSVs
salvage.py            recovers rows from an interrupted run
colab_pilot.ipynb     Drive-backed, resumable Colab tier
s1lib/
  config.py     PROFILES {smoke,local,colab}, MODELS, TEACHERS (T1,T2,T3),
                DIAGNOSTIC_TEACHERS (T1b), STUDENTS (S0..S4), FitConfig,
                PCA_K_GRID_LOCAL/COLAB, SYNTHETIC*, SPLIT_FRACTIONS, DATASET
  extract.py    load_sentences, split_indices, load_model, head_weights,
                extract(), cache_key(), reconstruction assertion
  teachers.py   T1 / T1b / T2 / T3 read-outs + synthetic head generators
  students.py   Views, make_views(), Student base, S0..S4, ALS driver,
                per-block ridge, normalise_factors()
  linalg.py     block solves, XrSource contractions, dense/LSMR paths
  metrics.py    evaluate() -> NMSE/VNME/R2/cosine, logit_ci(), welch()
  runner.py     grid driver, ridge selection, guards
  contract.py   data.csv / summary.json / checkpoint + config fingerprint
  prereg.py     Cases A–F, preregistered expectations, caveats
  progress.py   live health reporting, durable
```

**Reuse `s1lib` wherever a test needs fitting, metrics, splits or the output
contract. Do not reimplement any of it.** In particular reuse
`metrics.evaluate`, `contract`'s data.csv/summary.json writer and config
fingerprint, and `extract`'s split logic.

### Cached tensors — `results/stage_minus1/_cache/`

`bert-tiny_L{0,1}_H0_*.npz`, each holding

| key | shape | dtype |
|---|---|---|
| `H` | (10000, 32, 128) | float16 |
| `mask` | (10000, 32) | bool |
| `t_idx` | (10000,) | int64 |
| `Y_T1`, `Y_T2`, `Y_T3`, `Y_T1b` | (10000, 64) | float32 |
| `idx_train` / `idx_val` / `idx_test` | (7082/1486/1432,) | int64 |
| `meta` | scalar | str |

**Tests 1, 2, 3 and 6 need no extraction and no model download.** Both layers are
already cached. Use the *existing* split indices; do not re-split.

### Completed results — `results/stage_minus1/`

`L1_smoke` (superseded), `L2_synthetic`, `L2S_starvation`, `L3_extraction`,
`L4_baselines`, `L5_ladder_slice` (partial, 11/24 cells) and a timestamped
duplicate. Read `summary.json` in each before assuming anything is missing.

### Mode basis and optics data

- `experiments/v3_optical_attention/mode_basis_r16.npy`, `mode_basis_r32.npy`
- `results/v3_results/X1_mode_basis/data_spectra.csv`, `summary.json`
- `experiments/v3_figures/figstyle.m` — **the** figure style helper; reuse it.

**The stored mode basis must be loaded, never recomputed.** The eigenvalues are
near-degenerate across the r = 16 boundary and two decompositions agreeing to
1e−15 span different subspaces (smallest principal-angle cosine 0.018).

### Infrastructure — `../Indoor Experiment/`

MATLAB engine, `docs/STANDARDS.md` (28 GHz, 32×32, λ/2 = 5.357 mm, 171.4 mm
aperture, phase-only), checkpoints, datasets. **Tests 4 and 5 need only the
numbers from STANDARDS.md — no engine run, no MATLAB.**

---

## Standing rules — inherited, not negotiable

1. **Output contract.** Every test writes `data.csv` + `summary.json` under
   `results/codesign/<test_id>/`. Anything that will be quoted must be in one of
   them. Never fabricate: write `"status": "not_run"` with a reason.
2. **Config fingerprint.** Reuse `contract`'s fingerprint. A mismatch must
   **refuse to resume** rather than blend two configurations into one table.
3. **Known-answer first.** Any new numerical machinery gets a test in
   `test_algebra.py` style before it is trusted. Two of the project's most
   consequential bugs were found this way and were invisible in the real-data
   numbers.
4. **Bounds are not values.** If a fit hits an iteration cap, flag the row and
   render it distinctly in any figure.
5. **Budgets.** Each test declares a wall-clock budget below. Print an estimate
   before running and the actual after. **Exceeding budget by more than 2× is a
   stop-and-report condition**, not something to push through.
6. **No new dependencies** beyond numpy / scipy / pandas / matplotlib / torch /
   transformers / datasets without asking.

---

# Tests 1–3 — cached tensors, no training

## Test 1 — Hidden-state spectra · budget 5 min

**Question.** How many dimensions do BERT-tiny's hidden states actually occupy,
and do layers 0 and 1 occupy the same subspace? This sets the optical bottleneck
ρ, and therefore the diffractive plane count via `K ≳ 2·N_i·N_o / 1024`.

Load both cached layers. On **training rows only**, and with padded positions
excluded via `mask`:

1. SVD of the stacked real token states (`N·T_real × 128`). Report the spectrum,
   and the K reaching 90 / 95 / 99 % of variance.
2. The same for `vec(H)` per sample (`N × 4096`), which is what S2 actually sees
   — these are different questions and both matter.
3. **Subspace overlap between layer 0 and layer 1** at K ∈ {8, 16, 32, 64}:
   principal angles between the two top-K subspaces, reporting min and mean
   cosine. Reuse the approach already used in the E3 investigation.
4. For scale, the same statistics for the `mode_basis_r32.npy` eigenbasis, so
   the data rank and the optical mode count sit in one table.

**Deliverable.** `results/codesign/T1_spectra/` with a per-layer table and one
figure (`figstyle.m` conventions, or matplotlib matching them).

**Interpretation to record before running.** If 95 % variance arrives by K = 32,
Eq. (15) of the proposal gives ~8 planes instead of ~32. If the layer-0 and
layer-1 subspaces largely coincide, one input encoding serves both blocks; if
not, the encoding is per-layer, which is acceptable since it is electronic.

---

## Test 2 — Query-only control · budget 15 min

**Question.** How much of the surrogate result is contextual work at all?

`S1` currently fits an affine map of the **whole flattened sequence** and reaches
R² = 0.933 on layer 1 / T1. Fit these variants with the *same* closed-form ridge
path and the *same* splits:

| id | input | tests |
|---|---|---|
| S1-full | `vec(H)` | the existing baseline (reproduce it as a check) |
| **S1-query** | `h_q` alone, the query token state | whether context is used at all |
| S1-querypool | `h_q` and `Σ_j h_j` | first-order pooling only |
| S1-shuffled | `vec(H)` with context tokens shuffled **across** samples | whether context is real or positional |
| S1-position | position indices only, no token content | trivial positional behaviour |

Run for T1 **and** T3, both layers.

**This test can change the meaning of every other number.** If S1-query alone
reaches R² ≈ 0.90, most of what the ladder measures is not contextual, and §3 of
the proposal must be reworded. Record that consequence in `summary.json` before
seeing the result.

---

## Test 3 — S2 compression sweep on real data · budget 20 min

**Question.** How far can the input be compressed before accuracy suffers — the
direct price of `N_i` in the plane-count equation.

`S2` is already implemented as a closed-form ridge over quadratic monomials of a
top-K PCA projection, with K swept and PCA fitted on train only. It has never
been run on real data.

Run `S2` on cached layer 1, teachers T1 and T3, with **K extended past the
current grid**: K ∈ {8, 16, 32, 64, 96, 128}. Report the fraction of the affine
residual removed at each K.

Also report, per K, the implied plane count from `K ≳ 2·N_i·N_o/1024` taking
`N_i = K` and `N_o = 128`, so the accuracy curve and the hardware curve appear in
one table.

**Cost note.** S2 has no iteration — one Gram matrix reused across every ridge
value and every K. If this takes more than 20 minutes, the Gram is being
recomputed and should be cached.

---

# Tests 4–5 — analytical, no training, no data

These are the two studies §7.3 of the proposal lists as outstanding. They are
inexpensive and gate any hardware claim.

## Test 4 — Carrier allocation · budget 30 min

**Question.** What does the frequency plan cost, and does it collide?

With one carrier per token there are O(T²) pair differences, and individual
recovery requires those differences to be distinct — a Sidon set / Golomb ruler.

For T ∈ {8, 16, 32, 64}:

1. Search for a Sidon set of T carriers minimising total span. A greedy or
   simple branch-and-bound is sufficient; exhaustive search is not required.
2. Report **carrier count, spacing Δf, total bandwidth, minimum difference
   spacing**, and hence the integration time `T_int ≳ 1/Δf_min` needed to resolve
   adjacent products.
3. Count **resolvable products** versus products required (T² for full pair
   resolution, T for the pooled forms Q2 uses).
4. **Third-order inventory.** Enumerate the combinations `f_a − f_b + f_c` a
   χ⁽³⁾ element generates, count how many land on wanted product frequencies,
   and report the worst-case collision count per wanted product.
5. State a **collision policy**: which collisions are tolerable and why.

Cross-check against the engine: at 28 GHz, what fractional bandwidth does the
total span represent, and how does that compare with the −4.26 dB
off-diagonal mixing measured at 3 % (see `results/v3_results/X2_cross_frequency/`)?

**Deliverable.** A table per T, plus one figure showing carrier layout and the
third-order collision map.

---

## Test 5 — Nonlinear readout budget · budget 30 min

**Question.** Can the cubic field term actually be read out, and at what level?

For `u_out = u + γ|u|²u` with **complex γ**, direct detection gives
`|u|² + 2Re(γ)|u|⁴ + |γ|²|u|⁶` — no isolated cubic term. Recovery requires a
reference field:

```
I = |r + L₁X + L₃(X,X,X)|²
  = |r|² + 2Re[r*L₁X] + 2Re[r*L₃(X,X,X)] + |L₁X|² + 2Re[(L₁X)*L₃] + |L₃|²
```

1. **Expand the omitted terms.** Write every term with its order in X and its
   scaling in |r|.
2. **Identify which beat frequency or homodyne phase isolates** `2Re[r*L₃]`,
   given the carrier plan from Test 4.
3. **Level ratio.** Compute `2Re[r*L₃] / |L₁X|²` as a function of |r| and |γ|,
   and find the |r| that maximises it. This is the readout SNR ceiling before
   detector noise.
4. **Sweep γ** over plausible magnitudes and report the required field strength
   for the cubic term to exceed the shot-noise floor at a stated detector NEP.
5. State clearly what is assumed and what is measured. **If a number is not
   available from `STANDARDS.md` or the v3 results, say so rather than
   inventing it** — a parameterised result with named unknowns is the correct
   output here.

**Deliverable.** The symbolic expansion, the level-ratio expression, and a
sensitivity table over (|r|, |γ|).

---

# Test 6 — Surrogate task-level swap · budget 30 min

**Question.** Does the measured surrogate gap change any prediction?

Every existing number is VNME or R² on hidden states. R² moving 0.933 → 0.970 is
uninterpretable at task level, and this is the principal limitation of §3.

1. Fine-tune stock BERT-tiny on SST-2 (short; this is a reference, not a result).
2. Take the **fitted S1 / S3 / S4 from the L5 run** (`results/stage_minus1/
   L5_ladder_slice/`) and substitute each in place of layer 1 head 0's output,
   leaving everything else intact.
3. Measure, per substitution: **task accuracy**, **top-1 prediction agreement
   with the unsubstituted model**, and **KL divergence of the output
   distribution**.

Report all three. A surrogate can carry visible hidden-state error and preserve
every decision, or match on accuracy while getting *different* items right —
which is why agreement and KL are reported alongside accuracy.

If the fitted coefficients were not persisted by the L5 run, say so and refit the
two headline cells rather than guessing; note the refit in `summary.json`.

---

# Test 7 — C0 benchmark · budget 30 min

**Question.** What does the full study actually cost, and what is the noise floor?

The proposal deliberately quotes no compute figure until this runs.

1. Fine-tune stock BERT-tiny (C0) with the intended recipe: continued
   masked-language-model training on the existing WikiText-2 corpus
   (`cfg.DATASET`), then SST-2.
2. Report **wall-clock per phase, GPU model, tokens processed, update steps,
   validation frequency**, and the implied cost of the full grid at
   `n_arch × n_seeds × n_lr_trials`.
3. Run **5 seeds** of C0 alone to establish the **noise floor** on held-out MLM
   cross-entropy and SST-2 accuracy. No constraint can be called free without
   this, and the non-inferiority margins ε of the proposal should be set from it.

**Deliverable.** A cost table and a proposed (ε_CE, ε_acc) with the reasoning.

---

# Test 8 — Q2/Q3 pilot · budget 3 h, Colab

**Question.** Does the cubic term help when the model is trained under the
constraint?

This is new architecture code. Nothing in `s1lib` implements a trainable mixer —
`s1lib` fits surrogates to a fixed teacher. Write a new module; reuse `s1lib`
only for splits, metrics and the output contract.

## Architectures

Replace **every** attention layer. With `h_i` the query state:

```
C0   stock BERT-tiny attention                                    (reference)

Q2   y_i = A h_i + B Σ_j h_j + Σ_j W[(U h_i) ⊙ (V h_j)]           (degree ≤ 2)

Q2b  y_i = Q2 + C[ Σ_j ((U_k h_j) ⊙ (U_v h_j)) ]                  (degree ≤ 2)

Q3   y_i = Q2 + Σ_j W₃[(U_q h_i) ⊙ (U_k h_j) ⊙ (U_v h_j)]         (degree 3)
```

**Q2b is not optional.** Q2's quadratic term collapses to
`W[(U h_i) ⊙ V(Σ_j h_j)]`, so context reaches Q2 only through a *first-order*
pool. Q3's cubic term carries a *second-order* context summary. Without Q2b —
which has that summary but enters it linearly — a Q3 win cannot be attributed to
polynomial order rather than to the richer summary. Q3 − Q2b is the clean
contrast.

**Known-answer test before training anything.** Construct a target of each form
with random coefficients and confirm each architecture recovers its own form to
~1e−10 on synthetic data, and that Q3 recovers a Q2 target exactly (nesting).
Follow `test_algebra.py`'s structure.

## Protocol

- 3 seeds, shortened continued MLM training, then SST-2.
- **Matched compute, not matched hyperparameters.** Equal number of LR trials
  and an equal compute ceiling per architecture including C0; each architecture
  uses its own best LR found within that budget. Record the budget spent per
  variant so the comparison is auditable.
- Report held-out MLM cross-entropy, SST-2 accuracy, and top-1 agreement with
  C0.
- Report **both** contrasts: Q3 vs Q2 / Q2b, and every architecture vs C0.

## Interpretation — record before running

This is a **pilot**. Three seeds and a shortened budget will not support a
non-inferiority conclusion. Its output is an **effect size** and hence the seed
count and training budget the full grid needs.

Four cases, and the second axis is not optional:

| result | meaning |
|---|---|
| Q2 ≈ Q3, both ≈ C0 | cubic not needed for token mixing in this regime |
| Q3 > Q2, Q3 ≈ C0 | cubic architecture recovers baseline |
| Q3 > Q2, both ≪ C0 | cubic helps but this mixer family is inadequate |
| Q2 ≈ Q3, both ≪ C0 | **no conclusion about order** — shared limitation |

The capacity-matched control Q2′ is deferred to the full grid; note its absence
in `summary.json` so the pilot's Q3-vs-Q2 number is not over-read.

---

# Order of work

Tests 1–7 total under three hours and need no approval. Run them first, in this
order, reporting after each:

1. **T1 spectra** — cheapest, and sizes the aperture question.
2. **T2 query-only** — can change the meaning of §3, so run it early.
3. **T3 compression sweep** — completes the aperture picture.
4. **T6 task-level swap** — supplies the missing task number.
5. **T7 C0 benchmark** — gives the real cost and the ε margins.
6. **T4, T5 analytical** — independent of everything above; run whenever.
7. **T8 pilot** — only after T7 has established the noise floor.

Stop and report after T2 if the query-only control comes in high. That result
changes what the remaining tests mean.
