# Claude Code prompt — v3 numerical programme, round 3

> Paste below the line into Claude Code with `Indoor Experiment/` as the working
> directory. Rounds 1–2 results are in `../D2NN LLM/paper/v3_results/`.
> Read `HANDOFF.md` and `v3_results/INDEX.md` first.

---

## Why round 3 exists

Round 2 left one item marked decisive (`HANDOFF.md` §2: the closed-form writer on
the conditioning-optimised r = 32 dictionary) and one marked unresolved
(`HANDOFF.md` §3 item 4: the 6 × 10³ amplification figure). A review of the
round-2 data files has **resolved the second and materially changed the first**.
Round 3 acts on that.

Three findings from re-analysis of `R1_dictionary_design/data.csv`,
`R6_closed_form_writer/`, and `X3_memory_block/AB_export.mat`. All three are pure
linear algebra on operators already in the repo — no propagation, no engine, no
new simulation — so **reproduce each one before building on it**. Exact
reproduction commands are given.

### Finding 1 — the 6 × 10³ figure is a pseudo-inverse tolerance artefact. Item 4 is closed.

`R1` ran in **complex64** with `lstsq_rcond = max(D.shape)·eps ≈ 1.22e-4`
(recorded in `R1_dictionary_design/summary.json`). `R6` ran in **float64** with
`tol = max(D.shape)·eps·s[0] ≈ 2e-13` (see `pinv_rt` in `run_R6.py`).

- At r = 16 the dictionary's true condition number is 83, below both tolerances,
  so the two agree exactly: R1 gives 159.3, R6 gives 159.5.
- At r = 32 the true condition number is 7.5 × 10⁵, above R1's tolerance. R1
  therefore silently truncated the ill-conditioned directions. Its reported
  `cond = 7915` is *saturated* against the 1/1.22e-4 = 8197 ceiling its own
  tolerance imposes.
- Re-running R6's target ensemble at tol = 1.22e-4 reproduces
  **amplification 6391** against R1's reported 6023.

The two numbers were never in conflict. They are two points on a curve, and
neither is the right one to quote. `HANDOFF.md` §3 item 4 should be marked
**closed — mechanism identified**, not "re-derive or drop".

### Finding 2 — amplification has a closed form, and it is a differentiable objective.

For isotropic targets, `E‖m‖²/E‖S‖² = ‖D⁺‖_F²/r²`, i.e.

```
rms amplification  =  ‖D⁺‖_F / r
```

Verified against R6's measured `‖m‖/‖S‖` on all four round-one dictionaries:
ratios **0.988, 1.005, 1.008, 1.123**. So amplification need not be measured by
sampling targets — it is a smooth function of the masks and can be optimised
directly.

It also factors. Since `Σσ_i² = ‖D‖_F²` over `r²` singular values,
`σ_min ≤ ‖D‖_F/r`, so worst-case amplification `1/σ_min` decomposes as

```
1/σ_min  =  (r/‖D‖_F)  ×  κ ,     κ = ‖D‖_F/(r·σ_min) ≥ 1
            └ throughput ┘         └ spectral flatness ┘
```

| r | masks | ‖D‖_F² | throughput floor r/‖D‖_F | κ | 1/σ_min | R6 measured |
|---|---|---|---|---|---|---|
| 16 | trained-AoA | 0.325 | 28.1 | 18.7 | 526 | 159 |
| 16 | random | 0.025 | 101.4 | 2.8 | 287 | 141 |
| 32 | trained-AoA | 0.887 | 34.0 | 1.15e5 | 3.9e6 | 1.6e5 |
| 32 | random | 0.090 | 106.6 | 2.0e4 | 2.1e6 | 6.0e4 |

The floor barely moves with r (28 → 34). **The whole 10⁵ lives in κ.** So the
paper's thesis — conditioning, not capacity — survives; the metrics used to
pursue it do not, which is Finding 3.

### Finding 3 — R1's objective could not have controlled amplification.

R1 maximised **effective rank** (participation ratio of the eigenvalues of `DᴴD`)
and minimised **mutual coherence**. Both are:

- **bulk statistics** — PR = (Σλ)²/Σλ² is insensitive to the smallest λ, and
  coherence is a pairwise max. Amplification is a **tail** property. The trained
  r = 32 dictionary has effective rank 74 and σ_min/σ_max = 1.3e-6
  *simultaneously*; there is no tension to exploit.
- **scale-invariant** — both are unchanged under `D → cD`, while amplification
  scales as `1/c`. The optimiser was therefore free to sacrifice dictionary gain
  at zero cost in its own objective.

It did both. From `R1_dictionary_design/data.csv`, the `coef_amplification`
column — which `main_v3.tex` Table 2 omits:

| r | family | eff. rank | coherence | cond | sv_max | **‖m‖/‖S‖** |
|---|---|---|---|---|---|---|
| 16 | flat | 27.2 | 0.998 | 6966 | 0.172 | 4860 |
| 16 | trained-AoA | 36.4 | 0.940 | 83.0 | 0.158 | **159.3** |
| 16 | random | 156.9 | 0.689 | 5.5 | 0.019 | **141.7** |
| 16 | optimised | 224.4 | 0.390 | **2.2** | **0.0086** | **171.1** [168.1, 174.2] |
| 32 | trained-AoA | 74.4 | 0.935 | 7915 | 0.193 | 6023 |
| 32 | random | 330.3 | 0.611 | ~3700 | 0.027 | 5850 |
| 32 | optimised | 536.4 | 0.304 | ~2900 | ~0.0115 | 6530 (seeds 3423–19598) |

At r = 16, where no truncation is in play and the comparison is clean,
optimisation improved condition number 37× and made amplification
**significantly worse** (CI excludes 159.3), by shrinking atom strength 18×.
Verify with:

```
python3 -c "
import csv;print(open('R1_dictionary_design/data_aggregate.csv').read())"
```

---

## The reframing this implies

`main_v3.tex` currently claims: conditioning is the binding constraint, mask
optimisation is the lever, r = 32 is not shown to work. After round 3 the
defensible claim is likely to be sharper:

> The reachable-set quality metrics inherited from compressed sensing (mutual
> coherence, effective rank) are bulk, scale-invariant statistics, whereas
> writability of a programmable plane is a tail, scale-dependent one. Optimising
> the former cannot control the latter, and the quantity to design against is
> `‖D⁺_μ‖_F` at an operating regularisation `μ`.

That generalises beyond attention, needs no fabrication, and is supported by data
already in hand. Do not adopt this wording until R7 and R8 have run — but write
the experiments so that they test it.

---

## Global requirements — carried forward from round 2, unchanged

- **≥ 5 seeds and 95 % CIs** on anything stochastic. Columns `seed`, `n_seeds`,
  `ci_lo`, `ci_hi`.
- **Pre-register the falsifier** in `summary.json` before running. Do not revise
  it after seeing results.
- **Provenance**: real `git_commit` plus `engine_source_sha256`.
- **Engine gate**: 23/23 clean, no waiver.
- **Output contract**: `data.csv` + `summary.json` + `raw.mat` + `fig_*.pdf/png`
  per experiment; `INDEX.md` updated; nothing quoted that is not in a CSV or JSON.
- **No fabricated numbers.** `"status": "not_run"` with a reason.
- **Statistics on bounded quantities use logit intervals**, not t-intervals.

### New requirement — report throughput on every dictionary

Every experiment that builds or loads a dictionary must additionally record
`D_frob_sq`, `sigma_min`, `sigma_max`, `pinv_frob`, `throughput_B = ‖B‖_F²/r`,
and `throughput_A = ‖A‖_F²/M_cell`. These are three lines of code and they are
the quantities the paper is currently missing. On the round-one operators,
`throughput_B` is 0.755 (trained r = 16) versus 0.217 (random) — random masks buy
their better coherence by scattering four-fifths of the modal energy out of the
aperture, which a lossless simulation does not charge for. Report it; the loss
**modelling** decision is deliberately deferred (see R10).

---

## Reproduction gates — pass these before trusting anything downstream

Two of the experiments below need `A`/`B` rebuilt from stored phase profiles.
`R1_dictionary_design/optimised_masks.mat` contains only `theta_A_r{16,32}` and
`theta_B_r{16,32}`, each `(3,32,32)` — not the operators. Rebuilding them means
re-running the ASM pipeline, so gate the pipeline first.

**Gate A — propagator.** Rebuild the propagate-and-truncate operator at STANDARDS
geometry (28 GHz, λ = 10.714286 mm, dx = λ/2 = 5.357143 mm, 32×32 aperture,
embedding grid 256) and compare against `X1_mode_basis/mode_basis.mat`. Required:

- usable mode counts (λ_n > 0.95) of **400 / 239 / 123 / 63 / 25 / 4** at
  z = 50 / 100 / 171.4 / 250 / 400 / 800 mm
- participation ratio **313.4** at z = 100 mm
- top-32 eigenvalues agreeing with the stored `lambda` to **< 1e-12**

A scratch NumPy reimplementation (FFT angular spectrum, evanescent components
zeroed) reproduces all of these, with top-32 eigenvalue agreement of **6.7e-16**
at z = 100 mm. If your rebuild does not, stop and fix it.

**Gate A caveat — do not recompute the mode basis, load it.** At z = 100 mm the
spectrum is near-degenerate across the r = 16 boundary: the stored `V` and a fresh
eigendecomposition span *different* 16-dimensional subspaces (minimum principal
angle cosine 0.018) despite identical eigenvalues. At r = 32 they agree (0.912
min, 0.994 mean), and at z = 171.4 mm both r agree exactly. Use `V` from
`mode_basis.mat` directly so the basis matches what X3/R1 used. Record which
z index you used — `X3_memory_block/summary.json` does not state it, and it must
be inferred by Gate B.

**Gate B — dictionary construction convention.** The exported operators are
`A: r × 1024` and `B: 1024 × r` with `S_p = A e_p e_pᵀ B`. Unknowns to pin down:
which z the mode basis came from, embedding grid (X3 config says 128, R1 says
`grid_opt: 64`), whether a propagation precedes the first mask, and the
conjugation convention on the A side. Determine them by rebuilding the **random**
family and matching the stored fingerprint in `AB_export.mat` / `X3/raw.mat`:

| quantity | r = 16 | r = 32 |
|---|---|---|
| ‖B‖_F² | 3.467 | 6.781 |
| ‖A‖_F² | 6.063 | 11.488 |
| ‖D‖_F² | 0.0249 | 0.0900 |
| coherence | 0.687 | 0.626 |
| effective rank | 155.2 | 330.7 |
| σ_max | 0.0192 | 0.0270 |

Also check the trained family: `sv_max` in `R1/data.csv` is 0.15769954 for
trained-AoA r = 16, and a float64 SVD of the dictionary built from
`AB_export.mat`'s `A_r16`/`B_r16` gives 0.1577 with cond 82.91 against R1's
82.954. R1 and X3 therefore agree on construction to float32 precision — your
rebuild must land in the same place.

**Gate C — the grid/precision confound.** R1 optimised and evaluated at
`grid_opt = 64` in complex64 on CUDA; X3 built its dictionaries at
`embedding_grid = 128` in float64. Two confounds sit between the R1 table and the
R6 table, and Finding 1 is only one of them. Rebuild the R1-optimised masks at
**both** grids and report both, so the reader can see how much of any change is
physics and how much is numerics.

---

## R7 — The regularised writer ★ run this first

**Hypothesis.** The r = 32 writability failure is a property of the *unregularised*
pseudo-inverse, not of the architecture. Total realisation error under a finite
plane behaves as `max(truncation residual, quantisation error)`, so there is an
interior optimum in the pseudo-inverse tolerance that the programme has never
evaluated.

**Falsifier.** If the minimum-over-tolerance 8-bit realisation error at r = 32
stays above 0.5 for **every** mask family, then no choice of regularisation
rescues r = 32 and the paper's current negative verdict stands as written.

No engine needed. Pure NumPy/SciPy on `AB_export.mat`, ~1 minute.

1. Extend `run_R6.py` to sweep the pseudo-inverse tolerance
   `tol_rel ∈ {2e-13, 1e-6, 1.22e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1}`,
   holding the target ensemble, prompt types and `T` grid fixed.
2. At each tolerance record: retained rank, reconstruction residual, **additive**
   residual (the per-token-sum path — confirm it stays equal to the direct path,
   since `D⁺_tol` is still linear and additivity must survive), `‖m‖/‖S‖`,
   `‖D⁺_tol‖_F/r` as the analytic cross-check, 8-bit error, 1 % and 5 % write error.
3. Add a **Tikhonov** arm, `D⁺_μ = (DᴴD + μI)⁻¹Dᴴ`, sweeping μ over a comparable
   range. This matters because Tikhonov is smooth in μ and is therefore the form
   R8 can differentiate through; confirm it tracks hard truncation.
4. Report the **minimum over tolerance** of the 8-bit error as the figure of
   merit, with the tolerance that achieves it and the residual paid for it.
5. Repeat on **real GPT-2 context states** from R3, not only synthetic ensembles.
   This is the one place the result could differ: truncation is favourable exactly
   when the target's energy avoids the dictionary's ill-conditioned directions,
   and R3 showed real states have debiased effective rank 14–21, far lower than
   synthetic. If real states are *more* truncation-tolerant, the result strengthens
   considerably. Report both.

**Expected shape of the answer** — a scratch run (T = 64, gaussian, 30 prompts,
seed 20260729 + r) gives:

| r | family | best tol | rank | residual | ‖m‖/‖S‖ | **8-bit** | 1 % write |
|---|---|---|---|---|---|---|---|
| 16 | trained | ≤ 1e-2 (no truncation) | 256 | 6.2e-15 | 157.5 | **0.029** | 0.050 |
| 32 | trained | 3e-3 | 737 | 0.530 | 430 | **0.545** | 0.543 |
| 32 | random | 3e-3 | 1009 | 0.129 | 1261 | **0.221** | 0.165 |

against 89.9 (trained) and 11.6 (random) at R6's machine-precision tolerance.
**r = 32 random passes the 0.5 criterion at 0.221.** r = 16 is unchanged, so no
published number moves. Confirm or refute these with the full seed count and CIs;
treat them as a target to reproduce, not as results to cite.

**If confirmed, this is the paper's r = 32 result** and §5.3, §5.4, Table 5,
§9 item 1 and the conclusion all change: from "exact but not writable at r = 32"
to "writable at r = 32 with a regularised writer, at a stated reconstruction
residual". Say plainly that the earlier verdict was an artefact of evaluating at
machine precision.

---

## R8 — Mask optimisation against the right objective

**Hypothesis.** With `‖D⁺_μ‖_F/r` as the objective — the quantity that *is* the
amplification — mask optimisation moves it, whereas R1's bulk scale-invariant
proxies could not.

**Falsifier.** If optimising `‖D⁺_μ‖_F` directly fails to improve
min-over-tolerance 8-bit error at r = 32 relative to the best round-one family,
then mask design is not the lever for writability at all, and the paper should
report a tail-conditioning obstruction that mask design cannot remove — with the
energy-conservation floor `r/‖D‖_F` attached as the reason.

1. Objective: minimise `‖D⁺_μ‖_F` at a fixed operating μ chosen from R7, with
   `‖D‖_F` reported (not constrained) so any throughput sacrifice is visible.
   Do **not** re-use effective rank or coherence as the objective; compute them
   as diagnostics only.
2. Optimise the six phase masks through the differentiable ASM in
   `train/physics.py`. Everything else at STANDARDS values.
3. Compare six families on the full metric set: flat, trained-AoA, random,
   R1-optimised, **R8-optimised**, and R8-optimised-with-throughput-penalty.
4. Report for each: effective rank, coherence, cond, σ_min, σ_max, ‖D‖_F,
   `‖D⁺_μ‖_F/r`, throughput_A, throughput_B, and min-over-tolerance 8-bit error.
5. State explicitly whether the two objectives disagree — i.e. whether the
   R8-optimised stack has *worse* effective rank than the R1-optimised stack while
   having better amplification. If so, that is the paper's design rule, cleanly
   demonstrated.

---

## R9 — `HANDOFF.md` §2, now with the regularisation axis

The originally decisive run, kept but reframed. With Gates A–C passed and A/B
rebuilt from `theta_A_r*`/`theta_B_r*`, run the R7 sweep on the **R1-optimised**
dictionary at r = 16 and r = 32.

Note the prior: R1's own `coef_amplification` column already reports 6530 for
optimised at r = 32 versus 6023 for trained-AoA, i.e. slightly worse — but those
numbers are saturated against R1's truncation ceiling (Finding 1) and are not
comparable to R6's. That is precisely why this run needs doing at a common
tolerance and a common precision.

Report the three-way comparison at matched tolerance: trained-AoA, random,
R1-optimised. Then answer the handoff question directly — **does conditioning
optimisation bring r = 32 amplification into the r = 16 range?** — and say which
of the two readings in `HANDOFF.md` §2 the data supports.

---

## R10 — Throughput audit (reporting only; loss modelling deferred)

No new simulation and no modelling decision. For every dictionary the programme
has produced, tabulate `throughput_B = ‖B‖_F²/r` and `throughput_A = ‖A‖_F²/M_cell`
and put them in `INDEX.md`.

The reason this cannot wait: `main_v3.tex` §3 assumption 1 states that insertion
loss is "not modelled and therefore not reported", and R1's objective was
scale-invariant. Those two facts together mean the optimiser was free to improve
coherence by discarding optical energy at no cost. The round-one numbers already
show a 3.5× throughput gap between trained and random masks, and R1-optimised has
18× weaker atoms than trained-AoA. A referee who computes `‖B‖_F²` will see this.

Deliverable is the table plus one paragraph stating what is and is not implied.
**Do not** add a loss model, an SNR budget or an energy figure in this round —
that is a scoping decision for the author, not something to settle inside an
experiment.

---

## R11 — End-to-end r = 32, trained in the loop

`INDEX.md` already contains the reconciliation that the paper does not:

> X3b fits an ideal `m` to a fixed target and *then* quantises, so the
> coefficient amplification hits the quantisation noise at full force, whereas X5
> trains *with* the constraint in the loop and never selects those solutions.

That is the strongest evidence in the programme that amplification binds the
*compilation strategy* rather than the architecture — and it has never been
tested at r = 32, only at r = 16 where amplification is benign.

**Falsifier.** If physics-in-the-loop training at r = 32 with 8-bit
straight-through quantisation fails to reach accuracy comparable to r = 16, then
amplification binds the architecture and not merely the compilation, and R7's
regularisation result does not generalise to the end-to-end setting.

Run X5's associative-recall task at r = 32, `M ∈ {64, 256, 1024}`, with 8-bit and
6-bit quantisation in the loop, ≥ 5 seeds, against the digital control of equal
coefficient count. Report against the r = 16 numbers on one axis.

If this succeeds while the fit-then-quantise path fails, say so prominently — it
reframes §5 and §6 and it is a more useful statement to a hardware designer than
either result alone.

---

## Reporting

Update `INDEX.md` with a round-3 section. For each of R7–R11 give the headline
number with CI, `falsifier_triggered: true/false`, and the claim tier
(demonstrated / simulated / projected). Then answer these six directly:

1. **R7** — what is the minimum-over-tolerance 8-bit realisation error at r = 32,
   at what tolerance, and at what reconstruction residual? Does r = 32 pass 0.5?
2. **R7** — do real GPT-2 context states tolerate truncation better or worse than
   synthetic ensembles?
3. **R8** — does optimising `‖D⁺_μ‖_F` move amplification where optimising
   effective rank and coherence did not? Do the two objectives disagree?
4. **R9** — does the R1-optimised dictionary bring r = 32 amplification into the
   r = 16 range at matched tolerance and precision?
5. **R10** — what is the throughput spread across mask families, and how much of
   R1's coherence improvement was bought with optical energy?
6. **R11** — does r = 32 work end to end with quantisation in the loop?

Then state which of these `main_v3.tex` claims must change, with section numbers:
§5.1's 6 × 10³ figure (Finding 1 — it currently contradicts the abstract,
Table 3, Table 5 and the conclusion, all of which say 10⁵), Table 2's missing
amplification column, §5.3, §5.4, Table 5, §7's `≈ 788` state size (computed from
X4's superseded *synthetic* M₉₀ = 394, against R3's real-activation
M₉₀/r² = 0.034 ≈ 35), §9 items 1 and 4, and the conclusion's design rule.

A clean negative remains worth more than a hedged positive. Round 2 reported that
three of four falsifiers fired, and that is why its results are usable at all.
