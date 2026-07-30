# v3 numerical programme — results index

> **Round 3 complete for R7 / R9 / R10** (2026-07-30); **R8 and R11 packaged for
> GPU, not yet run.** The headline change: **r = 32 is writable** — R7 shows the
> earlier negative verdict was an artefact of evaluating the pseudo-inverse at
> machine precision. See [§ Round 3](#round-3).
>
> Round 2 (R1–R5): three of four falsifiers triggered; two round-1 numbers
> corrected and one round-1 claim withdrawn — see [§ Round 2](#round-2).
> Rows marked ⓘ are superseded.

---


Every number below cites the script that produced it and the CSV column it came from.
Nothing here is an estimate unless the row says so.

**Engine gate.** ~~22 pass / 1 fail~~ → **23 pass / 0 fail** as of round 2
(`engine_validation_round2_clean.log`). Round 1 recorded C2 failing and
attributed it to a stale imaging LUT; **that attribution was wrong** — the bug was
in C2's own analytic reference, and fixing it clears the gate with the threshold
unchanged. See [§ Round 2](#round-2). Round-1 numbers below were produced under
the 22/23 run, but C2 is on the imaging path, which v3 never touches (v3 uses only
`asm_propagate`, and every wave/ASM scene B1–B9 passed in both runs), so none of
them are affected.

**Provenance.** Round-1 `summary.json` files carry
`"git_commit": "not_a_git_repository"` — correct at the time, as neither repo was a
git working tree. Both were initialised in round 2, so round-2 files carry real
SHAs plus `git_dirty`. `engine_source_sha256`, a SHA-256 over the five engine
source files, is retained throughout and is the finer-grained anchor.

---

## Index

| Exp | Headline number | What it decides | Script | Source column |
|---|---|---|---|---|
| **X1** | **239 usable modes** at z = 100 mm (ε = 0.05); 123 at z = 171.4 mm; PR = 313 | `r` is *not* the binding constraint — r = 16/32 sits far below the mode budget | `run_X1_mode_basis.m` | `data.csv:usable_modes` |
| **X2** ⚠ | Off-diagonal mixing **−4.3 dB** at 3 % BW (K=5, trained, path-delay); **−0.67 dB** under resonant-cell dispersion | v2's Prop. 1 is **not** retired — drift binds hard. But full predistortion is *exact* at **1.66 dB** noise cost | `run_X2_cross_frequency.m` | `data.csv:offdiag_mixing_dB`, `noise_amplification_dB` |
| **X3a** | rank(span{S_p}) = **1024 = r²** (full), but effective rank only **74** (trained, r=32); coherence **0.94** | Reachability is free; **conditioning** is the real constraint | `run_X3_memory_block.m` | `data.csv:rank_span_Sp`, `effective_rank`, `coherence` |
| **X3a.5** | Captured fraction **1.000** over the full span; **0.566** restricted to well-conditioned directions (τ=1e−2, trained r=32) | The X4 subspace is reachable in principle, ~57 % reachable in practice | `run_X3_memory_block.m` | `data.csv:captured_fraction` |
| **X3b** ⓘ | Ideal m: err ~1e−11, but **‖m‖/‖S‖ = 1.4e5**; 8-bit → ~~5307 %~~ **119 %** (R1 re-measure); 2×2 grouping → **86 %** error (r=32) | Kill-level: no achievable precision works while the dictionary is this coherent | `run_X3_memory_block.m` | `data_X3b_fidelity.csv:rel_err`, `coef_amplification` |
| **X4** ⚠ | **M₉₀ = 394**, **M₉₉ = 870** of r² = 1024 (r=32, kv-coupled) — 38 % / 85 % of r² | Compression is real but small (~2.6×), nowhere near `≪ r²` | `run_X4_context_rank.py` | `data.csv:M_90`, `M_99` |
| **X4b** ⚠ | MLP writer held-out error **0.74** (r=16) / **0.90** (r=32) at T=64; linear **0.89 / 0.95**. Slope vs T ≈ **0** (−0.024…+0.021) | The state is **not** writable by a shared additive rule through the trained dictionary — but the error does **not** accumulate with context length | `run_X4b_writer.py` | `data.csv:heldout_rel_err`, `summary.json:loglog_slope_err_vs_T_*` |
| **X4b-add** ⓘ | *(superseded by R2, which adds joint training and gating)* A **4.4×** better-conditioned dictionary (eff. rank 74 → 331) moves MLP error only **0.866 → 0.795** (r=32) | The X4b failure is **structural, not conditioning** — fixing the optics does not rescue the additive writer | `run_X4b_dictionary_family.py` | `data_dictionary_family.csv:heldout_rel_err` |
| **X5** | **optical 1.000 / paired 1.000** at M≥256; **0.849** at M=16 vs digital **0.998**; chance 0.125, `none` **0.131**, ~~`full` **0.930**~~ → **0.979** tuned (R4). MATLAB↔PyTorch parity **2.9e−6** | The block **does** learn prompt-conditioned retrieval with physics in the loop; headline claim holds | `run_X5_assoc_recall.py` | `data.csv:accuracy`, `paired_joint_accuracy` |
| **X6** | **2 O/E/O per token per block; 28 for a 14-block model** | The dominant cost, and it is electronic | `run_X6_resources.py` | `data.csv:oeo_per_token_total_model` |
| **X6b** | **1 carrier for decode, 1 for prefill** | The comb is not needed in the datapath — removes X2 from decode entirely | `run_X6b_frequency_need.py` | `data.csv:carriers_required` |

⚠ = decisive experiment that fired.

---

## Reading order

`run_all.m` executes: engine validation → X1 → X2 → X4 → X3 → X4b → X5 → X6 → X6b.
This differs from the brief's stated order for two hard dependency reasons documented
at the top of `run_all.m`: X2 needs X1's mode basis to define `A(f)` as an `r × r`
operator, and X3a.5 needs X4's subspace while X4b needs X3's dictionary.

## Two results that look contradictory and are not

**X3b says 8-bit gives a huge realisation error; X5 says 8-bit costs 0.998 → 0.998 accuracy.**
Both are right, for two separate reasons. First, X3b fits an ideal `m` to a *fixed* target
and *then* quantises, so the coefficient amplification hits the quantisation noise at full
force, whereas X5 trains *with* the constraint in the loop (straight-through estimator) and
never selects those solutions. Second — and this part is a round-1 error — the 5307 %
figure was itself inflated ~45× by an ill-conditioned `D \ T` solve; **R1 re-measures the
same stack at 119 %** with a rank-truncated pseudo-inverse. Quote the R1 number.

**X4/X4b say the architecture cannot represent or write the state; X5 says it solves the
task perfectly.** Also both right, and the reason matters: X5's task needs 8 key–value
pairs at `r = 16`, which is far inside what 1024 cells can express. X4/X4b measure whether
a *generic* context state of a real transformer fits. X5 is an existence proof at PoC
scale, not evidence about language-model scale. Do not report X5 as answering X4.

## Claim tiers

- **demonstrated** (validated engine, in simulation): X1, X2, X3a, X3a.5, X3b, X5
- **simulated** (ran, under listed idealisations): X4, X4b, R2 — synthetic ensembles.
  The real-activation arm **has now run** (R3, GPT-2 + wikitext-103) and is
  *demonstrated*; it supersedes X4's synthetic-only status for compressibility claims.
- **projected** (extrapolated / assumed inputs): X6 energy and loss rows — every
  assumed input is tagged `basis: assumption` in `X6_resources/data_inputs.csv`

## Not run

- ~~**X4 / X4b real activations**~~ — **ran in round 2** as R3 (GPT-2 small, wikitext-103).
- **R2 on real activations** — R2's arms are synthetic; the brief's R3 step 3 (arm C on real
  activations) was **not run**, so the writer verdict rests on synthetic states.
- **X6 insertion loss** — the simulation is lossless by construction
  (`PHYSICS_IDEALIZATIONS.md` §2), so this programme has not measured it.
- **θ-routing** — out of scope by the brief's framing constraint 2. There is no X7.

---

# Round 2

## Settled before any new simulation

| item | round 1 | round 2 | evidence |
|---|---|---|---|
| **Engine gate** | 22/23, C2 FAIL "stale imaging LUT" | **23/23 clean, no waiver** | `engine_validation_round2_clean.log` |
| **Provenance** | `git_commit: not_a_git_repository` | real SHAs, both repos, + `git_dirty` | `v3_py.provenance()` |
| **Uncertainty** | point estimates | ≥5 seeds, mean ± 95 % CI (t-interval; geometric for skewed positives) | `v3_py.mean_ci`, `geo_mean_ci`, `agg_seeds` |
| **Falsifiers** | none | pre-registered, frozen at construction, cannot be revised after seeing results | `v3_py.Falsifier` |

### The C2 diagnosis was wrong in round 1 — and the fix is a real bug fix

Round 1 recorded C2's failure as a stale imaging LUT and carried it forward.
That was incorrect. **The stored LUT is correct; C2's own analytic reference was
not.** It point-sampled a pixel 3.33 λ across that `gen_img_lut.m` integrates
over 4×4 physical-optics sub-cells, and it dropped the `1/d` spreading on both
legs. Correcting the reference to the same Huygens sub-cell sum the generator
uses moves the per-pixel phase error from **3.05 rad → 0.007–0.30 rad**, against
a **threshold left unchanged at 0.50**. Per `STANDARDS.md` §10 a threshold is
never loosened to hide a regression; here nothing in the engine or the dataset
changed. Engine commit `8720169`.

## R5 — X2 consolidated for `main_v2.tex` (complete, no simulation)

Full write-up: **`X2_for_v2.md`**. Headlines for §11.4:

- Uncompensated off-diagonal mixing is **−4.26 dB at 3 % BW** (K=5, trained,
  path-delay) and **−0.67 dB** under resonant mask dispersion, against v2's
  −30 dB kill criterion. **v2's Proposition 1 premise is confirmed, with margin.**
- Predistortion is **exact** — residual 2.9e−16 … 4.4e−15 across all 108 rows —
  at **1.66 dB** detector-referred noise. The residual column carries *no*
  information because `A(f)` is square and invertible; v2 should not quote it as
  the figure of merit.
- v2's V0b criterion says "gain spread under a few dB". **The two readings
  differ**: noise amplification is 1.66 dB (passes), but the gain spread of `C`
  is 15.4× ≈ 23.7 dB (does not). v2 must disambiguate.
- **Diagonal-only correction fails** (residual up to 0.98) — a distinction v2
  does not currently draw, which makes the `r²`-per-line coefficient cost
  non-optional.
- One brief claim **could not be verified**: no "≈0.37 rad → −15 dB" analytic
  estimate appears in `main_v2.tex`. Details in `X2_for_v2.md` §5.

## R1–R4 — ran on Colab T4, 2026-07-30

**Three of the four pre-registered falsifiers triggered.** All four ran ≥5 seeds
with 95 % CIs. Runtimes 135 / 172 / 313 / 231 s.

| | headline (mean [95 % CI]) | falsifier | tier |
|---|---|---|---|
| **R1** | eff. rank **224.4** [223.4, 225.5] optimised vs **156.9** [154.3, 159.5] random at r=16 → **1.43×**; **536.4** vs **330.3** at r=32 → **1.62×**. 8-bit error **0.0048** (r=16) / **0.5315** (r=32) | **TRIGGERED** | demonstrated |
| **R2** | arm C **0.762** [0.740, 0.784] (r=16), **0.887** [0.882, 0.892] (r=32); gated **0.880 / 0.934** | **TRIGGERED** | simulated |
| **R3** | real GPT-2 `M₉₉/r²` mean **0.383** (min 0.156, max 0.590); only **21 %** of layer/r cells exceed 0.50. `M₉₀/r²` mean **0.053** | **not triggered** | demonstrated |
| **R4** | tuned `full` **0.9793** [0.9451, 1.0135] vs optical M=64 **0.9985** [0.9971, 0.9999] — **CIs overlap** | **TRIGGERED** | demonstrated |

### R1 — conditioning improves a lot, but not by the mandated factor

| r | family | eff. rank [CI] | coherence | ‖m‖/‖S‖ | captured (τ=1e−2) |
|---|---|---|---|---|---|
| 16 | flat | 27.2 | 0.998 | 4860 | 0.242 |
| 16 | trained-AoA | 36.4 | 0.940 | 159 | 1.000 |
| 16 | random | 156.9 [154.3, 159.5] | 0.689 | 142 | 1.000 |
| 16 | **optimised** | **224.4** [223.4, 225.5] | **0.390** | 171 | 1.000 |
| 32 | flat | 50.6 | 0.994 | 2458 | 0.103 |
| 32 | trained-AoA | 74.4 | 0.935 | 6023 | 0.571 |
| 32 | random | 330.3 [321.0, 339.6] | 0.611 | 5850 | 0.957 |
| 32 | **optimised** | **536.4** [533.8, 539.0] | **0.304** | 6530 | 0.988 |

**Clause 1 (≥2× over random) fails — but is partly unreachable as written.** At
r = 16 the hard ceiling is r² = 256, so 2 × 156.9 = 314 is *arithmetically
impossible*; the optimised stack reaches **88 % of the theoretical maximum**. At
r = 32 the ceiling is 1024 and 2× *was* reachable (661), so the 1.62× there is a
genuine shortfall. Against the stack that actually produced round 1's failures —
trained-AoA — the gain is **6.2× (r=16) and 7.2× (r=32)**.

Coherence, which the falsifier does not test, improves **0.940 → 0.390** and
**0.935 → 0.304**, i.e. 2.4–3.1×.

**Clause 2 (8-bit ≤ 0.5) passes at r = 16 (0.0048) and misses at r = 32 by 6 %
(0.5315).**

> **Round 1 correction.** Round 1 reported X3b 8-bit error of **53.1** (5307 %)
> for the trained-AoA stack at r = 32. Round 2 measures **1.19** for the same
> stack — 45× smaller. The difference is the solve, not the optics: round 1 used
> MATLAB `D \ T` on a badly conditioned dictionary, which returns enormous
> coefficients that quantisation then wrecks. Round 2 uses an explicit
> rank-truncated pseudo-inverse (`rcond = max(D.shape)·eps`). **Round 1's most
> alarming single number was substantially a numerical artefact** and should not
> be quoted further.

Cell-count reduction is a wall that conditioning does *not* move: at r = 32, 2×2
grouping gives ≈ 0.866 error for **every** family. Write-error sensitivity is
*worse* for the optimised stack at r = 32 (0.51 at 1 %) than random (0.29),
tracking its higher amplification.

### R2 — the additive writer fails, and round 1's "structural" verdict stands

| r | A (frozen AoA) | B (frozen optimised) | C (joint) | C + gated |
|---|---|---|---|---|
| 16 | 0.738 [0.732, 0.744] | 0.842 [0.822, 0.862] | 0.762 [0.740, 0.784] | 0.880 |
| 32 | 0.909 [0.906, 0.912] | 0.920 [0.912, 0.928] | 0.887 [0.882, 0.892] | 0.934 |

Decomposition: conditioning **A→B = −0.104 (r=16), −0.011 (r=32)** — the better
dictionary made it **worse**. Training regime **B→C = +0.080, +0.033** — a real
but small gain. Net **A→C = −0.024, +0.022**, i.e. ≈ zero.

Everything sits at 0.74–0.93 against a 0.4 threshold. **Neither better
conditioning, nor joint training, nor a learned gate rescues the shared additive
writer** — gating is the worst of all. The brief's hypothesis that round 1's
"structural" conclusion was an artefact of a task-mismatched dictionary is
**rejected by its own test**.

Log-log slope of error vs T is ≈ 0 (−0.007, +0.016, +0.028), confirming round 1:
the failure is a floor, not accumulation.

### R3 — real activations are the good news, and the only falsifier that held

`M₉₉/r²` = **0.452 (r=16) → 0.314 (r=32)**; `M₉₀/r²` = **0.073 → 0.034**.
Debiased effective rank is just **14.0 / 21.3**. Real GPT-2 states are
**more compressible than any synthetic ensemble round 1 built** (correlated gave
0.656 / 0.530). Compressibility **improves with r on both metrics**, which is
what any scaling claim needs.

Per layer, `M₉₉/r²` (r=16) runs 0.541 at layer 0, dips to **0.278** at layers 2–3,
and rises to 0.590 at layer 11 — early-middle layers are the most compressible.
Spread across heads is wide (min 0.137, max 0.840), so per-head reporting matters.

### R4 — "factored beats full" is withdrawn

Properly tuned, `full` reaches **0.9793** [0.9451, 1.0135] at lr = 3e−3, against
optical M=64 at **0.9985** [0.9971, 0.9999]. **The CIs overlap, so the round-1
claim does not survive** and is withdrawn. Round 1's 0.930 was under-trained: at
lr = 1e−3 the same baseline scores 0.560, so the result was a learning-rate
artefact. The regulariser probe was correctly **skipped** — there is no effect to
explain.

The rest of the sweep, with CIs: `none` 0.129 [0.121, 0.138] (chance 0.125 ✓),
digital ≈ 0.9996–0.9999 at every M, optical 0.849 [0.800, 0.898] at M=16 rising
to 0.9985 at M=64. **M = 64 is the honest headline** — 4× compression at r = 16,
where M = 256 *is* r² and buys nothing.

The R1-optimised stack at M=16 gives **0.854** [0.752, 0.956] vs 0.849 for the
trained-AoA stack — an improvement **well inside the noise**. Better dictionary
conditioning does *not* measurably help the compressed end of X5.

> **Caveat on the `full` CI.** Its upper bound is 1.0135, above the 1.0 an
> accuracy can reach. A t-interval is the wrong tool near a bound; a Wilson or
> logit interval would be correct. The overlap conclusion is unaffected (the
> means are 0.979 vs 0.999 and the lower bounds straddle), but the number as
> printed is not a possible accuracy.

### Provenance note for the Colab runs

Round-2 `summary.json` files record `git_commit: not_a_git_repository` — Colab
has no git tree. The anchor is `engine_source_sha256 = 28f8d632…`, which is
exactly `sha256(train/physics.py)` because that is the only engine file in the
bundle; it is **byte-identical** to the local copy at engine commit `a897dcc`.
`provenance()` now records which files were hashed so this is self-evident.


---

# R6 — Closed-form additive writer (post-round-2 correction)

**Falsifier NOT triggered. R2's "structural" conclusion is withdrawn.**
Full write-up: **`R6_closed_form_writer/VERDICT.md`**.

A shared additive writer exists in closed form, `g(z) = D⁺ vec(φ(k)vᵀ)`, and is
exactly additive because `D⁺` is linear and `span{S_p} = C^{r×r}` (X3a). Measured
on the round-1 operators in `AB_export.mat`:

| r | dictionary | closed-form additive error | R2 learned writer |
|---|---|---:|---:|
| 16 | trained-AoA | **6.4e−15** | 0.738 / 0.762 |
| 16 | random | **3.3e−15** | 0.842 |
| 32 | trained-AoA | **8.7e−12** | 0.909 / 0.887 |
| 32 | random | **9.9e−13** | 0.920 |

Eleven to fourteen orders of magnitude. Exactness follows from the span and is
therefore independent of prompt statistics, so it is not a distribution artefact.
**R2 measured a learnability failure of an MLP, not a property of the additive
rule**, which also explains why a better-conditioned dictionary made the learned
writer *worse* (A→B = −0.104).

What binds instead is coefficient amplification `‖m‖/‖S‖`, i.e. conditioning:

| r | dictionary | ‖m‖/‖S‖ | 8-bit | 1 % write |
|---|---|---:|---:|---:|
| 16 | trained-AoA | 156 | 0.030 | 0.048 |
| 16 | random | 141 | 0.008 | 0.011 |
| 32 | trained-AoA | 1.6e5 | 92.3 | 16.2 |
| 32 | random | 5.0e4 | 8.9 | 4.4 |

**Exact and practically usable at r = 16; exact but not writable at r = 32 on
either round-1 dictionary.** This unifies R2 with X3a/R1: the binding constraint
throughout is conditioning, not additivity.

**Highest-value remaining run:** export `A`/`B` for the R1-optimised stack and
re-run `run_R6.py`. If optimisation brings r = 32 amplification into the r = 16
range, the architecture scales and the paper's story is materially stronger.

---

# Round 3

Findings 1–3 from the round-3 brief were **reproduced before anything was built
on them** (`round3_verification/`). Gates A and B **pass**; Gate C found a
confound the brief did not anticipate. R7, R9, R10 ran locally; **R8 and R11 are
packaged for GPU and not yet run**.

## Reproduction gates

| gate | result |
|---|---|
| **A** propagator vs `mode_basis.mat` | **PASS** — usable-mode counts exact (400/239/123/63/25/4), PR 313.4 at z=100 mm, top-32 eigenvalues agree to **1.7e−15 … 1.9e−14** |
| **B** dictionary convention | **PASS** — every stored fingerprint within **1e−3** relative; trained σ_max 0.157692 vs R1's 0.15769954 |
| **C** grid/precision confound | r=16: grid 64 vs 128 differ **1.0 %**. r=32: **237 %** (`pinv_frob/r` 10841 vs 3218; cond 3364 vs 597) |

**Gate B's "unknown" was not unknown.** The brief says the mode-basis distance
"must be inferred". It is fixed in code: `run_X3_memory_block.m` sets
`z_side = K_side × L_mm = 120 mm`, cached as `_cache/modebasis_z120.0000_g256.mat`.
That value is **not** one of `mode_basis.mat`'s six distances, which is why it
looked missing.

**Gate C is a correction to my own round-2 reasoning.** I justified `GRID = 64`
by checking effective rank at grid 64 vs 128 (36.40 vs 36.38) — a *bulk*
statistic. Gate C shows the *tail* differs by 237 % at r=32. That is Finding 3's
lesson applied to the methodology that produced Finding 3: bulk agreement does
not license tail conclusions. **All round-3 numbers use grid 128** (the X3/R6/R7
convention).

## Findings, as reproduced

- **Finding 1 — confirmed.** R1's reported `cond = 7915` at r=32 is **96.6 % of
  its own 8192 ceiling** (`1/rcond` for complex64), i.e. saturated. At R1's
  tolerance the amplification is **6493** (brief said 6391; I used the analytic
  form rather than re-sampling). At r=16 true cond is 82.9, below both
  tolerances, so R1 (159.3) and R6 (157.6) agree. **HANDOFF §3 item 4 is closed —
  mechanism identified.**
- **Finding 2 — confirmed in form, but it is a proxy, not an identity.** Measured
  ratios `(‖D⁺‖_F/r) / (‖m‖/‖S‖)` are **1.010 / 1.005 / 1.060 / 1.158**, against
  the brief's 0.988 / 1.005 / 1.008 / 1.123. The closed form assumes **isotropic**
  targets; real states are structured, and the residual grows exactly where
  conditioning is worst. Fine as a differentiable objective (that is what R8 uses),
  but it should be described as accurate to ~1–16 %.
- **Finding 3 — confirmed.** At r=16, optimisation improved cond **36×** and made
  amplification **significantly worse** (159.3 → 171.2, CI [168.2, 174.2]) by
  shrinking `sv_max` **19×**. Also: the brief's **6530** is the *geometric* mean
  in `data_aggregate.csv`; the arithmetic mean is **7661** and the 15-seed spread
  is **2670–19598**.

## R7 — the regularised writer. **Falsifier NOT triggered.**

Min-over-tolerance 8-bit (I/Q) error at T=64, 5 seeds:

| r | family | best tol | rank | residual | ‖m‖/‖S‖ | **8-bit** | at machine prec. |
|---|---|---|---|---|---|---|---|
| 16 | trained-AoA | 2e−13 | 256 | 6.5e−15 | 156 | **0.0294** | 0.0295 |
| 16 | random | 2e−13 | 256 | 3.3e−15 | 142 | **0.0072** | 0.0072 |
| 16 | R1-optimised | 2e−13 | 256 | 2.9e−15 | 178 | **0.0052** | 0.0052 |
| 32 | trained-AoA | 3e−3 | 737 | 0.534 | 430 | **0.548** | 84.0 |
| 32 | random | 3e−3 | 1009 | 0.121 | 1291 | **0.221** | 9.10 |
| 32 | **R1-optimised** | 3e−3 | 1021 | **0.053** | 1907 | **0.124** | 0.188 |

**r = 32 clears the 0.5 criterion for two of three families**, best at 0.124 with
only a 5.3 % reconstruction residual. r=16 is unchanged, so **no published r=16
number moves**. Under **Tikhonov** all three clear it (0.478 / 0.206 / 0.110) and
it slightly beats hard truncation (ratios 0.87–0.93) while being smooth in μ.

**Additivity survives regularisation** — max deviation **1.7e−13** — verified
explicitly at two tolerances per configuration, not assumed.

**Real GPT-2 states behave the same as synthetic**, not better: 0.516 / 0.220 /
0.124 (spread across 3 layers) vs 0.548 / 0.221 / 0.124. The hoped-for
strengthening from low real effective rank does **not** appear.

> *Reporting correction:* the real arm's five seeds reuse one deterministic prompt
> set, so its seed CI collapsed to zero width. It is re-reported with the
> across-**layer** spread in `data_real_layer_spread.csv`. A zero-width interval
> that reflects no resampling is worse than saying what was varied.

## R9 — HANDOFF §2, at matched tolerance and precision

**Neither reading in HANDOFF §2 verbatim.** r=32 optimised amplification is
**3218** — it does *not* fall into the r=16 range (142–178; it is **18× above**),
but it does not "stay near 1e5" either: it is **50× better** than trained-AoA
(1.62e5). Combined with R7's regularisation the 8-bit error reaches **0.124**.
So **r=32 becomes usable through conditioning *and* regularisation together,
neither alone.**

R1's own table said optimised was *worse* than trained-AoA at r=32 (7661 vs 6023).
That comparison was invalid for two independent reasons, both fixed here:
saturation against R1's own tolerance (Finding 1), and evaluation at grid 64
(Gate C).

## R10 — throughput audit (reporting only)

| r | family | `throughput_B` | vs trained | coherence |
|---|---|---|---|---|
| 16 | trained-AoA | 0.755 | 1.00 | 0.941 |
| 16 | random | 0.217 | 0.29 | 0.687 |
| 16 | R1-optimised | 0.161 | 0.21 | 0.613 |
| 32 | trained-AoA | 0.741 | 1.00 | 0.935 |
| 32 | random | 0.212 | 0.29 | 0.626 |
| 32 | R1-optimised | 0.160 | 0.22 | 0.504 |

Spread **4.7×**. At r=16, coherence improved 1.5× while `throughput_B` fell
**4.7×**; at r=32, 1.9× against 4.6×. `main_v3.tex` §3 assumption 1 does not model
insertion loss and R1's objective was scale-invariant, so the optimiser could buy
coherence with optical energy at zero cost in its own objective — and it did.

**What this does not imply:** no loss model, SNR budget or energy figure is added
here. Whether a 4.7× throughput reduction is affordable needs a link budget this
programme has not built. That is a scoping decision, not an experiment.

## R8 — mask optimisation against the amplification itself. **Falsifier TRIGGERED.**

R8-optimised reaches min-over-tolerance 8-bit **0.197** at r=32 against the best
round-one family (R1-optimised) at **0.127**. Trigger condition met.

**But R8 won decisively on the objective it was given**, and the failure has a
specific, diagnosed cause:

| r | family | objective (mu=1e-7) | machine-precision amplification | frac. sigma < sqrt(mu) |
|---|---|---|---|---|
| 16 | R1-optimised | 177.8 | 178.4 | 0.000 |
| 16 | **R8-optimised** | **34.8** (5.1x better) | **34.8** | 0.000 |
| 32 | R1-optimised | 504.0 | 3218 | 0.034 |
| 32 | **R8-optimised** | **268.6** (1.9x better) | **99872** | 0.039 |

**The objective at fixed mu is blind below sqrt(mu).** Singular values with
sigma^2 << mu contribute sigma^2/(sigma^2+mu)^2 -> 0, so the optimiser may let
them collapse for free -- and did. At r=16 nothing falls below sqrt(mu) and R8
wins everywhere; at r=32 3.9 % does, and machine-precision amplification diverges
31x. The evaluation metric (min-over-tolerance hard truncation) probes exactly
that blind region.

**Two things R8 did confirm.** (i) The scale-dependent objective **fixed the
throughput problem** Finding 3 predicted: throughput_B 0.161 -> **0.876** at
r=16, where R1's scale-invariant objective had thrown 4.7x of the energy away.
(ii) **The two objectives genuinely disagree** -- R8-optimised has *worse*
effective rank (167.7 vs 225.7 at r=16) while having 5.1x better amplification
and 5.4x better throughput. That is the paper's design rule, cleanly shown.

> **The falsifier's stated inference does not follow.** It says a trigger means
> "mask design is not the lever for writability at all". This programme's own
> data contradicts that: R1-optimised reaches 0.127 against trained-AoA's 0.545,
> a **4.3x improvement from mask design alone**. What failed is *this objective
> at a fixed mu*. The fix is to anneal mu, optimise min-over-tolerance directly,
> or impose an explicit sigma_min floor. Recorded as triggered; not revised.

## R11 — end-to-end r = 32. **Falsifier not triggered, but the test has no power.**

r=32 optical 8-bit reaches **1.0000** at M=64 (optimised stack) against r=16's
0.9979 -- CIs overlap, so the trigger condition is not met.

**That verdict is close to uninformative.** **163 of 180 runs (91 %) land at
exactly 1.0000**, and **118 of 120 at r=32 (98 %)**. The minimum accuracy
anywhere is 0.991. The 8-key/8-value recall task is far inside capacity at r=32
for every M swept.

**Do not read this as evidence that amplification fails to bind the
architecture.** It is evidence that this task never probed the regime. A rerun
needs *more key-value bindings* -- not smaller M, since M=64 at r=32 is already
the same 16x compression ratio as the informative M=16 point at r=16, and it
still saturates.

*Display note:* logit_ci clips at eps = 1/(2n*100) = 1e-3, so a true 1.0000
prints as 0.9990 with a zero-width interval.

---

# Round 4

Round 4 reruns the two round-3 experiments whose specifications were wrong
(R8 → R12, R11 → R13), after first testing the model they were to be optimised
against. Gate D ran locally; **R12 and R13 are packaged for Colab and not yet
run** — no numbers are reported for them.

## Gate D — validate the error model out of sample. **Falsifier TRIGGERED, narrowly.**

`GateD_error_model/` · 3240 cells · 5 seeds · 4 quantiser conventions ×
3 bit depths × 3 predictors · CPU, ~3 min

Round 3 closed by asserting `err ≈ sqrt(residual² + (c·κ_F/r)²)` with
`c ≈ 3.4e-4`, fitted on the same points that suggested it. Gate D refits it and
tests it on three held-out splits (by rank, by family, by tolerance).

**The model largely holds.** `c = 3.2e-4`, within 6 % of the round-3 claim.
Held-out median |relative error| ≤ **10.9 %** against a 25 % limit, with
log-correlation **0.998–1.000** on every split. But the pre-registered *bias*
limit was ±10 % and one split reached **10.85 %**, so the falsifier is recorded
as triggered. Its stated consequence — R12 must not use the *fitted* model as
an objective — is honoured, at no cost: R12 optimises **κ_F itself**, which
carries no fitted constant.

| held-out split | median abs rel err | signed bias | log corr |
|---|---|---|---|
| fit r=16 → test r=32 | 0.036 | +0.000 | 0.998 |
| fit r=32 → test r=16 | 0.109 | **+0.109** | 1.000 |
| fit non-optimised → test R1-optimised | 0.069 | +0.069 | 1.000 |
| fit coarse tol → test fine tol | 0.084 | −0.005 | 0.999 |
| fit fine tol → test coarse tol | 0.036 | +0.019 | 1.000 |

**Two methodological errors were found and fixed inside the gate itself**, both
of which had inflated the apparent problem:

* *The estimator, not the model, was biased.* Least squares through the origin
  is set almost entirely by the largest cells when `err` spans five orders of
  magnitude, and over-predicted everything else by ~90 % — while log-correlation
  stayed at 0.996, i.e. the model ranked correctly all along. The pass criterion
  is relative, so the fit is now in log space. Bias fell from +90 % to +2 %.
* *The `1/r` was asserted, not fitted.* Fitting the exponent gives **p = 0.85**
  at 8 bits, drifting 1.15 → 1.00 → 0.85 as bit depth goes 4 → 6 → 8. `p = 1`
  sits inside that range, and the residual 10.9 % bias on the rank split is
  exactly the symptom of holding it fixed.

### ★ The brief's prediction about the fixed-range DAC does not hold

The round-4 brief expected a fixed-range DAC to make the scale-**dependent**
`‖m‖/‖S‖` govern, which would have vindicated R8's objective. Measured:

| convention | κ_F | ‖D⁺‖_F | ‖D‖_F |
|---|---|---|---|
| per-prompt I/Q | **0.0038** | 0.756 | 1.541 |
| per-prompt amp/phase | **0.0017** | 0.752 | 1.425 |
| fixed range, sized to dictionary | **0.0042** | 0.783 | 1.591 |
| fixed range, **absolute rail** | **0.3206** | 1.047 | 1.185 |

*(held-out log-MSE; lower governs)*

**κ_F wins under every convention, by ~200×.** Sizing a rail to the ensemble
cancels dictionary gain exactly as a per-prompt gain does, so the two
"different" quantiser models are **one design problem, not two**.

Under a genuinely **absolute** rail — one specified before the dictionary
existed — every predictor fits badly (0.32 against 0.004) because the dominant
failure is **clipping, not quantisation**: up to **99.99 %** of DAC words
saturate, and error stops improving with bit depth (`α_bits` = **0.20** against
**1.01** elsewhere). That makes the scale-dependent quantity a **constraint**,
`max|m| ≤ rail` — which is where it legitimately returns, and it is why R12's
second arm minimises a smooth `max|m|` rather than R8's 2-norm. An L2 objective
will happily trade one huge coefficient for many small ones; that is the trade
that clips.

**Bit scaling confirmed:** `err ∝ 2^−b` to within 1.3 % (`α_bits` = 1.013 /
1.002 / 1.000) for all three dictionary-referenced conventions.

## R12 — mask optimisation. **Falsifier TRIGGERED, and the run is DEFECTIVE at r = 32.**

`R12_calibrated_objective/` · 5 seeds · T4, 25.3 min

| r | family | min-over-tol 8-bit | clip frac (abs rail) | throughput_B | kappa_F | eff. rank |
|---|---|---|---|---|---|---|
| 16 | trained_AoA | 0.0308 | 0.0002 | 0.755 | 1437 | 36.4 |
| 16 | R1_optimised | **0.00515** | 0.681 | 0.161 | 277 | 225.7 |
| 16 | R12_kappaF | 0.00534 | 0.426 | **0.500** | 281 | 217.2 |
| 16 | R12_rail | 0.00748 | **0.105** | 0.560 | 363 | 153.0 |
| 32 | R1_optimised | **0.119** | 0.866 | 0.160 | 1.125e4 | 540.1 |
| 32 | R12_kappaF | 0.319 | 0.994 | 0.489 | 1.562e4 | 145.7 |
| 32 | R12_rail | 0.188 | **0.160** | 0.485 | 1.168e4 | 298.8 |

**At r = 16 the result is real and is a throughput result, not a writability
one.** R12_kappaF ties R1-optimised (0.00534 vs 0.00515) while holding
throughput at **0.500 against 0.161 — 3.1x the optical energy**. The trade curve
between them is nearly flat: 3.1x throughput for ~4 % worse writability. The
constraint was binding on all five seeds, so 0.161 was not gratuitous waste;
it was buying something, and R12 shows most of it can be bought back.

**At r = 32 the arm is invalid, for two reasons, and neither is the design
premise the falsifier was testing.**

*Defect 1 — the constraint was never satisfied.* kappaF scored at throughput
0.4888 and rail at 0.4846 against a required 0.5, so **neither arm was
evaluated at a point meeting that threshold**. The rail arm's recorded loss is entirely that
artefact: it beat R1-optimised on its own target **5.4x** (clipping 0.160 vs
0.866). The cause was a design error in R12 — `lam*relu(0.5-thr)^2` is an
*exterior* penalty whose optimum sits where `|grad f| = 2*lam*violation`, i.e.
strictly inside the violated region, meeting the constraint only as `lam -> inf`. It was
described in the R12 source as "exactly zero once satisfied, so it biases
nothing"; the penalty *value* is, the *optimum* is not. Fingerprint: violation
3e-4 at r = 16 against **1.1e-2 at r = 32**, 37x larger, where the objective
gradient is far bigger.

*Defect 2 — the objective was blind to the spectrum that decides the score.*
Measured directly:

| r | frac(sigma < sqrt(mu)) | kappa_F(mu=1e-7) | kappa_F(machine) | ratio |
|---|---|---|---|---|
| 16 | 0.000 | 276.1 | 277.1 | **1.0x** |
| 32 | 0.034 | 2950.4 | 18830.0 | **6.4x** |

At `MU_OP = 1e-7`, inherited from R8 without re-examination, the objective
cannot see a factor of **6.4** at r = 32 and sees everything at r = 16 —
exactly where R12_kappaF tied and where it lost 2.7x. It drove `kappa_F(mu)`
down while the **evaluated** kappa_F rose 1.125e4 -> 1.562e4 and effective rank
collapsed **540 -> 146**.

> ### ★ This settles the round-3 / round-4 disagreement about R8
>
> Round 4's brief attributed R8's failure to scale-invariance. Gate D confirmed
> kappa_F is the right scale-invariant quantity; R12 fixed the scale-invariance
> — **and the failure returned unchanged.** The fixed mu was the lever all
> along; scale-invariance was second order. Finding 3 should be restated
> accordingly.

**The rail arm is the one that worked, and it explains why.** At r = 32 it held
effective rank at 298.8, achieved better kappa_F than the kappa_F arm
(1.168e4 vs 1.562e4) and better writability (0.188 vs 0.319) — while targeting
none of those. Minimising `max|m|` is **self-regularising**: a collapsing sigma
blows up some coefficient, so the infinity-norm objective sees the tail the
Tikhonov 2-norm objective is blind to.

R12 stands as recorded. **R14 (below) reruns it with both defects fixed and
supersedes its r = 32 arm** — 10/10 runs at throughput_B >= 0.5 against R12's 0/10, effective
rank 146 -> 292, kappa_F 15620 -> 12018. R12's **r = 16 arm remains valid and
is still the best writability result at that rank**: the blind region is empty
there (0.0 % of sigma below sqrt(mu)), so its single-mu objective was correctly
specified, and R14's mu-grid is over-regularised by comparison (0.00534 against
0.0121).

## R13 — end-to-end r = 32. **Falsifier TRIGGERED. The rerun has power.**

`R13_end_to_end_K_sweep/` · 600 runs · 5 seeds · T4, 84 min

**47.5 % of 8-bit cells are informative, against R11's ~0 %.** Ceiling
saturation fell from R11's 91 % to **17.5 %**; a further 35 % sit at the floor
(see the correction below), so 52.5 % are uninformative at one end or the
other. Optical is separated-and-worse in **six** cells against a threshold of
two: (16,16), (16,64), (16,256), (32,64), (32,256), (32,1024).

Held-out accuracy at 8 bits, digital / optical:

| K | chance | M=16 | M=64 | M=256 | M=1024 | regime |
|---|---|---|---|---|---|---|
| 8 | 0.125 | 0.999/0.979 | 1.000/1.000 | 1.000/1.000 | 1.000/1.000 | **ceiling** — R11's regime |
| 16 | 0.0625 | 0.827/0.324 | 0.965/0.667 | 0.960/0.839 | 0.945/0.933 | **informative** |
| 32 | 0.0313 | 0.079/0.081 | 0.193/0.140 | 0.327/0.191 | 0.329/0.267 | **informative** |
| 64 | 0.0156 | 0.016/0.019 | 0.016/0.022 | 0.019/0.033 | 0.018/0.041 | **floor** |
| 128 | 0.0078 | 0.007/0.007 | 0.008/0.007 | 0.009/0.008 | 0.008/0.008 | **floor** |

**The limiter is not quantisation.** Optical accuracy is flat in bit depth —
0.3245 / 0.3263 / 0.3287 at 8 / 6 / no quantisation (K=16, M=16), and
0.6663 / 0.6558 / 0.6683 at M=64. The *unquantised* optical path is just as
bad. So the binding constraint is the **fixed dictionary's capacity**, not
write precision, and no DAC improvement recovers these cells. That is narrower
and stronger than the falsifier's own wording ("the realisation").

This reframes round 4. Gate D, R12 and R14 all concern writing a target
*accurately* into a given dictionary; R13 says that at K = 16, r = 32 the
target is **not reachable at all**, however precisely it is written. Two
different failures, and the paper must keep them apart.

**At K >= 64 the digital control fails too** — 1.2x chance at K = 64, exactly
chance at K = 128. That is the rank-32 state cap binding on *both* pathways
(64 bindings cannot live in a rank-32 matrix), so nothing about optics is
readable there. All six falsifier losses lie in the informative middle, so the
verdict holds.

> **Label correction, applied after the run.** `uninformative` originally
> flagged only ceiling saturation, because the ceiling was the only failure
> round 3 ever saw. Cells pinned at *chance* are equally uninformative, and at
> K = 64 optical reads "better" than digital (0.0410 vs 0.0184) purely as noise
> at 1-3x chance — exactly the number a floor label exists to stop anyone
> quoting. `at_ceiling`, `at_floor` and `acc_over_chance` are now in `data.csv`
> and `data_agg.csv`, and `frac_cells_at_floor` in `summary.json`. The
> falsifier verdict is unchanged; the first reported figure of "17 of 20
> informative" was wrong and is superseded by 47.5 %.

## R14 — R12 rerun with both defects fixed. **Falsifier NOT triggered.**

`R14_mu_robust/` · 5 seeds · T4, 6.6 min

**Both R12 defects are verifiably repaired at r = 32:**

| | R12 | **R14** | R1_optimised |
|---|---|---|---|
| runs below throughput_B = 0.5 | 10/10 | **0/10** | (0.160, below) |
| effective rank | 145.7 | **292–297** | 540.1 |
| kappa_F | 15620 | **11821–12018** | 11246 |

All twenty runs reach throughput_B >= 0.5. The mu-grid objective stopped the rank
collapse and brought kappa_F back to within 7 % of R1-optimised, from 39 %
worse. The augmented Lagrangian plus restoration phase met the threshold on
every run, where R12's exterior penalty had reached it on none at r = 32.

**Result at r = 32, all at throughput_B >= 0.5:**

| family | min-over-tol 8-bit | clip frac (abs rail) | throughput_B | eff. rank |
|---|---|---|---|---|
| R1_optimised | **0.1190** | 0.8664 | **0.160** | 540.1 |
| R14_mu_robust | 0.1845 [0.158, 0.216] | 0.9972 | 0.509 | 292.1 |
| R14_rail | 0.1969 [0.190, 0.204] | **0.1464 [0.114, 0.179]** | 0.501 | 296.5 |

The **rail arm wins** — clipping 0.1464 against 0.8664, **5.9x**, at throughput
0.5010 with 5/5 seeds at or above 0.5. The falsifier is therefore not triggered.

**The mu-robust arm still does not beat 0.119 on writability, and the reason
reframes the question: R1-optimised sits well below that threshold.** Its throughput is
0.1602, far under the 0.5 floor — that number buys writability by discarding
84 % of the optical energy, and would not be chosen if optical
energy were scarce. Among designs at or above the 0.5 threshold the best writability reached is ~0.185. So
fixing the blindness was necessary but not sufficient, and there is a real,
quantified trade at r = 32:

> **3.1x throughput costs 1.55x writability at r = 32**, where the same 3.1x
> cost only ~4 % at r = 16 (R12: 0.00534 against 0.00515). The trade curve is
> nearly flat at r = 16 and genuinely steep at r = 32.

### ★ The mu-grid is the right fix at r = 32 and a mis-specification at r = 16

At r = 16, R14_mu_robust reaches **0.0121 against R12_kappaF's 0.00534**, with
effective rank 77 against 217. The grid spans mu = 1e-5, which over-regularises
a spectrum that has **no blind region at all** at r = 16 (measured: 0.0 % of
sigma below sqrt(mu), kappa_F(mu) = kappa_F(machine) to 1.0x). The general rule
is to match mu to where the spectrum actually sits, not to fix a grid and apply
it at every rank. Reported rather than tuned away: R14's grid was pre-registered
before the run.

### Design rule this supports

**Minimise `max|m|`, not kappa_F.** The rail objective wins its own target 5.9x
at r = 32 and 6.2x at r = 16, holds effective rank at 296 (against the kappa_F
arm's 292 here, and R12's collapsed 146), and stays competitive on writability
at both ranks (0.0076 and 0.197). The kappa_F arm meanwhile clips at **0.997**
under an absolute rail — catastrophic. The infinity-norm objective is
**self-regularising**, because a collapsing sigma blows up some coefficient and
is therefore always visible to it; the 2-norm objectives are not, which is the
single mechanism behind R8's failure, R12_kappaF's failure, and R14_mu_robust's
poor clipping alike.

*Provenance note:* `git_commit` reads `not_a_git_repository` and only
`train/physics.py` was hashed — Colab is not a git repo, and the MATLAB
`room_editor/*.m` files are deliberately absent from the bundle since Colab
runs no MATLAB. Round 2's real-commit requirement is met for local runs only
(Gate D). Runtime of 6.6 min against a 55–70 min estimate is accounted for:
R14 omits the `random` reference family, removing ten CPU-side
`evaluate_family` calls (a 1024x1024 complex SVD each), with the remainder
Colab GPU variability. Config verified in `summary.json`: 250 steps, 5 seeds,
full mu grid, both ranks.

## Housekeeping

* **0.124 vs 0.1272 reconciled.** They are not two measurements. R7 gives
  **0.124 [0.111, 0.139]** (geometric mean, 5 seeds, T = 64, 30 prompts);
  R8's 0.1272 is a **single seed** of that same distribution, and falls inside
  the interval. **Canonical value: 0.124 [0.111, 0.139].** Do not quote 0.1272.
* **Table 2 of `main_v3.tex` corrected.** It was grid-64 and is now labelled as
  such. A second and more serious problem was found: the optimised row is a
  **mean over three different coherence weights** (w = 0, 0.5, 2), so it
  describes no actual stack — coherence 0.390 is the mean of 0.616/0.292/0.264.
  The stack carried into every later experiment is the w = 0 member (coherence
  0.613 at grid 128). Both caveats are now in the caption.
* **`logit_ci` resolution fixed.** It clipped at 1/(2n·100) = 1e-3, printing a
  true 1.0000 as 0.9990 with a zero-width interval — which is part of why R11's
  saturation was easy to miss. It now takes `n_trials` and clips at the real
  evaluation resolution (1/4096 → 0.99988).
* **HANDOFF items 3 and 4 closed.** Item 3 (bit-depth convention) was listed as
  cosmetic and turned out to be load-bearing; see Gate D above. Item 4 (the
  6×10³ amplification figure) is dropped, not re-derived.

## Answers to the six questions

**1. Does the calibrated error model predict R7's errors out of sample?**
Yes for ranking, largely yes for magnitude, with one caveat. Held-out median
|rel err| ≤ 10.9 % (limit 25 %) and log-correlation 0.998–1.000 on all five
splits. It fails the ±10 % *bias* limit on one split by 0.85 points, traceable
to the asserted `1/r` (fitted exponent 0.85 at 8 bits). `c = 3.2e-4` confirms
round 3's 3.4e-4 to 6 %.

**3. Do the two quantiser conventions select different masks, and which is
realistic?** *Partially answerable now, and the answer is not the expected one.*
They do **not** pose different design problems, provided the DAC range is sized
to the dictionary — κ_F governs both, by ~200× in log-MSE. A different problem
appears only under an *absolute* rail, and there the difference is not a
different cost function but a **hard constraint**, because the failure is
clipping. Which is realistic is a hardware question the paper must state: if
the modulator gain can be trimmed per prompt, or the rail is specified after
the dictionary, κ_F is the design rule; if the rail is fixed in advance,
`max|m| ≤ rail` is a hard constraint that must be met before κ_F matters.

**2. Does optimising the full model beat 0.124 at r = 32? What term dominates?**
**No.** The best design at or above the 0.5 threshold reaches 0.1845 [0.158, 0.216] against 0.119 —
but 0.119 is measured at throughput 0.160, far below that threshold, so the comparison is not
like for like. Among admissible designs 0.185 is the floor found here. The term
that dominates is the **sub-√μ tail**: at μ = 1e-7 it hides a factor of 6.4 in
κ_F at r = 32 and 1.0 at r = 16. Making it visible (R14) recovers effective
rank 146 → 292 and κ_F 15620 → 12018, but does not close the writability gap,
because the remaining gap is a genuine throughput trade rather than an
optimiser artefact.

**4. Is r = 32 writability achievable at throughput_B ≥ 0.5?**
**Yes, at 0.185 — not at 0.119.** All twenty R14 runs reach throughput_B >= 0.5. R1-optimised's
0.119 requires throughput 0.160, i.e. spending 84 % of the optical energy. At r = 16 the answer is near-free parity
(0.00534 against 0.00515 at throughput 0.500 vs 0.161); at r = 32 the same
3.1x throughput costs 1.55x writability. The trade is flat at r = 16 and steep
at r = 32.

**5. At what K does r = 32 accuracy degrade with quantisation in the loop?**
Degradation begins at **K = 16**, but *not from quantisation* — optical accuracy
is flat in bit depth (0.3245 / 0.3263 / 0.3287 at 8 / 6 / none). At K = 32 both
pathways degrade together; at K ≥ 64 both sit at chance, so the rank-32 state
cap, not the optics, is what binds there.

**6. How far down in M does r = 32 stay usable?**
At K = 16 the optical path recovers monotonically with M — 0.324 → 0.667 →
0.839 → 0.933 against digital's 0.945. **M = 1024 is usable** (within 0.012 of
digital), M = 256 marginal (gap 0.121), M ≤ 64 not. At K = 8 every M ≥ 64
saturates, so that row carries no information.
