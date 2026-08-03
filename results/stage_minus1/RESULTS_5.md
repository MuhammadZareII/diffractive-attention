# Stage −1 — results to date

**Experiment:** digital surrogate ladder for trained attention heads.
**Question:** does a *quadratic* function class — what strict free-space
diffractive optics can physically compute — reproduce a trained attention head,
or is the exotic χ⁽³⁾ intensity-dependent element needed?
**Deliverable number:** the **S4 − S3 gap at a given rank R**.

**Status: steps 1–5 of 6, with L5 partial.** L1–L4 and L2S have run. **L5 ran
on an A100 and reached 11 of 24 cells (4 h 48 m) before the Colab session
disconnected (§4.8).** Two real gap-at-R points now exist. The pre-registered
headline — the gap at R=64 — does **not**, and neither does any full-softmax
measurement.

| stage | what | status |
|---|---|---|
| `test_algebra` | known-answer checks on the machinery | pass (1 declared exemption) |
| L1 | smoke, 200 sentences, real BERT-tiny | ran — **superseded**, §7 |
| L2 | synthetic known-answer validation, 2 regimes | **pass, 4/4** (re-run, §4.2) |
| **L2S** | **starvation sweep: advantage vs capacity** | **ran ★ see §4.6** |
| L3 | BERT-tiny extraction, 10k sentences, both layers | **pass** |
| L4 | S0/S1 closed form + guard-3 SGD cross-check | **pass (after a fix)** |
| **L5** | **ladder slice → first real S4−S3 gap** | **PARTIAL, 11/24 ★ §4.8** |
| Colab grid | rank sweep, all teachers, ≥5 seeds, controls | not run |

> **The synthetic starvation model did not survive contact with real data.**
> §4.6 predicted the trilinear advantage would collapse to **1.21×** at the
> capacity fraction real BERT-tiny allows, because at full capacity L2 measured
> **36×** and most of that was capacity rather than polynomial order. On the
> real head the advantage is **larger and rising with rank**: **1.147×** at
> R=4 (0.098 % capacity) and **≥1.741×** at R=16 (0.391 %) — already above the
> prediction at a quarter of the capacity it was made for.
>
> So §4.6 is now a *refuted prior*, not a result to quote. The honest summary is
> §4.8's two gap-at-R points, both flagged with what is still missing.

> **The standing framing rule is unchanged and matters more than ever.** Every
> claim is a gap **at a stated R**. S4 needs R = 4096 to represent this teacher
> exactly; the measured points sit at 0.098 % and 0.391 % of that. Nothing here
> licenses an R-free statement about optics.

---

## 1. Why the experiment exists

A diffractive network is linear in the input field and a photodetector squares
once, so a strict optical stack computes **quadratic** functions of the token
fields, `X†QX`. Unnormalised attention is `(q·k_j)v_j`, which is **cubic** in
the raw hidden states. Depth and pixel count buy better coverage of the
quadratic coefficients; they never create the missing third-order basis
functions. One χ⁽³⁾ element mid-path does create them, and it is the one exotic
component in the proposed hardware.

Everything here is **digital**. No optics, no wave simulation, no hardware — the
28 GHz engine is never touched. The only physics is in the *motivation*: the
argument that the reachable class is quadratic. The best achievable digital fit
is a mathematical upper bound on the hardware, so if the function class fails
here no mask design rescues it.

**Framing rule: every claim is *gap-at-R*.** R is not a limitation of the
experiment, it is the subject of it — §10 of the source document makes R the
measure of optical complexity, and real hardware has finite modes. The
infinite-R question is a theorem and is settled. **No R-free conclusion is
stated in either direction.**

---

## 2. Methodology

### 2.1 Teachers — read out of frozen weights, nothing trained

For layer input `H ∈ R^{L×d}`, projections `W_Q, W_K, W_V`, query position `t`,
`s_j = (q·k_j)/√d_head`:

| id | definition | role |
|----|-----------|------|
| T1 | `y = Σⱼ sⱼ vⱼ` | linear attention |
| T1b | T1 with `b_Q=b_K=b_V=0` | **exactly cubic** diagnostic, never a headline |
| T2 | `y = Σⱼ exp(sⱼ − maxₗ sₗ) vⱼ` | unnormalised softmax, max-shift **in the definition** |
| T3 | `y = Σⱼ softmax(s)ⱼ vⱼ` | the real thing |

T2's max-shift is definitional, not a numerical trick: `exp(sⱼ−m) = e^{−m}exp(sⱼ)`,
so shifting rescales the target by a per-sample scalar and silently changes the
regression problem.

**Layer input differs by family.** BERT reads `hidden_states[l]` directly
(post-attention LayerNorm). GPT-2 is pre-norm, so `H := ln_1(hidden_states[l])`
— the state the projections actually see. LayerNorm is not linear, so folding it
in would make the teacher non-polynomial in `H`.

**Masking is structural.** Padded rows of `H` are zeroed when `Views` are built,
so every sum over j — S3's `m`, S4's `z`, the flattened `X` — is masked by
construction. There is no separate mask to get out of step with the teacher.

### 2.2 Students — the nested ladder

Input is always `H`, never precomputed q/k/v. `h_q = H[t]`, `X = vec(H)`,
`m = Σⱼ hⱼ`, `AFF = A X + b`.

| id | form |
|----|------|
| S0 | `ŷ = mean(y_train)` |
| S1 | `ŷ = AFF` |
| S2 | `ŷ = AFF + quadratic(X)` — closed-form ridge on monomials of a top-K PCA projection |
| S3 | `ŷ = AFF + W₂[(U h_q) ⊙ (V m)]` |
| S4 | `ŷ = AFF + W₂[(U h_q) ⊙ (V m)] + W₃[(U_q h_q) ⊙ Σⱼ((U_k hⱼ) ⊙ (U_v hⱼ))]` |

**Every rung contains all lower rungs.** Real heads have biases, so the teacher
is a full degree-≤3 polynomial; a *pure*-trilinear S4 could not represent the
order-1/2 terms and would lose to S3 for reasons unrelated to polynomial order.
Nesting is also physically accurate — source document **§1.6**: a coherent
reference field puts constant, linear *and* quadratic terms into the detector
output, with `X̃ = [1;X]` keeping it a quadratic form. The affine base is free in
hardware.

> **Deviation on record.** §16/§17 give *pure* forms because they describe a
> strict machine with no reference field. This ladder deviates deliberately per
> §1.6, annotated in `students.py` and in every `summary.json`.

All blocks are fitted **jointly** — the affine base is another block in the same
readout solve.

### 2.3 Fitting

**ALS, not SGD, because ALS has no learning rate.** This project already
withdrew a claim ("factored beats full-state, 0.998 vs 0.930") that was an
under-trained-baseline artefact.

**S2 does not use ALS.** `ŷ_c = X'Q_cX` is *linear in Q_c*, so imposing a
low-rank factorisation makes a convex problem nonconvex for nothing. S2 is a
closed-form ridge on quadratic monomials over a top-K PCA projection (K swept,
PCA fitted on **train only**). The superseded ALS form survives as `S2_als`
because the two are **not nested** and neither strictly dominates.

**Ridge is per-block and per-complexity** (§6.1, §6.5) — the single most
consequential methodological correction in this work.

**Stopping is by convergence**, with the sweep cap as a backstop; every fit
records `als_sweeps`, `als_final_rel_change`, `als_hit_cap`.

**Two solver paths** selected by unknown count alone, so S3 and S4 at equal rank
always take the same path: dense normal equations (Gram factors as
`J'J = (G ⊗ 1_{d×d}) ⊙ (Z'Z)`) or LSMR with an implicit operator.

### 2.4 Metrics and data

NMSE, **VNME** (against the train-mean predictor), R² overall and per output
coordinate, cosine. Raw MSE never reported. Split 70/15/15 **by sentence before
tokenisation**, exact- and near-duplicate filtered (5-word shingles, 0.8
Jaccard) *before* splitting; split assignment keyed on a hash of the normalised
sentence, so a sentence always lands in the same split regardless of corpus size.

---

## 3. Code

```
experiments/colab/
  run_pilot.py        CLI: profiles, stages, budgets, L1-L5
  test_algebra.py     known-answer checks on the machinery
  make_figures.py     error-vs-complexity figure, regenerated from CSVs
  colab_pilot.ipynb   Colab tier: Drive-only, resumable, health monitor
  s1lib/
    config.py         profiles, grids, budgets, the shared FitConfig
    extract.py        corpus, layer-input extraction, .npz cache, T3 assertion
    teachers.py       T1/T1b/T2/T3 + synthetic head and state generators
    students.py       the nested S0..S4 ladder + the ALS driver
    linalg.py         block solves, per-block ridge, XrSource contractions
    metrics.py        NMSE/VNME/R2/cosine, logit CIs, Welch
    runner.py         grid driver, ridge selection, the guards
    contract.py       data.csv / summary.json, budgets, checkpointing + fingerprint
    prereg.py         Cases A-F + pre-registered expectations + caveats
    progress.py       live health reporting, durable to Drive
briefs/
  STAGE_MINUS1_BRIEF.md
  d2nn_attention_math_and_experiment.md    (the source document)
```

---

## 4. Results

### 4.1 `test_algebra.py` — the machinery

| check | value | tol |
|---|---|---|
| TokenSumX chunked contraction vs dense | 1.066e−14 | 1e−09 |
| TokenSumX adjoint vs dense | 3.411e−13 | 1e−09 |
| BroadcastX `⟨Ju,r⟩` vs `⟨u,J'r⟩` | 2.915e−16 | 1e−10 |
| TokenSumX `⟨Ju,r⟩` vs `⟨u,J'r⟩` | 3.393e−16 | 1e−10 |
| dense vs LSMR solver paths agree | 1.417e−08 | 1e−06 |
| S4 recovers its own form | 9.687e−19 | 1e−12 |
| S3 recovers its own form | 2.363e−20 | 1e−12 |
| `S2_als` recovers its own form | 8.759e−02 | **OPEN** (declared) |
| S3 on affine+quadratic target | 2.360e−20 | 1e−12 |
| S4 on the same target (**nesting**) | 3.286e−20 | 1e−12 |
| explicit S4 at R=64 reproduces T1 | 1.388e−15 | 1e−10 |
| `s4_exact_rank` matches construction | 0 | 0.5 |
| S3's sum over j collapses to the token sum | 5.684e−14 | 1e−09 |

The adjoint checks matter: an adjoint bug would make LSMR converge silently to
the wrong solution — the failure mode that produces plausible numbers.

*Predates the per-block ridge change; should be re-run.*

### 4.2 L2 — synthetic known-answer validation ★

`d=32, d_head=4, L=8, N=4000` (2800/600/600), teacher T1, one seed, exact rank
`rank(A)·d_head = 16`. 28 cells, **2732.7 s**, both regimes.

> **Re-run.** These are the numbers from the re-run on the refined 13-point
> ridge grid, with the windowed convergence criterion (§6.2) and the flat-rail
> suppression live. They supersede an earlier pass. The run completed all 28
> fits and then crashed in `headline_gap` on a missing `affine_vnme`; the
> summary was re-derived from `data_partial.csv` with no fit repeated, and
> `summary.json` records `"status": "derived_from_partial"`. A later independent
> resume reproduced the same values.

**Best VNME per rung:**

| arm | S0 | S1 affine | S2 quadratic | S3 quadratic | S4 trilinear |
|---|---|---|---|---|---|
| centered | 1.000 | 0.9085016 | 0.9085016 | 0.9085016 | **3.316e−08** |
| **shifted** | 1.000 | 0.309132 | 0.252537 | 0.123741 | **3.434e−03** |

**Centered arm, in full** (μ=0, bias-free head):

| rung | complexity | VNME | ridge per block | sweeps | cap |
|---|---|---|---|---|---|
| S0 | — | 1.0000000 | — | 0 | no |
| S1 | — | 0.9085016 | aff=1 | 0 | no |
| S2 | K=8…64 | 0.9085016 | aff=1, quad_pca=**1e6** | 0 | no |
| S3 | R=4 | 0.9085016 | aff=1, quad=**1e6** | 27 | no |
| S3 | R=8 | 0.9085016 | aff=1, quad=1e6 | 12 | no |
| S3 | R=16 | 0.9085016 | aff=1, quad=1e6 | 47 | no |
| S3 | R=24 | 0.9085015 | aff=1, quad=1e6 | 27 | no |
| S4 | R=4 | 0.5073056 | aff=100, quad=100, tri=1e−2 | **98** | no |
| S4 | R=8 | 0.2719959 | aff=100, quad=1, tri=1e−2 | **272** | no |
| **S4** | **R=16** | **3.316e−08** | aff=1, quad=100, tri=1e−4 | 400 | **yes** |
| S4 | R=24 | 2.943e−07 | aff=1e6, quad=100, tri=1e−4 | **322** | no |

**Shifted arm** (‖μ‖=3, anisotropy 10, head biases carried):

| rung | complexity | VNME | R² | sweeps | cap |
|---|---|---|---|---|---|
| S1 | — | 0.309132 | 0.6909 | 0 | no |
| S2 | K=8 → 64 | 0.307985 → **0.252537** | 0.6920 → 0.7475 | 0 | no |
| S3 | R=4 | 0.145031 | 0.8550 | 184 | no |
| S3 | R=8 | **0.123741** | 0.8763 | 262 | no |
| S3 | R=16 | 0.139250 | 0.8608 | 400 | **yes** |
| S3 | R=24 | 0.136955 | 0.8630 | 400 | **yes** |
| S4 | R=4 | 0.043869 | 0.9561 | 400 | **yes** |
| S4 | R=8 | 0.015711 | 0.9843 | 400 | **yes** |
| **S4** | **R=16** | **0.003434** | 0.9966 | 400 | **yes** |
| S4 | R=24 | 0.005329 | 0.9947 | 400 | **yes** |

Shifted-arm derived quantities: **S3−S4 gap 0.1203, ratio 36.0×**;
quadratic gain over affine **0.1854**.

**Pre-registered expectations — 4/4 PASS:**

| id | claim | verdict | value |
|---|---|---|---|
| E1 | S4 near machine precision at R ≥ exact rank | **PASS** | 3.316e−08 (≤1e−03) |
| E2 | quadratic rungs **equal** the affine level (rev #8: equality, not a band) | **PASS** | S1 0.9085016; S2 dev 1.3e−10; S3 dev 3.6e−08 (≤1e−3) |
| E3 | PCA-quadratic recovers a representable target once K ≥ true dim | **PASS** | K=8: 5.32e−01 → K=16: **1.88e−20** → K=32: 1.25e−21 |
| E4 | the rank threshold is sharp | **PASS** | 0.2720 below R=16 vs 3.316e−08 at/above (8.2e6×) |

**Reproducibility:** bit-identical across three independent runs on two machines.

**Reading it.** *Centered* is a symmetry theorem made visible: the quadratic
rungs land on the affine base to seven significant figures at every complexity,
because an odd teacher is orthogonal to even functions under a Gaussian measure
(§6.3). It validates the harness and nothing more. *Shifted* is a real
measurement: quadratics do genuine work (S3 0.124 vs affine 0.309) and S2
improves monotonically with K, while the trilinear term still buys **~36×** on
top. That was the calibrated prior for reading the real-data gap — and §4.8
shows the *prior did not transfer*, though not in the direction §4.6 predicted.

**Convergence now tracks representability, and that is the finding.** With the
windowed criterion in place, **7 of 28** cells cap rather than all 12 S3/S4 rows.
Which ones cap is not random — it is a readout of what each rung *can* express:

| cell | sweeps | reading |
|---|---|---|
| centered S3, every R | 12–47, converged | cannot fit an odd teacher at all; parity makes the objective flat, so it settles almost immediately |
| centered S4 R=4 | 98, converged | too little rank to reach the teacher; plateaus early |
| centered S4 R=8 | 272, converged | closer, works harder |
| centered S4 R=16 | **400, capped** | *can* represent the teacher exactly, so it never stops improving |
| shifted S3 R=4/R=8 | 184 / 262, converged | genuine but bounded capacity |
| shifted S3 R=16/24, all S4 | 400, capped | still improving at the cap |

**A rung that plateaus fast is telling you it cannot fit; a rung that never
stops is telling you it can.** So a cap flag is not simply "under-trained" — on
the cells that matter it is evidence of representability. It still makes the
value a bound, and the bound still runs *against* the higher-capacity rung.

**Caveats.** The 7 capped rows are bounds. S3 remains non-monotone in the
shifted arm (0.1237 at R=8, 0.1393 at R=16) — by the standing rule not to be
read as saturation, since those rows are cap-flagged.

### 4.3 L3 — BERT-tiny extraction ★ first real data

10k sentences (10 near-duplicates dropped **before** splitting), splits
7082/1486/1432, padding 10.8 %, mean 28.5 real tokens. **88.6 s.**

| layer | role | reconstruction err vs model | tol | cache |
|---|---|---|---|---|
| 0 | **positive control** | 1.093e−07 | 1e−05 | 147.0 MB |
| 1 | **RESULT** | 2.667e−07 | 1e−05 | 161.4 MB |

Both teachers verified against BERT's own `output_attentions`, so the extraction
is provably the head the model computes.

Teacher scales (`target_rms`), which is why raw MSE would be meaningless:

| layer | T1 | T1b | T2 | T3 |
|---|---|---|---|---|
| 0 | 11.23 | 14.67 | 4.39 | 0.522 |
| 1 | 29.18 | 9.37 | 2.24 | 0.695 |

**The number that governs how L5 must be read: `rank(A) = 64`, `d_head = 64`, so
S4 represents T1 exactly only at R = 4096.** The rank sweep tops out at 64 — a
factor of **64 below** the exact-representation regime. Recorded per row as
`s4_exact_rank_for_T1` so it travels with the data.

### 4.4 L4 — S0/S1 baselines and guard 3

Teacher T1, closed-form ridge, plus S1 refitted by Adam over a learning-rate
grid. **218.5 s.**

| layer | rung | arm | VNME | R² | cosine |
|---|---|---|---|---|---|
| 0 | S0 | closed form | 1.000000 | 0.0000 | 0.9448 |
| 0 | S1 | closed form | **0.168640** | 0.8314 | 0.9844 |
| 0 | S1 | SGD (lr 3e−4) | 0.172768 | 0.8272 | 0.9840 |
| 1 | S0 | closed form | 1.000000 | 0.0000 | 0.7354 |
| 1 | S1 | closed form | **0.067193** | 0.9328 | 0.9847 |
| 1 | S1 | SGD (lr 3e−3) | 0.068947 | 0.9311 | 0.9843 |

**Guard 3: AGREE** — gaps 2.45 % (layer 0) and 2.61 % (layer 1), with the closed
form correctly *ahead* of SGD in both, as convexity requires.

It did not agree on the first attempt, and the disagreement found a real defect
— see §6.5. That is the guard working.

**Note on the layers.** Layer 1's affine rung already reaches VNME 0.067
(R² 0.93), against layer 0's 0.169. An affine map of the flattened state
predicts most of this head's output. That is context for the eventual gap, not
a result: the S4−S3 comparison is about what the *higher-order* terms add on
top of that base. §4.8 now supplies that comparison at R=4 and R=16.

### 4.6 L2S — the starvation sweep ★ REFUTED BY §4.8

> **Read this section as a superseded prediction, not a result.** It was the
> pre-registered expectation for L5: that the trilinear advantage collapses to
> ~1.21x once S4 is starved to the capacity fraction real BERT-tiny allows.
> **L5 measured the opposite** (§4.8) -- on a real head the advantage is larger
> and *rises* with rank, reaching >=1.741x at a quarter of the capacity this
> prediction was made for. The synthetic starvation curve does not transfer.
> The measurement below is still correct *about the synthetic teacher*; what
> failed is its extrapolation to trained attention.

**Why it exists.** L2's 36× was measured with S4 at `R = rank(A)·d_head`, i.e.
enough rank to represent the teacher exactly. On BERT-tiny the exact rank is
4096 and the sweep tops out at 64, so S4 runs at **1/64** of what it needs.
"How much better with everything" and "how much better when starved" are
different questions, and only the second is being asked.

`d_head = 8` makes the exact rank 64, so **R=1 is 1/64 — precisely the capacity
fraction real BERT-tiny operates at**. The starved end is therefore a
like-for-like proxy, obtainable before the real number exists. Shifted regime
(μ=3, anisotropy 10, head biases), 14 cells, **1714 s**.

Affine baseline **S1 = 0.30682** (S0 = 1.0).

| R | capacity | S3 | S4 | **ratio** | S3 of residual | S4 of residual | **trilinear share of residual** |
|---|---|---|---|---|---|---|---|
| 1 | **1.6 %** | 0.22579 | 0.18601 | **1.21×** | 26.4 % | 39.4 % | **13.0 %** |
| 2 | 3.1 % | 0.19735 | 0.13308 | 1.48× | 35.7 % | 56.6 % | 20.9 % |
| 3 | 4.7 % | 0.15949 | 0.10707 | 1.49× | 48.0 % | 65.1 % | 17.1 % |
| 6 | 9.4 % | 0.10968 | 0.05990 | 1.83× | 64.3 % | 80.5 % | 16.2 % |
| 16 | 25.0 % | 0.08241 | 0.02297 | 3.59× | 73.1 % | 92.5 % | 19.4 % |
| 32 | 50.0 % | 0.09480 | 0.00872 | **10.87×** | 69.1 % | 97.2 % | 28.1 % |
| — | *100 % (L2)* | *0.11652* | *0.00343* | ***33.93×*** | — | — | — |

**Reading it.**

1. **The advantage is overwhelmingly a capacity effect — on the synthetic
   teacher.** 36× at full capacity, **1.21× at the fraction real hardware
   operates at**. Any claim of the form "the trilinear term buys an order of
   magnitude" is a full-capacity claim and does not transfer. **§4.8 shows this
   conclusion is specific to the synthetic teacher**: on a real head the
   advantage instead *rises* with rank across the range measured.
2. **But the ratio framing understates it.** At 1.6 % the trilinear term is
   still worth **13 % of the affine residual** — S3 cleans up 26.4 % of what
   affine left, S4 cleans up 39.4 %. Small as a ratio, not nothing as a share
   of the remaining problem. Both framings are required; either alone misleads.
3. **The trilinear share is roughly flat (13–28 %) across two decades of
   capacity**, while the ratio moves 1.21× → 10.87×. That is the clearest
   evidence that the ratio is mostly tracking how well *S3* does, not how much
   the extra term adds.

**Caveats.** Every row is `cap`-flagged (bounds, not converged) and four carry
`rail`. **S3 is non-monotone at the top** — 0.0824 at R=16 worsening to 0.0948
at R=32 — which by the standing rule (§6.2) cannot be read as saturation and
most likely means the sweep cap bites hardest where capacity is largest. That
inflates the 10.87× at 50 %, so the true curve is probably flatter than shown.
And the proxy is Gaussian-derived: it predicts how the advantage *scales with
capacity*, not the real gap's magnitude. `rank(A)=8` here against 64 on the real
head — the starvation ratio matches, the underlying structure does not.

### 4.7 Which teacher is actually being fitted

Layer 1, affine rung only, closed-form ridge on the refined grid:

| teacher | rms | ‖y‖ cv | S1 VNME | S1 R² |
|---|---|---|---|---|
| T1 | 29.18 | **0.248** | 0.0672 | **0.9328** |
| T1b (no biases) | 9.37 | 0.359 | 0.3555 | **0.6445** |
| T2 | 2.24 | 0.250 | 0.1445 | 0.8555 |
| T3 | 0.70 | **0.057** | 0.0876 | **0.9124** |

Tested hypothesis: T1 is unnormalised, so its output carries a scale that swings
with the input, an affine map picks that up for free, and T3 — which divides the
scale out — should be much harder for S1.

**Half confirmed.** T3's output-norm coefficient of variation is 0.057 against
T1's 0.248, a 4.4× smaller scale swing, exactly as predicted.

**Half refuted.** That swing is not what the affine rung was living on: S1 scores
**0.912 on T3 against 0.933 on T1**, a ~2-point drop, not a large one.

**The biases are the dominant effect.** T1b — same head, biases zeroed — drops S1
to **0.644**, ~29 points. So the head is substantially affine-predictable whether
or not it is normalised, and the reason is that real bias terms make the teacher
genuinely part-affine. That is a property of the trained head, not an artefact of
choosing a soft target.

Consequences: L5 runs **both T1 and T3**; affine takes ~91–93 % on either, so the
residual framing (§6.8) is mandatory; and **T1b is more useful than a
throwaway** — it is the only variant where the affine baseline leaves real room
(VNME 0.36), isolating the pure-cubic question without biases doing the work.

### 4.8 L5 — the first real S4−S3 gap ★ PARTIAL

`bert-tiny`, layer 1, head 0, `n=10000` (7082/1486/1432), teacher T1, one seed,
ranks 4/16/64 ascending, on a Colab **A100** in float64. **11 of 24 cells
completed in 4 h 48 m**, then the session disconnected. Salvaged from
`data_partial.csv`; `summary.json` carries `"status": "partial"`.

`rank(A)=64`, `d_head=64`, so **S4 is exact at R = 4096** and the largest rank
reached is 64 = **1.56 %** of it. Every number below is a gap **at a stated R**.

**All 11 completed cells** (affine baseline S1 = 0.067193, R² = 0.9328):

| rung | complexity | VNME | R² | of affine residual | params | sweeps | cap |
|---|---|---|---|---|---|---|---|
| S0 | — | 1.000000 | 0.000 | — | 64 | 0 | no |
| S1 | — | 0.067193 | 0.9328 | 0 % | 262,208 | 0 | no |
| S2 | K=8 | 0.065667 | 0.9343 | 2.27 % | 264,512 | 0 | no |
| S2 | K=16 | 0.063639 | 0.9364 | 5.29 % | 270,912 | 0 | no |
| S2 | K=32 | 0.061196 | 0.9388 | 8.92 % | 296,000 | 0 | no |
| S2 | K=64 | 0.057797 | 0.9422 | 13.98 % | 395,328 | 0 | no |
| S3 | R=4 | 0.061510 | 0.9385 | 8.46 % | 263,488 | 131 | no |
| S3 | R=16 | 0.052218 | 0.9478 | 22.29 % | 267,328 | 306 | no |
| S3 | R=64 | 0.033869 | 0.9661 | 49.59 % | 282,688 | 400 | **yes** |
| S4 | R=4 | 0.053631 | 0.9464 | 20.18 % | 265,280 | 377 | no |
| **S4** | **R=16** | **0.029986** | **0.9700** | **55.37 %** | 274,496 | 400 | **yes** |

**The deliverable — S4 − S3 at matched R:**

| R | capacity | S3 | S4 | ratio S3/S4 | trilinear share |
|---|---|---|---|---|---|
| 4 | 0.098 % | 8.46 % | 20.18 % | **1.147×** | +11.7 points |
| 16 | 0.391 % | 22.29 % | 55.37 % | **≥1.741×** | +33.1 points |

Both rungs share the same affine base and the same quadratic term, and S4
contains S3 exactly, so the difference isolates the extra Hadamard factor and
nothing else.

**The R=16 figure is a lower bound.** S4 hit the 400-sweep cap while S3
converged at 306, so S4's true value is better than 0.029986 and the true gap is
wider. The cap biases *against* the higher-capacity rung — the exact
under-trained-baseline trap §6.2 exists to prevent — so these gaps are
understated, never inflated.

**This refutes the starvation prediction (§4.6).** L2S predicted ~1.21× at
1.56 % capacity. Real attention gives ≥1.741× at **0.391 %** — larger, at a
quarter the capacity, and *rising with rank* (1.147× → ≥1.741×) where the
synthetic curve falls. The starvation model calibrated on a synthetic teacher
does not transfer to a trained head. Since §4.6 was the pre-registered
expectation for this stage, that is a genuine negative result about the prior,
and it argues the χ⁽³⁾ term buys more than the synthetic work suggested.

**Rank does not substitute for polynomial order here.** At near-matched
parameter count the trilinear rung wins outright:

| rung | VNME | of affine residual | params |
|---|---|---|---|
| **S4 R=16** | **0.029986** | **55.37 %** | **274,496** |
| S3 R=64 | 0.033869 | 49.59 % | 282,688 |

S4 at R=16 beats S3 at R=64 with *fewer* parameters. This is the parameter-
matched comparison guard 4 was scaffolded for, arrived at incidentally rather
than by design, and both rows are cap-flagged — so it is indicative, not
settled. An earlier reading of this document drew the opposite conclusion from
S3 R=64 alone, before S4 R=16 existed; that reading was wrong.

**What is missing, and it is the pre-registered headline.**

- **S4 at R=64 never ran.** There is no gap at the 1.56 % capacity the whole
  comparison was designed around. Extrapolating the 1.147× → ≥1.741× trend is
  *not* licensed by the standing framing rule.
- **The entire T3 arm never ran.** This is **linear attention (T1) only**. The
  full-softmax check — demanded because T1 is an easier target than the real
  thing — remains unmeasured.
- **One seed, one head, one layer, one model.** No confidence interval; guards 5
  and 6 unexercised.
- **The full-budget ridge re-check (§5) is still due** on both headline cells.

**Cost, measured rather than projected.** The two optimisations in §6.9 and
§6.10 changed the picture qualitatively: S1 fell 9.2 s → **0.5 s** and S2 K=64
18.6 s → **2.4 s**. The remaining cost is concentrated in the high-rank ALS
cells — S3 R=64 took 2073 s and S4 R=16 took 3226 s — because removing the ridge
floor worsens conditioning and raises sweep counts (S3 R=4: 69 → 131 sweeps).
That is the fix working, not misbehaving.

**Resuming is cheap and correct.** The checkpoint holds all 11 cells under an
unchanged fingerprint, so re-running the same command continues at S4 R=64.
Raising `als_max_sweeps` to clear the two cap flags would change the fingerprint
and discard 4 h 48 m of completed work — so the capped cells stand as bounds
unless the headline turns on them.

### 4.5 Supporting measurements

**S4's exact rank**, verified by explicit construction (`d=32, d_head=8`,
rank(A)=8, predicted R=64):

| R | relative error |
|---|---|
| 16 (0.25×) | 3.880e−01 |
| 32 (0.50×) | 2.752e−01 |
| 48 (0.75×) | 1.212e−01 |
| **64 (1.00×)** | **1.652e−15** |

**Dense vs LSMR** (S4, 6 sweeps, identical VNME in every pair):

| R | unknowns | dense | LSMR | VNME (both) |
|---|---|---|---|---|
| 32 | 1024 | 2.8 s | 10.5 s | 2.050e−01 |
| 64 | 2048 | 10.2 s | 31.0 s | 1.157e−01 |
| 96 | 3072 | 39.9 s | 80.1 s | 5.923e−02 |

Dense is ~3× faster with identical accuracy — LSMR's per-iteration Python
overhead dominates. **This inverted my prior estimate**, which is why it was
measured.

**ALS convergence vs sweep budget** (train VNME, exact rank 16):

| R | 30 sweeps | 200 sweeps |
|---|---|---|
| 8 (below) | 1.661e−01 | 1.609e−01 |
| **16 (exact)** | 1.496e−04 | **1.076e−09** |
| 24 | 9.295e−05 | 8.283e−09 |
| 32 | 4.647e−04 | 2.346e−06 |
| 48 | 1.841e−03 | 1.225e−05 |

**Ridge grid resolution** (S1, layer 1 — the measurement that forced §6.5):

| λ | val VNME | test VNME | |
|---|---|---|---|
| 1e−04 | 0.0882 | 0.0858 | on the old coarse grid |
| 0.0316 | 0.0725 | 0.0721 | |
| **0.1** | **0.0667** | **0.0672** | true optimum |
| 0.316 | 0.0672 | 0.0688 | |
| 1.0 | 0.0820 | **0.0852** | on the old grid — what was used |

**Subspace identifiability on isotropic states** (two randomized SVDs of the
*same* matrix):

| states | top-6 singular spread | overlap (min / mean) |
|---|---|---|
| isotropic | 1.00, 0.99, 0.99, 0.99, 0.98, 0.98 | 0.022 / 0.172 |
| anisotropic | 1.00, 1.00, 0.98, 0.95, 0.93, 0.92 | 0.066 / 0.443 |

**`S2_als` own-form recovery** (why ALS was abandoned for S2):

| instance | 1 restart | 3 restarts | 8 restarts |
|---|---|---|---|
| 0 | 5.21e−2 | 3.71e−2 | 3.71e−2 |
| 1 | 3.18e−2 | 5.94e−6 | 5.94e−6 |
| 2 | 4.60e−2 | 4.60e−2 | 2.87e−2 |
| 3 | 6.33e−2 | 6.33e−2 | 1.98e−3 |
| 4 | 1.04e−1 | 8.72e−2 | 8.22e−2 |

**Hardware** (relevant to where things run): local 20 logical CPUs, OpenBLAS,
**192 GFLOPS fp64**; Colab free CPU 2 vCPU. Measured ratio on this workload
**~6×** (S4 @ R=16: 173 s local vs 1069 s Colab). The fit path is NumPy fp64 on
CPU, so a Colab GPU runtime does not accelerate it. Effective throughput is only
~18 GFLOPS of the available 192 — the ALS blocks are small (512×512), so the
cost is per-operation overhead, not arithmetic. That is also why a GPU port
would not obviously help.

---

## 5. Selection-protocol validation

Selection runs 25 sweeps × 1 restart while the reported fit runs to convergence.
Heavily-regularised candidates converge faster, so the ranking could *tilt*
toward over-regularisation. Measured on three cells:

| cell | cheap λ | full λ | tilt | converged test VNME |
|---|---|---|---|---|
| S3 @ 4 | aff=1, quad=1e6 | same | — | 0.9085016 → 0.9085016 (Δ 0) |
| S3 @ 16 | aff=1, quad=1e6 | same | — | 0.9085016 → 0.9085016 (Δ 0) |
| S4 @ 4 | aff=**1e2**, quad=**1e2**, tri=1e−4 | aff=1, quad=1, tri=1e−4 | HIGHER, HIGHER, = | 0.5088665 → 0.5159203 (Δ −7.05e−03) |

Cost: 72 s vs 2150 s, **29.9×**.

**The tilt is real and in the predicted direction** — two decades higher on the
flat-objective blocks, sparing `tri` whose optimum is sharp. The two S3 cells
could not tilt: parity pins their quadratic block at the rail.

**The consequence had the opposite sign to the worry.** The cheap-selected λ
gave a *better* converged fit, because selection scores validation (600 samples)
while the report is on test. Inside selection noise.

**Kept, with caveats.** 0.7 % is not zero, and the 1 % pass rule was a choice.
The tilt is *asymmetric across rungs* — a rail-pinned rung cannot tilt, an
interior-optimum rung can — so it perturbs the S4−S3 gap specifically, and here
it favoured S4, i.e. it would flatter the χ⁽³⁾ conclusion.

**Standing rule:** keep the cheap protocol for sweeps, but for the **headline
cells in L5** re-select at full budget and confirm the gap is unchanged.
*Not yet done — see §8.*

---

## 6. Methodological corrections

Each was found by a known-answer test or a guard, not by eyeballing results.
Each would have biased a headline.

### 6.1 A single scalar ridge cannot regularise a nested ladder ★

The rungs sit on a shared affine base. Under parity the quadratic block's true
coefficients are exactly **zero** while the affine block's are not. One λ cannot
both preserve the base and annihilate the useless block.

| protocol | S2 worst point | S3 worst point | target |
|---|---|---|---|
| frozen λ at a low reference complexity | 1.0608 | 1.1015 | 0.9085 |
| per-complexity λ, grid to 1.0 | 0.9977 | — | 0.9085 |
| **per-complexity, per-block λ** | **0.9085016** | **0.9085016** | **0.9085016** |

The intermediate 0.9977 was *not* a pass — decaying toward the mean predictor is
the same artefact restated, with the affine base still crushed.

**Direction matters:** it made the quadratic rungs look artificially bad, which
flatters the trilinear rung and the χ⁽³⁾ plane.

Knock-ons, both predicted and confirmed: S4 at R=16 improved 1.42e−05 →
**3.32e−08**, and S3's sweep demand collapsed from 279–400 to **12–47**.

### 6.2 A fixed sweep count under-converges the high-capacity end

Higher-capacity configurations need more sweeps, so a fixed budget
systematically under-converges them and manufactures non-monotone
error-vs-rank curves. Stopping is now by convergence with the cap as a backstop,
and `als_sweeps`/`als_final_rel_change`/`als_hit_cap` are recorded per fit.
**A rising segment of an error-vs-rank curve is not evidence of saturation until
the cap flags are checked.**

An absolute floor was added on the theory that the relative criterion could
never fire for a rung able to fit exactly. **Measurement refuted that**: S4 at
the exact rank sits at train VNME 1.6e−08 and is still improving 6.3e−05 per
sweep at sweep 400 — genuinely mid-descent. The floor is kept as an inert safety
net and is documented as *not* a speed-up.

### 6.3 The centered synthetic case is a parity identity

With μ=0 and a bias-free head, T1 is purely **odd** in `H` while every
quadratic-plus-constant is **even**, and odd/even polynomials are orthogonal
under a symmetric measure. So the best quadratic approximation is *exactly* the
mean, and "quadratics cannot fit the cubic" is true by construction.

This makes the check **two-sided** — a quadratic rung far *above* the mean
predictor signals a diverging fit, not a class limit; a one-sided test would
have passed the broken run in §6.1. It also means E2 says nothing about real
attention, which is why the `shifted` arm exists.

### 6.4 Two of my own checks were wrong

- **E3 v1 failed for a flawed reason.** It built a target in one randomized
  top-6 subspace of isotropic `X` and asked S2 to fit monomials in another; on
  isotropic states those subspaces overlap by 0.022. E3 now uses manifold states
  where `vec(H)` has exactly `k·L`-dimensional support, and is two-sided.
- **`ridge_at_grid_edge` was reported as broken; it was not.** The predicate
  passes all six unit cases. The apparent contradiction came from quoting a pin
  from one run (grid ending at 1.0) alongside a flag from a later run (grid
  extended to 1e6) without distinguishing them. A reporting error, now covered
  by an audit that recomputes the flag from each row's own recorded grid.

### 6.5 The ridge grid was too coarse, and guard 3 caught it ★

Guard 3 flagged a **19.1 %** disagreement on S1 at layer 1 — with **SGD ahead of
the exact closed-form solution**. That cannot mean a broken loop; S1 is convex.
Sweeping λ finely (§4.5) put the optimum at **λ = 0.1** (test 0.0672), with the
5-point grid's nearest neighbours at 1e−4 (0.0858) and 1.0 (0.0852). The exact
solver was being handed a bad λ; SGD's early stopping happened to land near the
true optimum.

Cause: I cut the grid from 7 points to 5 spanning 14 decades to make
per-complexity per-block selection affordable, arguing the relative ridge made
fine spacing unnecessary. **That reasoning was wrong**, and every rung shares the
grid, so the error landed on all of them with no reason to be symmetric across
rungs — it could have moved the S4−S3 gap either way.

Fix: **13 points, 1e−4 … 1e2, 2 per decade**. The wide rails are kept only in
`L2_FIT`, where parity genuinely wants λ→∞. After the fix guard 3 agrees at
2.45 % / 2.61 % with the closed form correctly ahead, and S1 layer 1 improved
0.0852 → **0.0672 (21 %)**.

Also corrected: guard 3's failure message presumed SGD would be the guilty
party. The brief's wording ("if they disagree, the training loop is wrong") is
one-directional; the check must be read symmetrically, because *SGD better*
points at the ridge selection and *SGD worse* points at the loop.

### 6.6 A stale checkpoint silently mixed two configurations ★

A run at `d_head=8` was resumed into a `d_head=4` run. The cell key is
`(model, layer, head, teacher, student, complexity, axis, seed, arm)` and carries
nothing about the synthetic dimensions, so the change was invisible: resumed rows
held the old value while freshly-fitted neighbours held the new one, in one
table, looking entirely plausible.

Fix: every row is stamped with a `config_fingerprint` over the synthetic
dimensions and the fit budget, and a mismatch **refuses to resume**:

```
was written under a different configuration:
  found    c8cbaead53dd
  expected eddabda71398
Resuming would mix results from two different setups into one table.
```

Verified against the exact failure. Separately, two concurrent runs once shared
one checkpoint (my shell error) — the fingerprint does not catch that, since
both were the same configuration.

### 6.8 Report against the affine residual, not absolute movement

On real data the affine rung alone reaches VNME 0.067 at layer 1 (R^2 = 0.93),
and ~0.088 on T3 -- so a plain affine map of the flattened state predicts most
of the head's output and the entire quadratic-vs-trilinear argument lives in
under 10 % of the variance.

Reported as absolute VNME that is a trap: a rung improving 0.067 -> 0.057 reads
as "0.01, negligible" when it is a seventh of everything left to explain. Every
row now carries `affine_vnme` and `frac_of_affine_residual_explained`, and the
headline reports `trilinear_share_of_affine_residual`.

§4.6 shows why both framings are needed: across two decades of capacity the
ratio moves 1.21x -> 10.87x while the trilinear share stays roughly flat at
13-28 %. The ratio mostly tracks how well S3 does; the share tracks what the
extra term contributes.

### 6.7 Smaller items

- **Relative ridge.** λ is scaled by `trace(J'J)/p` per block, so one grid point
  means the same shrinkage in a block of flattened states as in one of quadratic
  monomials. Before this, S3/S4 scored VNME 2.1–13.1 — *worse than the mean*.
- **Factor renormalisation per sweep.** The scaling degeneracy let factors drift
  until the next block solve was ill-conditioned; S2_als stalled at 6.5e−2 on a
  target it represents exactly, and renormalising moved it to 1.2e−16.
- **PCA init tried and rejected** — consistently the *worst* start for S2_als.
- **Deterministic seeding.** `hash()` is per-process randomised for strings, so a
  resumed run would re-init a different point than the run it resumed.
- **Notebook cell 4 did not compile** — an `\n` became a literal newline while
  patching, splitting an f-string. Now every code cell is compile-checked.

---

### 6.9 The real-data ridge grid was too narrow, and it pinned the rungs ★

`config.py` narrowed the ridge grid for real data to 13 points over
`1e−4 … 1e2`, on the assumption that real data would not need the wide rails L2
keeps. The assumption was recorded with the note *"`ridge_at_grid_edge` fires if
real data ever needs them."*

**It fired on 2 of 2 S3 cells in the first L5 attempt.** The affine block was
pinned at the grid floor, meaning the *grid* chose the penalty, not validation.
That is not cosmetic: the deliverable is a **difference between rungs**, so if
S3 and S4 pin differently the gap is partly an artefact of where the grid
happened to stop.

Widening the fixed grid would have charged every cell ~60 % more selection time
to buy range almost no cell needs. Instead selection now **extends on demand**:
a block that pins gets extra points beyond that end, only in the direction it
pinned, for up to `ridge_extend_rounds`. `ridge_at_grid_edge` is now judged
against the *extended* bounds, so it means "still grid-limited after extension".
Two new columns, `ridge_extend_rounds` and `ridge_effective_grid`, record what
happened per block so an extended-away rail is distinguishable from a real one
without re-running anything.

**What the extension found:** the affine block wants **λ ≈ 1e−12 to 1e−16** —
essentially *no* regularisation. The old floor of 1e−4 was over-regularising it,
by different amounts on different rungs.

**Effect on the numbers, measured:** S3 R=4 went 0.061733 → 0.061510 and
S3 R=16 went 0.052851 → 0.052218. Real, in the predicted direction, and **small**
— 0.4 % and 1.2 %. The rail was worth fixing because it confounded a difference,
not because it was distorting much.

Three bugs of my own surfaced inside this fix, all caught by the L1 smoke rather
than by reading:

1. **Cost blow-up.** Stepping outward at the grid's own ratio needs many rounds
   to crawl from 1e−4 to 1e−16, and L1 went from a 120 s budget to >900 s. A
   block pinned *low* is asking for less regularisation, and that has a limit —
   zero. It now probes the limit directly (`RIDGE_FLOOR = 1e−16`, strictly
   positive so the normal equations stay SPD) instead of walking toward it. A
   low rail resolves in one round.
2. **Infinite re-extension.** Once a block reached the floor the "pinned low"
   test stayed true, so every remaining round re-scored the same value and
   generated candidates below the floor. This hung S1's selection.
3. **The floor tripped the edge flag.** A block settling at `RIDGE_FLOOR` is not
   grid-limited — it wants no regularisation, and no wider grid finds an optimum
   below zero. Flagging it would repeat exactly the crying-wolf problem the
   flat-block suppression exists to prevent. Excluded.

### 6.10 The GPU was starved by a CPU Kronecker expansion ★

L5's first A100 run showed effective throughput *falling* as rank grew — 343
GFLOPS at R=4 down to 135 at R=16 — which no compute-bound model explains. The
cause was in `ProjectionBlock._solve_dense`: only the Gram ran on the GPU, while

```python
M *= np.repeat(np.repeat(G, d, axis=0), d, axis=1)
```

materialised the **full p×p Kronecker expansion on the CPU every solve** — at
R=64 that is 8192² float64 = **536 MB of temporaries per solve**, thousands of
times per fit, scaling as p². The GPU was waiting on CPU memory traffic.

The expansion is pure broadcast, so it needs no materialisation at all:

```python
M.reshape(R, d, R, d)[...] *= G[:, None, :, None]
```

**Verified bit-exact** against the old form at R=4/16/64 (d=128) and at odd
shapes. ~2× faster on the operation itself and ~1 GB of temporaries saved per
solve at R=64. Combined with the GPU actually engaging, S1 fell **9.2 s → 0.5 s**
and S2 K=64 **18.6 s → 2.4 s**.

A related note on the first L5 attempt: it printed
`[backend] STAGE1_DEVICE=cuda but no CUDA device; falling back to NumPy` and ran
the whole thing on CPU. The notebook's GPU cell exists to catch precisely this
and unset the device on failure; the env var surviving as `cuda` with no device
means that cell had not been run since the runtime changed. **A GPU cell that is
not re-run after a kernel restart is indistinguishable from one that failed.**

### 6.11 A pre-registered check read one arm's intended behaviour as another's failure

`_check_synthetic`'s E2 took `min(vnme)` across **both** L2 arms. The parity
argument it tests holds only under the *symmetric* measure; the shifted arm
deliberately breaks that symmetry, so S2 and S3 beating S1 there is the arm
working as designed. Pooling made E2 report **FAIL** on a 4/4-passing stage.

E1/E2/E4 are now evaluated on the centered arm explicitly, with the shifted
numbers reported alongside as `NOT_A_TEST` context. This is the same arm-blind
aggregation bug that hit `headline_gap` (§8), which suggests treating any
aggregation that does not name its arm as suspect until checked.

---

## 7. What must not be quoted

- **L1 smoke rows.** 128 training sentences, cut-down budget, `status="smoke"`,
  and they **predate the nested ladder, per-block ridge and the refined grid**.
  Needs re-running before any use.
- **`S2_als` numbers.** Superseded arm with a declared `KNOWN_OPEN` exemption.
- **Any *R-free* statement about real attention.** L5 gives gaps at R=4 and
  R=16 only (§4.8). There is **no measurement at R=64**, the pre-registered
  headline capacity, and extrapolating the rising trend to it is not licensed.
- **Anything about softmax attention.** L5's completed cells are **T1 (linear
  attention) only**; the T3 arm never ran. T1 is the easier target.
- **§4.6's 1.21x starvation prediction.** Refuted by §4.8. It remains valid as a
  statement about the synthetic teacher and nothing else.
- **S3 R=64 and S4 R=16 as converged values.** Both hit the 400-sweep cap.
- **Layer 0 anything, as a result.** It is a positive control: at layer 0 the
  hidden state is embedding+position(+segment) then LayerNorm, so at a fixed
  position `h_j` lives on a finite set of size |V| and `h⊗h` is exactly linear in
  a one-hot code. Success is guaranteed by construction.

---

## 8. Open items

1. **L5 is 11/24 complete (§4.8).** Missing: **S4 at R=64** — the pre-registered
   headline — and the **entire T3 (full softmax) arm**. The checkpoint resumes
   under an unchanged fingerprint, so re-running the same command continues at
   S4 R=64. Budget 2–4 h on an A100.
2. **The full-budget ridge re-check on L5's headline cells** (§5 standing rule)
   is due before the gap is quoted. Still outstanding.
2b. **The starvation prior is refuted (§4.6 vs §4.8) and nothing has replaced
   it.** There is now no calibrated expectation for what the gap should be at
   R=64, which weakens the pre-registration for the remaining cells: any number
   L5 returns will be consistent with *some* post-hoc story. Worth stating a
   replacement prediction — from the 1.147x → ≥1.741x trend — **before** running
   S4 R=64, and recording it as such.
2c. **Both cap-flagged L5 cells are the high-capacity ones**, so the sweep cap
   biases against S4 and the measured gaps are understated. Clearing this means
   raising `als_max_sweeps`, which changes the fingerprint and discards the 11
   completed cells — deferred deliberately, not overlooked.
3. **7 of 28 L2 cells hit the sweep cap**, so those values are bounds (down from
   all 12 S3/S4 rows, after the windowed criterion — §4.2).
4. **S4 @ R=24 (centered) selected `aff=1e6`**, annihilating its own affine base,
   flagged at the rail. Not understood.
5. **`test_algebra.py`** has been re-run against the current code and passes
   (1 declared `S2_als` exemption). The **L1 smoke budget of 120 s is provably
   wrong** — the stage takes ~675 s even without the ridge extension, because
   selection is 94 % of it and the smoke shrinks sample count but not dimension
   (the affine block is p=4096 regardless). Not yet re-budgeted or re-scoped.
6. **Budgets keep being exceeded** — L2 2138 s vs 900, L4 218 s vs 60. Both
   re-budgeted (L2 2400 s, L4 300 s) with the scope change recorded, not
   inflated to silence the guard. L5's 360 s is untested and likely optimistic:
   at `d=128, R=64` an S4 block has 8192 unknowns.
7. **GPT-2 implemented but never executed.**
8. **Guards 4 (parameter-matched S3), 5 (≥5 seeds + CIs), 6 (§22 controls)** are
   scaffolded but not exercised — all Colab-tier.
9. **The Colab full grid at 420 fits is untested**, and §4.8 suggests it is far
   more expensive than assumed -- the affine block's width drives cost in every
   rung, so the whole grid needs re-costing before it is queued.
10. **S3 is non-monotone at high capacity in L2S** (0.0824 at R=16 -> 0.0948 at
    R=32) with every row cap-flagged. Unresolved; it inflates the ratio at the
    high-capacity end.
11. **`headline_gap` filtered `arm == "main"`** and silently returned an empty
    table for any other arm. Fixed and verified; it printed nothing rather than
    something wrong, but summary code that can emit nothing needs a check that
    it emitted something.

---

## 9. Reproducing

```bash
cd experiments/colab
python test_algebra.py                            # machinery
python run_pilot.py --profile local --stage L2    # synthetic validation
python run_pilot.py --profile local --stage L3 L4 # extraction + baselines
python run_pilot.py --profile local --stage L5 --ranks 4 16 64   # THE HEADLINE
                                                  # (11/24 done; resumes)
python make_figures.py --results ../../results/stage_minus1
```

`--profile local` hard-refuses GPT-2 and prints the Colab command. Every fit is
checkpointed and fingerprinted, so re-running resumes and a configuration change
refuses rather than blending. Each stage writes `data.csv` + `summary.json`;
anything quoted must be in one of them, and anything not run is written as
`"status": "not_run"` with a reason rather than filled in.
