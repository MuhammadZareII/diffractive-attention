# Stage −1: Digital surrogate ladder for trained attention heads

**Claude Code brief.** Paste this whole file as the opening message.

---

## REVISION LOG — read this if you already built against an earlier copy

Three decisions made after step 1 (skeleton + `--smoke`) was verified. Each is
marked in place in the body; this is the index.

1. **The ladder is now NESTED** (Part 2). Every rung contains all lower rungs, on
   a shared affine base. The previous pure forms were **wrong** — real heads have
   biases, so the teacher is a full degree-≤3 polynomial, and a pure-trilinear S4
   cannot express the order-1/order-2 terms at all. The headline S4−S3 gap was
   contaminated. Justified physically by source-document §1.6 (reference field).
   *Supersedes the pure §16/§17 forms; annotate the deviation in code.*
2. **S2 no longer uses ALS or the SGD fallback** (Part 3). It is a closed-form
   ridge on quadratic monomials over a top-K PCA projection. Adopted as proposed,
   with one required addition: **sweep K and report error vs K**, because PCA is
   unsupervised and S2 is an upper bound that must not be under-estimated.
   *Supersedes "fall back to SGD for S2 only."*
3. **The source document now lives in the repo** as
   `d2nn_attention_math_and_experiment.md`, next to this brief. §-references
   resolve without leaving the tree.

Also added: a bias-free teacher variant `T1b` (Part 2) as a pure-cubic
diagnostic.

### Second revision — after L2 passed

4. **Guard 2 was wrong and produced a real artifact.** Ridge must be re-selected
   on validation at **every (rung, teacher, rank)**, not frozen at a reference
   rank. Freezing made nested rungs test *worse than the mean predictor*
   (VNME 1.06–1.10) as capacity grew. Fairness = same grid and same procedure,
   never the same λ value. New sanity invariant: a higher rung must never test
   materially worse than a rung it contains.
5. **Guard 2b added:** convergence-based ALS stopping, not a fixed sweep count.
   Fixed budgets under-converge high ranks and manufacture non-monotone
   error-vs-rank curves.
6. **Symmetry breaking required in L2** (Part 4). The centered-Gaussian +
   bias-free case is rigged by parity — odd teacher, even students, orthogonal
   under a symmetric measure — so E2 was measuring an identity, not an
   inability. Add a mean-shifted variant and interpret real-data gaps against
   *that*, not the centered case.

### Third revision — after the first refit

7. **Per-config λ selection was necessary but not sufficient.** Guard **2a**
   added: ridge must be **per block**, not one shared λ. Per-config selection
   alone left S2 drifting 0.9114 → 0.9977 across K, still materially worse than
   the S1 it contains, because a single λ cannot both preserve the affine base
   and suppress a zero-coefficient higher-order block.
8. **E2 sharpened to an exact target** (Part 4). The centered arm has a known
   answer — `S2 = S3 = S1`, because linear is odd like the teacher while
   quadratics are even and therefore orthogonal. Stop testing for a "plateau";
   test for equality with S1 to within noise.
9. **Watch sweeps-vs-rank.** S3 at R=2 needed 279 sweeps against an old fixed
   budget of 60. If sweep count scales with rank, the local 30-min budget and the
   Colab estimates are both wrong. Extrapolate sweeps-vs-R from data already in
   hand *before* committing to the full grid.
10. Exempt S0 from the at-edge ridge check — it has no parameters to regularise
    and its 1e−08 will always fire the flag.

### Fourth revision — protocol split and a broken guard

11. **`at_edge` was mislabelling and must be re-verified.** A row logged
    `ridge=1, at_edge=False` on a grid whose maximum was 1.0. That flag is the
    guard meant to catch exactly this failure, so its silent malfunction is worse
    than the pin it missed. Fix it, then re-audit every recorded row rather than
    only new ones.
12. **Split selection and final-fit protocols is permitted, with a required
    bias check.** Cheap selection (few sweeps, one restart) plus a
    fully-converged reported fit is a fair trade *only if* the ranking is
    actually invariant to convergence state. It may not be: better-regularised
    problems converge faster, so at a fixed small sweep budget high-λ candidates
    sit nearer their converged values than low-λ ones, **tilting selection toward
    over-regularisation, worst at high rank.** Same capacity-scaled artifact
    family as guards 2 and 2b.

    Required: for ≥2 (rung, complexity) pairs, run selection at the cheap budget
    **and** at full convergence, and confirm the selected λ matches. Log the
    comparison. If high-λ systematically wins at the cheap budget, raise the
    selection budget or normalise the criterion by convergence state.
### Fifth revision — after L2 passed with per-block ridge

14. **No headline number may come from a capped fit.** L2 had all four S4 rows
    at the 400 cap and still improving while S3 converged in 12–47 sweeps and
    never hit it — a converged rung being compared against an unconverged one.
    That is currently conservative (S4 is the handicapped side, so the gap is
    understated), but conservatism by accident is not a guard. Raise the cap or
    improve the criterion until the reported rung converges. **This is the top
    open item, above budget overruns.**

    Corollary: E4's sharpness ratio is untrustworthy while *both* endpoints are
    capped, and non-monotonicity past the exact rank (R=24 worse than R=16) is
    presumed to be this artifact until convergence is achieved.

15. **Expect the cap problem to worsen on real data.** Exact rank is
    `rank(A)·d_head` ≈ 4096 for a real head, far above the R ≤ 256 sweep, so
    real-data S4 sits entirely in the under-parameterised regime — no sharp
    collapse, gradual improvement, and exactly where sweep demand is highest.
    Fix convergence *before* L5, not during it.

16. **Redundant blocks make ridge selection degenerate — expected, not a bug.**
    Past the exact rank the trilinear block represents a bias-free teacher
    alone, so the affine base's optimal contribution is zero, validation error
    goes flat in `λ_aff`, and selection ties are broken arbitrarily (R=16 chose
    1, R=24 chose 1e6 at the rail). Confirm by checking flatness of the
    validation criterion across `λ_aff` at R ≥ exact rank, and **suppress the
    rail flag when the criterion is flat** or it will cry wolf. Note that block
    decomposition stops being interpretable past the exact rank even though the
    metric remains valid.

17. **Run the `shifted` arm BEFORE L3–L5.** It is what converts E2 from a parity
    identity into a measurement and supplies the calibrated reference for
    reading a real-data gap. Producing the real number first means having no
    basis to interpret it. Fits the local budget on its own (~22 min) even if
    both arms together do not.

18. Under parity, E2 now passes by **regularisation** (both quadratic blocks at
    λ=1e6, the rail) rather than by fitting. Correct under a symmetric measure,
    but weaker evidence than the seven-figure agreement suggests. The shifted arm
    is where E2 becomes a real test.

13. **Hitting the sweep cap is not automatically intrinsic.** Under parity the
    zero-coefficient directions are genuinely flat, and ALS will wander on them —
    but flat directions are what regularisation exists for. With a large
    per-block λ they get pinned and conditioning is restored. Only report
    cap-hitting as an honest property of an unfittable rung **after** guard 2a is
    in place and it persists. Expect 2a to reduce sweep demand generally.

**Framing rule going forward:** never state an R-free conclusion. Low rank is the
subject of the experiment, not a limitation of it (§10 makes R the measure of
optical complexity, and real hardware has finite modes). The infinite-R question
is the theorem and is already settled. Every claim is a gap-at-R claim.

Confirmed good, no change needed: ALS factor renormalisation per sweep, and
ridge scaled by `trace(JᵀJ)/p` rather than an absolute λ. The second one was
silently deciding the answer — keep it.

---

## Context you need

We are testing whether a *reduced* form of attention — one that free-space
diffractive optics could physically compute — reproduces the input→output
behaviour of a real pretrained attention head.

This experiment is **entirely digital**. No optics, no wave simulation. The
reason: the best achievable digital fit is a mathematical **upper bound** on
what the hardware can do. If the function class fails here, no mask design
rescues it. That makes this the cheapest decisive experiment available.

The physics background, in one paragraph. A diffractive network is linear in the
input field; a photodetector squares once. So a strict optical stack computes
**quadratic** functions of the token fields, `X†QX`. Unnormalised attention is
`(q·k_j)v_j`, which is **cubic** in the raw hidden states. Adding depth or more
phase pixels buys better coverage of the quadratic coefficients; it never
creates the missing third-order basis functions. Adding one intensity-dependent
(χ⁽³⁾) element mid-path *does* create them, but it is the one exotic component
in the proposed hardware.

**So the number this experiment exists to produce is the gap between the best
quadratic fit and the best trilinear fit.** Small gap ⇒ the simple hardware
suffices and the exotic element is unnecessary complexity. Large gap ⇒ we have
quantitative justification to build it. Either outcome is a result.

---

## Deliverable

A repo that runs on a laptop CPU **and** on Colab, producing for each
(model, layer, head, teacher, student, rank, seed) a row of held-out metrics,
plus the headline figure: **error vs rank, one curve per student rung, one
panel per teacher.**

---

## Part 1 — Teachers

Load a pretrained model, pick one attention head, and read out its behaviour
three different ways **from the same trained weights**. Do not train anything.

For layer input `H ∈ R^{L×d}`, head projections `W_Q, W_K, W_V`, query position
`t` (use `[CLS]`/index 0 for BERT, last real token for GPT-2):

```
q = W_Q h_t,  k_j = W_K h_j,  v_j = W_V h_j,  s_j = (q·k_j)/sqrt(d_head)
```

| id | name | definition | why it's here |
|----|------|-----------|---------------|
| T1 | linear attention | `y = Σ_j s_j v_j` | **exactly cubic** in H. The clean target — surrogate gap is interpretable. |
| T2 | unnormalised softmax | `y = Σ_j exp(s_j − max_l s_l) v_j` | adds higher order, no cross-token competition |
| T3 | full softmax | `y = Σ_j softmax(s)_j v_j` | the real thing reviewers care about |

**Gotcha to respect:** T2 *must* include the `− max_l s_l` inside the
definition, not as a hidden numerical trick. `exp(s_j − m) = e^{−m} exp(s_j)`,
so shifting rescales the target by a per-sample scalar and silently changes the
regression problem. Define it shifted, document it, and be consistent.

**Masking:** padding tokens are excluded from every `Σ_j`. The students must
receive the same mask — if the teacher sums over 11 real tokens and the student
sums over 16, you are measuring a masking bug.

Validate extraction by reconstructing T3 from the model's own
`output_attentions=True` and asserting agreement to ~1e−5. Fail loudly if not.

### Models

1. `google/bert_uncased_L-2_H-128_A-2` — pilot. d=128, d_head=64, 2 heads.
2. `gpt2` (small) — replication. d=768, d_head=64, 12 heads, causal.

### Layer choice — important

Run **layer 1**, i.e. `hidden_states[1]` into `encoder.layer[1]`.

Also run layer 0, but **label it a positive control, not a result.** At layer 0
the hidden state is embedding+position(+segment) then LayerNorm, so at a fixed
position `h_j` lives on a finite set of size |V| and `h⊗h` is exactly linear in
a one-hot code. Success there is guaranteed by construction and says nothing
about the manifold hypothesis. It only proves the harness works.

---

## Part 2 — Students (the ladder)

Input is always `H` — the layer input, never precomputed q/k/v. Let
`h_q = H[t]`, `X = vec(H) ∈ R^{Ld}`. Output is the 64-dim head output.

### The ladder MUST be nested (revision — supersedes the pure forms)

Every rung contains all lower rungs. Write `AFF = A X + b` for the shared affine
base:

| id | form | class |
|----|------|-------|
| S0 | `ŷ = mean(y_train)` | baseline floor |
| S1 | `ŷ = AFF` | affine |
| S2 | `ŷ = AFF + W[(U X) ⊙ (V X)]` | affine + general quadratic (cf. §16) |
| S3 | `ŷ = AFF + Σ_j W[(U h_q) ⊙ (V h_j)]` | affine + structured quadratic (cf. §17) |
| S4 | `ŷ = AFF + Σ_j W_2[(U h_q) ⊙ (V h_j)] + W_3[(U_q h_q) ⊙ Σ_j ((U_k h_j) ⊙ (U_v h_j))]` | **+ Hadamard-trilinear** |

**Why, and why this is not a fudge.** Real heads have biases. Expanding
`s_j = ((W_Q h_t + b_Q)·(W_K h_j + b_K))/√d` with `v_j = W_V h_j + b_V`, the
teacher is a full polynomial of degree ≤ 3 — cubic, quadratic, linear and
constant parts all present. A pure-trilinear S4 cannot represent the order-1 or
order-2 terms *at all*, so it could lose to S3 for reasons that have nothing to
do with polynomial order, and the headline gap would be measuring the wrong
thing.

Nesting is also the physically accurate choice. Source document **§1.6**: adding
a coherent reference field makes the detector output contain constant, linear
*and* quadratic terms, with `X̃ = [1; X]` keeping it a quadratic form. The affine
base is free in hardware. Likewise the χ⁽³⁾ machine retains its linear path when
the plane is added, so S4 carrying lower-order terms is correct, not charitable.

§16/§17 describe a *strict* machine with no reference field, which is why their
forms are pure. Annotate that deviation wherever the code cites those sections.

- S2 is the *upper bound* on the strict optical class.
- **S4 − S3 is the headline.** With nesting, that difference is unambiguously
  what the extra Hadamard factor buys — everything else is shared.
- S4 is not dot-product attention and we do not claim it is. Its top-order term
  is `q ⊙ Σ_j v_j ⊙ k_j`, the Hadamard-factored operator — the same function
  class as the v4 architecture, which is why v4's measured numbers apply to it.
- Fit all blocks **jointly** (the affine base is just another ALS block). Fitting
  the base first and the higher orders on the residual is order-dependent and
  will not give the same answer.

Shapes: `U,V ∈ R^{R×Ld}` for S2; `U,V ∈ R^{R×d}` for S3 and S4's quadratic term;
`U_q,U_k,U_v ∈ R^{R×d}` for S4's trilinear term; `W ∈ R^{64×R}` throughout.

### Bias-free teacher diagnostic

Add a cheap variant `T1b`: T1 with `b_Q = b_K = b_V = 0`, which is **exactly
cubic**. Not a headline result — it is no longer a real trained head — but it
isolates the pure-order question and should behave like the synthetic case.
Useful for confirming that any residual S4−S3 weirdness is about biases and not
about the implementation.

Rank sweep: `R ∈ {1,2,4,8,16,32,64,128,256}`.

---

## Part 3 — Fair-comparison guards (do not skip; this is where it goes wrong)

This project has **already withdrawn one result** to this exact failure mode: a
claim of "factored beats full-state, 0.998 vs 0.930" turned out to be an
under-trained baseline — tuned, it reached 0.979 at p=0.194. The ladder here
invites the identical mistake, because the weaker rung is the one whose failure
we want to report.

### Fitting method: use alternating least squares, not SGD

**This is the single most important design choice in the experiment.** Every
student is *multilinear in its parameter blocks*: fix all blocks but one and the
model is linear in the remaining block, so that block has a closed-form least-
squares solution. Sweep the blocks to convergence.

- S3 has three blocks (`U`, `V`, `W`); S4 has four (`U_q`, `U_k`, `U_v`, `W`).
- Check the algebra holds before implementing. For S3:
  `ŷ_c = Σ_r W_cr (u_r·h_q)(v_r·Σ_j h_j)` — manifestly linear in `U` for fixed
  `V, W`. S4 factors the same way.

Why this matters more than speed: **ALS has no learning rate.** The
under-trained-baseline trap that cost this project a published claim is a
tuning-budget artifact, and ALS removes the tuning budget from the comparison
entirely. There is no knob left to under-tune the rung you want to fail.

And the headline pair is exactly where ALS is cheapest. S3 and S4 both project
from `d`-dimensional states (128 for BERT-tiny), so each block solve is at most
`R×d` = 32k unknowns at R=256 — small dense solves, seconds each. **The number
this whole experiment exists to produce is computable in closed form.**

### S2 does not use ALS at all (revision — supersedes the SGD fallback)

ALS is the *wrong parameterization* for S2, not merely a flaky one. Measured:
across five known-answer instances ALS recovered its own generating form once in
five, and 8 restarts barely helped. The cause is structural — an unconstrained
quadratic needs no low-rank factorization, and imposing one makes a convex
problem nonconvex for nothing.

`y_c = X†Q_c X + c` is **linear in `Q_c`**, so fit it as a linear regression on
quadratic monomials. Project `X` onto its top-`K` principal components first
(`K(K+1)/2` features; 2080 at K=64), then closed-form ridge. No local minima, no
learning rate, cheaper than SGD.

**One caveat that must be measured, not assumed.** PCA is unsupervised — it
keeps high-variance directions, not high-predictive ones. A rank-R ALS fit
ranges over the full space and could load onto a low-variance direction that
predicts well; the top-K projection cannot. The two are *not* nested and neither
strictly dominates. Since S2 is the upper bound on the strict optical class, an
under-estimated S2 understates precisely the class this experiment exists to
bound. So:

- **Sweep K and report error vs K.** If it saturates by K=64, the subspace
  restriction is not binding and the assumption has become a measurement.
- Fit PCA on **training data only**; apply to val/test.
- Keep the ALS numbers as a recorded comparison, not as the primary fit.
- On synthetic targets that are exactly representable, the PCA-quadratic must
  recover them once `K ≥` the true dimension. Use that as the known-answer check.

S3 and S4 keep ALS — they are genuinely low-rank by construction and the
factorization is the model, not an imposition.

Run SGD as a **cross-check on a small case** and confirm it agrees with ALS. If
they disagree, one of them is wrong and you need to know which before trusting
any number.

### Guards — enforce all of these and log compliance in `summary.json`

1. **Identical fitting budget per rung.** Same ALS sweep count, same convergence
   tolerance, same ridge selection procedure. Where SGD is used (S2 fallback,
   cross-checks), the same optimizer, LR grid, epoch cap, patience and batch
   size for every rung. No rung gets extra attention.
2. **Ridge strength re-selected on validation at EVERY (rung, teacher, rank).**
   *Corrected — an earlier version of this guard said "chosen at one reference
   rank, then frozen for the sweep." That is wrong for ridge and it produced a
   real artifact in L2:* nested rungs rose to VNME 1.06–1.10, worse than the
   mean predictor, because a λ selected at K=4 (10 monomials) badly
   under-regularises at K=64 (2080 monomials) when the true coefficients are
   near zero. Freezing was written for the SGD/learning-rate case and does not
   transfer.

   Fairness comes from using the **same grid and the same selection procedure**
   everywhere — not the same λ value. Log the selected λ per fit and flag any
   that lands on a grid boundary; pinned-at-maximum means the grid must extend
   further up.

   **Sanity invariant:** with nesting plus per-config selection, a higher rung
   should never test materially worse than a rung it contains. If it does, the
   regulariser is being under-selected, not the class being exposed.

2a. **Ridge must be PER BLOCK, not one shared λ.** *(Added after the first refit
   — per-config selection alone did not fix the drift.)* A single λ penalising
   the affine base and the higher-order blocks together cannot do both jobs: the
   affine base carries real signal and wants light shrinkage, while a
   higher-order block whose true coefficients are zero wants λ→∞. Raising λ to
   suppress the useless block also destroys the useful one, so validation settles
   on an intermediate value that is bad at both. Observed signature: S1 selects
   λ=1 and scores 0.9085; S2 at K=64 selects λ=100 and drifts to 0.9977.

   Use a separate λ per block, selected jointly on validation. Simplest version
   that works: leave the affine base unpenalised (or on its own light λ) and
   apply the selected λ only to higher-order terms. Then `λ_higher → ∞` recovers
   the lower rung **exactly**, which makes the sanity invariant structural rather
   than aspirational.

   **Confirming diagnostic:** log the fitted affine block's norm for every rung.
   If ‖A‖ shrinks going from S1 to S2 at high K, the shared-λ pathology is
   present.

2b. **Convergence-based stopping, not a fixed sweep budget.** A fixed ALS sweep
   count systematically under-converges high-rank configs — the under-trained
   baseline trap, inverted to penalise the high-capacity end. Record
   sweeps-to-convergence and final relative change for every fit, and flag any
   config that hit the cap. Non-monotonic error-vs-rank that survives
   convergence is a result; the rest is an artifact.
3. **S1 in closed form** (ridge) as well as by SGD; report both. If they
   disagree, the training loop is wrong.
4. **Parameter matching, not just rank matching.** S4 at rank R has ~3Rd
   projection params; S3 has ~2Rd. Also run S3 at `R' = 1.5R` so there is a
   genuinely parameter-matched comparator. Report error vs R *and* error vs
   parameter count. If the S4−S3 gap survives parameter matching, it is real; if
   it vanishes, the "gap" was capacity, not order.
5. **≥5 seeds** for every reported point, 95% CIs. Use logit intervals for
   bounded quantities, and a test rather than interval overlap for comparisons.
6. **Controls from §22:** shuffled context, query-only, position-only. If
   query-only already does well, the head is not doing contextual work and that
   head's result means nothing.

---

## Part 4 — Synthetic known-answer validation (run this FIRST)

Before touching a real model, build a synthetic head with random `W_Q,W_K,W_V`
and hidden states drawn i.i.d. `N(0,I)` — deliberately **no manifold structure**.
Use teacher T1.

Pre-registered expectations. If these fail, the harness is broken, not the
science:

- **S4 must reach near machine precision.** It has the exact functional form of
  T1. If it plateaus, the trilinear implementation or the masking is wrong.
- **S2 and S3 must equal S1 to within noise** — not merely "plateau."
  *(Sharpened after the first refit: the centered arm has an exactly known
  answer, so use it.)* A bias-free T1 is odd (degree 3). Linear is **also odd**,
  which is why S1 scores 0.9085 rather than 1.0 — it is not orthogonal to the
  teacher. Quadratics are even, hence orthogonal under a symmetric measure, so
  their true coefficients are **exactly zero** and the best affine-plus-quadratic
  fit *is* the best affine fit.

  Pass criterion: `S2 ≈ S3 ≈ S1`. Any material excess over S1 is a
  regularisation artifact, not a property of the function class. If a quadratic
  rung instead fits a Gaussian-input cubic teacher *well*, there is a leak —
  most likely the students are seeing q/k/v instead of H.

### Symmetry breaking is required (added after L2)

The centered-Gaussian + bias-free-teacher case is **rigged in S4's favour by
parity**, and E2 as originally written measures a symmetry identity rather than
an inability. A bias-free T1 is an odd (degree-3) function; quadratic students
are even; under a symmetric measure they are orthogonal, so the best quadratic
approximation is exactly the constant and VNME ≈ 1 is guaranteed by construction.

This also makes the centered case unrepresentative in the way that matters most:
real hidden states after LayerNorm are strongly anisotropic with a large mean
component, and that asymmetry is precisely the structure that could let
quadratics capture part of a cubic.

So add a **mean-shifted variant**: `h ~ N(μ, Σ)` with `μ ≠ 0`, and/or carry the
teacher biases. Same harness, new data generator, a few minutes. Report both.
The centered case stays as the hardest-case bound; the shifted case is the one
that calibrates what to expect on real data. Interpret the real-data gap against
the shifted variant, not the centered one.

Then a second synthetic run with hidden states on a **low-dimensional manifold**
(`H = G R`, `G` k-dim Gaussian, `k ≪ d`; sweep k). The quadratic rungs should
recover as k falls. This calibrates *how much manifold structure closes the gap*
with known ground truth, and gives the real-data result a reference axis. This
is a genuinely useful measurement, not just a unit test — keep its output.

---

## Part 5 — Metrics and output contract

Metrics on held-out test: **NMSE**, **VNME** (normalised against the mean
predictor), **R²** overall and per output coordinate, **cosine similarity**.
Never report raw MSE — it is not comparable across models with different output
scales.

Split 70/15/15 **by sentence before tokenisation**, no near-duplicates across
splits.

Follow the project's existing convention: every experiment writes `data.csv` +
`summary.json` + figures. **Anything that will be quoted in a paper must be in
the CSV or JSON.** Never fabricate a number — write `"status": "not_run"` with a
reason instead.

Also record, before results exist, what each outcome would mean (Cases A–F in
the source document). Pre-registering the interpretation is this project's
standing convention.

---

## Part 6 — Two hard tiers: LOCAL (≤30 min) and COLAB

**Binding constraint: nothing on the laptop may exceed 30 minutes.** Design the
CLI around two explicit profiles, `--profile local` and `--profile colab`. Any
run that would breach the local budget must **refuse to start** and print the
Colab command instead — do not let it silently run for hours.

Every stage must print a time estimate before executing and its actual wall time
after. Budgets are stated per stage below; if a measured time exceeds its budget
by more than 2×, stop and report rather than continuing.

### LOCAL tier — ~20 min total, and it ends with a real number

| # | stage | budget |
|---|-------|--------|
| L1 | `--smoke` (200 sentences, R ∈ {4,16}, 1 seed, 1 teacher) | 2 min |
| L2 | **Synthetic known-answer validation** (Part 4), small dims: d=32, L=8, N=4000 | 8 min |
| L3 | BERT-tiny extraction, 10k sentences, layer 1 + reconstruction assertion | 3 min |
| L4 | S0 mean predictor + S1 closed-form ridge | 1 min |
| L5 | **One ladder slice**: T1 only, R=64, all four rungs, 1 seed, ALS | 6 min |

L5 is the point of the local tier. It gives you a first S4−S3 gap in under half
an hour, which is what decides whether the Colab grid is worth queueing at all.

Keep the synthetic validation local and small — d=32 makes every block solve
trivial, and it is the stage you will re-run most often while debugging. The
manifold sweep (varying k) goes to Colab; the core known-answer check stays
local.

### COLAB tier — everything with a sweep in it

Rank sweep, all three teachers, ≥5 seeds, parameter matching, the §22 controls,
the synthetic manifold sweep, and all of GPT-2.

| run | Colab T4 |
|---|---|
| BERT-tiny full grid (4 rungs × 9 ranks × 3 teachers × 5 seeds) | ~45–70 min |
| synthetic manifold sweep | ~15 min |
| GPT-2 small, same grid | ~3 h |

Cost note: S2 dominates. It projects from the 2048-dim flattened `X` while S3/S4
project from the 128-dim state, so S2 at R=256 is roughly 16× the cost of S4 at
the same rank. If time is tight, cap S2's rank before cutting seeds — S2 is the
upper-bound measurement, S3/S4 are the headline.

**GPT-2 never runs locally.** d=768 makes `X` 12288-dimensional and CPU
extraction alone is ~30 min, breaching the budget before any fitting starts.
Have `--profile local` hard-refuse GPT-2 with a clear message.

### Requirements for both

- `run_pilot.py` (CLI) **and** `colab_pilot.ipynb` that pip-installs, mounts
  Drive, and writes results there so a disconnect doesn't lose the run.
- Checkpoint after **every fit**, resumable by re-running the same command —
  Colab free tier disconnects without warning.
- Cache extracted tensors to disk (`.npz`, fp16 fine) so grids re-run without
  re-extraction. Extraction is a local-tier job; the cache is what you upload.
- Identical code path in both profiles. The profile changes the *grid*, never
  the *method* — otherwise local and Colab numbers aren't comparable.

---

## Suggested order of work

1. Repo skeleton + `--smoke` (L1).
2. **Synthetic validation (L2). Do not proceed until it passes.**
3. BERT-tiny extraction + T1/T2/T3 with the reconstruction assertion (L3).
4. Ladder with ALS + fair-comparison guards; S1 closed form (L4).
5. **Single ladder slice (L5). Stop here and report the S4−S3 gap.** That number
   decides whether the Colab grid is worth running.
6. Colab: full grid, then figure — error vs rank, one curve per rung, one panel
   per teacher.

Ask me before adding any dependency beyond torch / transformers / datasets /
numpy / scipy / pandas / matplotlib.

Ask me before adding any dependency beyond torch / transformers / datasets /
numpy / scipy / pandas / matplotlib.
