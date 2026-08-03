# Stage −1 — digital surrogate ladder for trained attention heads

**Status: step 1 of 6 complete.** Skeleton + `--smoke` (L1) run end to end.
L2–L5 are declared and refuse to fabricate: they write
`"status": "not_run"` with a reason.

Brief: `D2NN LLM/paper/STAGE_MINUS1_BRIEF.md`.

---

## What this measures

Whether a *reduced* form of attention — one free-space diffractive optics could
physically compute — reproduces the input→output behaviour of a real pretrained
attention head.

The experiment is entirely digital. No optics, no wave simulation. The best
achievable digital fit is a mathematical **upper bound** on what the hardware
can do, so if the function class fails here no mask design rescues it.

A diffractive stack is linear in the input field and the photodetector squares
once, so a strict optical stack computes **quadratic** functions of the token
fields. Unnormalised attention `(q·k_j)v_j` is **cubic** in the raw hidden
states. Depth and pixel count buy better coverage of the quadratic
coefficients; they never create the missing third-order basis functions. One
intensity-dependent (χ⁽³⁾) element mid-path does create them — and it is the one
exotic component in the proposed hardware.

**So the number this experiment exists to produce is the gap between the best
quadratic fit and the best trilinear fit.** Small gap → the simple hardware
suffices and the exotic element is unnecessary complexity. Large gap →
quantitative justification to build it. Either outcome is a result.

---

## Layout

```
run_pilot.py        CLI: profiles, stages, budget enforcement
test_algebra.py     known-answer checks on the ALS machinery -- run this first
s1lib/
  config.py         profiles, grids, budgets, the shared FitConfig
  extract.py        corpus, layer-input extraction, .npz cache, T3 assertion
  teachers.py       T1/T2/T3 read-outs + the synthetic head
  students.py       the S0..S4 ladder + the ALS driver
  linalg.py         closed-form block solves (dense normal equations / LSMR)
  metrics.py        NMSE, VNME, R2, cosine, logit CIs, Welch
  runner.py         grid driver + the fair-comparison guards
  contract.py       data.csv / summary.json, stage budgets, checkpointing
```

Results go to `results/stage_minus1/`, cache to `results/stage_minus1/_cache/`.

---

## Running it

```bash
python test_algebra.py                  # machinery checks, ~3 min
python run_pilot.py --smoke             # L1, ~80 s
python run_pilot.py --list-stages
python run_pilot.py --profile local     # L1..L5, <= 30 min  (L2-L5 pending)
python run_pilot.py --profile colab     # the full grid
```

`--profile local` hard-refuses GPT-2: d=768 makes `X` 12288-dimensional and CPU
extraction alone breaches the 30-minute budget before any fitting starts. It
prints the Colab command instead of silently running for hours.

---

## The ladder — nested

Input is always `H`, the layer input — never precomputed q/k/v.
`h_q = H[t]`, `X = vec(H)`, `m = Σⱼ hⱼ`, output is the 64-dim head output.
Write `AFF = A X + b` for the shared affine base.

| id | form | class |
|----|------|-------|
| S0 | `ŷ = mean(y_train)` | baseline floor |
| S1 | `ŷ = AFF` | affine |
| S2 | `ŷ = AFF + quadratic(X)` | affine + general quadratic |
| S3 | `ŷ = AFF + W₂[(U h_q) ⊙ (V m)]` | affine + structured quadratic |
| S4 | `ŷ = AFF + W₂[(U h_q) ⊙ (V m)] + W₃[(U_q h_q) ⊙ Σⱼ((U_k hⱼ) ⊙ (U_v hⱼ))]` | **+ Hadamard-trilinear** |

**Every rung contains all lower rungs.** Real heads have biases, so expanding
`s_j` against `v_j = W_V h_j + b_V` leaves a full polynomial of degree ≤ 3 —
cubic, quadratic, linear and constant parts all present. A *pure*-trilinear S4
cannot represent the order-1 or order-2 terms at all, so it could lose to S3 for
reasons unrelated to polynomial order, and the headline gap would measure the
wrong thing.

Nesting is also physically accurate. Source document **§1.6**: a coherent
reference field puts constant, linear *and* quadratic terms into the detector
output, with `X̃ = [1; X]` keeping it a quadratic form. The affine base is free
in hardware, and the χ⁽³⁾ machine keeps its linear path when the plane is added.

> **Deviation on record.** §16 and §17 give *pure* forms because they describe a
> strict machine with no reference field. The ladder here deviates deliberately,
> per §1.6. The deviation is annotated in `students.py` and in every
> `summary.json` under `standing_caveats`.

All blocks are fitted **jointly** — the affine base is just another block in the
same readout solve. Fitting the base first and higher orders on the residual is
order-dependent and gives a different answer.

**S4 − S3 is the headline.** With nesting, that difference is unambiguously what
the extra Hadamard factor buys; everything else is shared. S4 is not dot-product
attention and we do not claim it is — its top-order term is `q ⊙ Σⱼ vⱼ ⊙ kⱼ`.

Because W and `U h_q` do not depend on j, S3's sum over j collapses exactly to
`(V Σⱼ hⱼ)` — it sees context only through the masked token sum. That is a
property of the form, not a simplification imposed here, and `test_algebra.py`
check 7 verifies it.

### How much rank S4 needs — and why it matters

T1 is `y = Σⱼ (h_qᵀ A hⱼ) B hⱼ`. Writing `A = Σ_p σ_p α_p β_pᵀ`, this is
*exactly* S4's trilinear form with `r = (p, c')`:
`U_q[r]=α_p, U_k[r]=β_p, U_v[r]=B_{c'}, W₃[c,r]=σ_p δ_{c,c'}`. So S4 represents
T1 exactly at

    R = rank(A) · d_head

verified by explicit construction (check 6), not only by fitting: at
`d_head = 8` the error is 1.5e−15 at R = 64 and 1.2e−01 at R = 48.

**Consequence, stated plainly:** for a real head with `d_head = 64` this is
~4096, far above the R ≤ 256 of the sweep. On real data S4 is *not* expected to
reach machine precision at any rank we run. The headline gap therefore measures
what the trilinear term buys **at a given optical mode count** — which is
exactly the quantity §10 calls the measure of optical complexity. It is not a
claim about the exact function class.

---

## Why ALS and not SGD

Every student is multilinear in its parameter blocks: fix all blocks but one
and the model is linear in the remainder, which then has a closed-form
least-squares solution.

This matters more than speed. **ALS has no learning rate.** This project has
already withdrawn one result to an under-trained baseline — "factored beats
full-state, 0.998 vs 0.930", where the 0.930 reached 0.979 once tuned (Welch
p = 0.194). The ladder here invites the identical mistake, because the weaker
rung is the one whose failure we want to report. ALS removes the tuning budget
from the comparison entirely: there is no knob left to under-tune the rung we
want to fail.

Two solver paths, selected by **unknown count alone**, so S3 and S4 at the same
rank always take the same path:

- **dense** — exact normal equations. The Gram factors as
  `J'J = (G ⊗ 1_{d×d}) ⊙ (Z'Z)` with `G = W'W`.
- **LSMR** — never forms J; matvec and rmatvec both cost `O(nRd)`, so the
  iterative path stays cheap at R = 256 where the dense Gram would be 8.6 GB.

---

## Two things found while building this

Both were found by check 4 of `test_algebra.py` — each rung fitting a target
generated by its *own* functional form, where the answer must be machine
precision. Neither was visible from the real-data numbers alone.

**1. ALS stalls without factor renormalisation.** Every factorisation carries a
scaling degeneracy (`u_r → α u_r` with `v_r → v_r/α` is a no-op). Left alone
the factors drift to wildly different scales and the *next* block solve becomes
ill-conditioned. S2 is worst hit, because its two factors read the same `X`:
it stalled at VNME 6.5e−2 on a target it can represent exactly. Renormalising
each factor's rows every sweep — free, since the readout is re-solved
immediately after and absorbs the scale — moved that to 1.2e−16.

**2. A fixed absolute ridge is not a fair shared grid.** The rungs read states
of very different scale: S2 projects from the flattened `X` (norm ~√(Ld)),
S3/S4 from a single d-dimensional state. The same grid point therefore
regularised S2 far more weakly than S3/S4, so "the same ridge grid for every
rung" was fair in name only. Scaling λ by `trace(J'J)/p` makes one grid point
mean the same amount of regularisation everywhere. On the smoke run this moved
S3/S4 from VNME 2.1–13.1 (*worse* than predicting the mean) to 0.60–0.81.

A deterministic principal-subspace initialisation was also tried and **left
off**: on the known-answer test it was consistently the worst start for S2, so
the default is seeded random restarts (best of 3, chosen on training
objective). The evidence is recorded in `config.py` next to the setting.

---

## The synthetic case is sharper than "plateaus above zero"

Part 4 predicts the quadratic rungs plateau. On i.i.d. Gaussian `H` the
prediction can be made exact, by parity:

- teacher T1 with a bias-free head is a **pure odd** (cubic) function of `H`;
- every quadratic-plus-constant function is **even**;
- odd and even polynomials are **orthogonal under a Gaussian measure**.

So the best quadratic approximation to this teacher is exactly its mean —
`VNME = 1`, not merely "above zero". The only headroom below 1 is the linear
part, which is odd, which is why S1 lands slightly under 1 and the quadratic
rungs cannot beat it.

That makes the synthetic check **two-sided**, and the second side matters: a
quadratic rung scoring far *above* the mean predictor is not evidence of a
function-class limit, it is an unregularised fit diverging. That is not
hypothetical — it is what the first L2 run did, S3 climbing 1.03 → 1.42 with
rank at an effectively-zero ridge, which a one-sided "above 1e−3" check would
have passed.

## Guards

From Part 3 of the brief. Compliance is logged in every `summary.json`.

| # | guard | status |
|---|---|---|
| 1 | identical fitting budget per rung | **enforced** — one shared `FitConfig`; there is no per-rung override to pass |
| 2 | ridge chosen on validation, one reference rank, then frozen | **enforced** — value and grid on every row |
| 3 | S1 in closed form *and* by SGD, both reported | pending (L4) |
| 4 | parameter matching: S3 also at `R' = 1.5R` | pending (colab arm) |
| 5 | ≥5 seeds, 95 % CIs, logit intervals, a test not overlap | pending (colab); `metrics.py` has the machinery |
| 6 | controls: shuffled context, query-only, position-only | pending (colab arm) |

Masking is handled once, structurally: padded rows of `H` are zeroed when the
`Views` are built, so every sum over j — S3's `m`, S4's `z`, the flattened `X`
— is masked by construction. There is no separate mask to pass around and get
out of step with the teacher.

---

## Verified so far

- **T3 reconstruction assertion passes.** Teachers rebuilt from our own weight
  slicing agree with the model's `output_attentions` to 2.67e−07 against a
  1e−05 tolerance. Extraction fails loudly if this breaks.
- **S3 and S4 recover their own generating form to ~1e−24**, reliably.
- **The dense and LSMR paths agree**, so the solver switch cannot move a
  result.
- **L1 smoke runs in ~80 s** against a 120 s budget.

## Resolved since step 1

- **S2's ALS unreliability** — fixed by removing the nonconvexity rather than
  by more restarts or SGD. S2 is now a closed-form ridge on quadratic monomials
  of a top-K PCA projection. The evidence that forced this: on five known-answer
  instances, ALS recovered a target generated by S2's *own* form once in five,
  and 1→8 restarts moved the worst case only 5.2e−2 → 3.7e−2. The old form
  survives as the `S2_als` comparison arm, because the two are *not nested* and
  neither strictly dominates — PCA keeps high-variance directions, not
  high-predictive ones, so the honest upper bound is the better of the two.
  Hence also the **K sweep**, PCA fitted on training data only.
- **Teacher biases** — fixed by nesting the ladder on a shared affine base. See
  "The ladder" above.
- **The source document** now lives in `briefs/d2nn_attention_math_and_experiment.md`,
  so §-references resolve inside the tree, and Cases A–F are pre-registered
  verbatim in `s1lib/prereg.py` and copied into every `summary.json`.

## Known open items

- **Error vs rank is not monotone, for optimisation reasons.** Measured on the
  synthetic target (train VNME, exact rank 16):

  | R | 30 sweeps | 200 sweeps |
  |---|---|---|
  | 8 (below) | 1.66e−01 | 1.61e−01 |
  | **16 (exact)** | **1.50e−04** | **1.08e−09** |
  | 24 | 9.30e−05 | 8.28e−09 |
  | 32 | 4.65e−04 | 2.35e−06 |
  | 48 | 1.84e−03 | 1.23e−05 |

  Past the exact rank the error *rises* again at a fixed sweep budget: more
  parameters need more sweeps to converge. This is an ALS artefact, not a
  capacity effect — a larger rung strictly contains a smaller one. **A rising
  segment of an error-vs-rank curve must not be read as the function class
  saturating**, and any such reading needs a sweep-budget check first.
- **ALS convergence depends strongly on sweep budget near the exact rank.**
  Measured on the synthetic target, S4 at the exact rank reaches VNME 1.5e−4
  after 30 sweeps but 1.1e−9 after 200; below the exact rank it plateaus at
  ~1.6e−1 regardless (30 vs 200 sweeps: 0.166 → 0.161). L2 therefore runs a
  200-sweep budget while the comparative stages run 30. That is recorded in
  each `summary.json`, and guard 1 is unharmed — it requires the budget be
  identical *across rungs within a comparison*, which it is. But it does mean
  the real-data S4−S3 gap is measured at a budget where neither rung is fully
  converged, which is a caveat on the headline, not a bug.
- **`S2_als` still fails its own-form check** and is a declared `KNOWN_OPEN`
  exemption in `test_algebra.py`. That is now expected rather than concerning:
  it is a superseded comparison arm, not the primary S2.
- The smoke numbers are **not results** — 128 training sentences, cut-down ALS
  budget, `status="smoke"` on every row.
- **GPT-2 is written but unexercised.** Only BERT-tiny has actually been run.
