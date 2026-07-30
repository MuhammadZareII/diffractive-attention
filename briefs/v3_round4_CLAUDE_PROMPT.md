# Claude Code prompt — v3 numerical programme, round 4

> Paste below the line into Claude Code with `Indoor Experiment/` as the working
> directory. Rounds 1–3 results are in `../D2NN LLM/paper/v3_results/`.
> Read `INDEX.md` §"Round 3" first.

---

## Scope

Round 3 produced the paper's r = 32 result (R7, R9) and a throughput audit (R10).
**Do not redo those.** Two round-3 experiments were mis-specified — R8's objective
and R11's task — and both were correctly reported as such rather than dressed up.
Round 4 reruns exactly those two, with the specification errors fixed.

There is also one correction to the round-3 brief that has to be recorded before
anything is rebuilt on it, because the brief's own reasoning caused R8's failure.

---

## Correction to round-3 Finding 3 — scale-invariance was the wrong diagnosis

The round-3 brief said R1's objective failed for two reasons: it used **bulk**
statistics (effective rank, coherence) where writability is a **tail** property,
and it was **scale-invariant** where amplification is scale-dependent. R8 was
built to fix the second. **The second was wrong**, and R8 lost at r = 16 —
where there is no truncation and no √μ blind region to explain it.

At r = 16 every family has reconstruction residual ≈ 3e-15, so the 8-bit error is
pure quantisation. From `R8_mask_objective/data.csv`:

| family | ‖D⁺‖_F/r | ‖D‖_F | κ_F/r | 8-bit | err/amp | err/(κ_F/r) |
|---|---|---|---|---|---|---|
| trained-AoA | 157.6 | 0.570 | 89.8 | 0.0294 | 1.87e-4 | 3.28e-4 |
| random | 141.6 | 0.158 | 22.4 | 0.0070 | 4.91e-5 | 3.11e-4 |
| R1-optimised | 178.4 | 0.097 | 17.3 | **0.0051** | 2.83e-5 | 2.92e-4 |
| R8-optimised | **34.9** | 0.626 | 21.8 | 0.0084 | 2.40e-4 | 3.84e-4 |
| R8-opt + thr. pen. | 35.0 | 0.632 | 22.1 | 0.0084 | 2.40e-4 | 3.79e-4 |

`err/amp` spans **8.5×** — coefficient amplification does not predict the error.
`err/(κ_F/r)` is constant to **±14%** across five families spanning 5× in
amplification and 6.4× in ‖D‖_F, where

```
kappa_F = ‖D‖_F · ‖D⁺‖_F        (Frobenius condition number, scale-invariant)
```

R8 drove `‖D⁺‖_F` down 5.1× and `‖D‖_F` up 6.4×, so κ_F went 17.3 → 21.8 —
slightly **worse**. It optimised one factor of a product and inflated the other.

**Why scale-invariance is correct here.** `run_R6.py` sets the quantiser scale
per prompt, `sc = max|m|`, so the realisation error is *relative* and absolute
dictionary gain cannot enter it. R1's metrics were scale-invariant and bulk;
R8's was tail-sensitive and scale-dependent; κ_F is scale-invariant **and**
tail-sensitive, which is the combination both missed on one axis each.

Consequence for R10: **throughput is orthogonal to writability**, not in tension
with it. R10 stands as a link-budget concern in its own right. Two independent
knobs, not a trade-off — and R8 already showed `throughput_B = 0.876` is
reachable at r = 16, so both may be available at once.

### The calibrated error model

The two terms combine, and the constant is now measured:

```
err(tol)  ~=  sqrt( residual(tol)^2  +  ( c * kappa_F(tol) / r )^2 ),    c ~= 3.4e-4
```

Cross-check on R8's own r = 32 rows: minimum error 0.1957 against
`residual_at_best` 0.1907 — residual-dominated at the optimum, as the model
requires. This is differentiable and it is what R12 should optimise. Note that
κ_F alone does **not** cure the √μ blind region you diagnosed (‖D⁺_μ‖_F is still
blind below √μ at fixed μ); the **residual term** is what supplies the missing
pressure, because collapsing a singular direction now costs reconstruction
fidelity instead of being free.

### ★ The quantiser convention is load-bearing, and it is still unspecified

`HANDOFF.md` §3 item 3 lists the bit-depth convention as a cosmetic pre-submission
chore. It is not. The κ_F result above holds for a **per-prompt rescaled**
quantiser. For a **fixed-range** DAC — no per-prompt gain, one hardware
full-scale for all prompts — the error stops being relative and the
scale-dependent `‖m‖/‖S‖` returns as the governing quantity, which would make
R8's objective the correct one after all.

So R8's objective and κ_F are the right objectives for two *different* hardware
assumptions, and nothing in the programme has yet stated which is intended.
**R12 must run both quantiser models.** Whichever is realistic decides the design
rule, and the paper cannot state a design rule without stating the quantiser.

Record in `summary.json`, explicitly: bits per component, allocation between real
and imaginary parts, whether the scale is per-prompt or fixed, and what the
full-scale reference is. This closes `HANDOFF.md` item 3 properly.

---

## Global requirements — unchanged from rounds 2–3

≥ 5 seeds with 95 % CIs; logit intervals on bounded quantities; falsifier
pre-registered in `summary.json` and never revised; real `git_commit` plus
`engine_source_sha256`; engine gate 23/23; `data.csv` + `summary.json` +
`raw.mat` + figures; nothing quoted that is not in a CSV or JSON;
`"status": "not_run"` with a reason rather than a plausible fill.

**All dictionaries at grid 128, float64** (round-3 Gate C). Report
`D_frob_sq`, `sigma_min`, `sigma_max`, `pinv_frob`, `kappa_F`, `throughput_A`,
`throughput_B` on every dictionary built.

**One addition, learned from R8.** A falsifier must name a conclusion that
actually *follows* from the trigger. R8's falsifier said a trigger would mean
"mask design is not the lever for writability at all", which the programme's own
data contradicts — R1-optimised reaches 0.127 against trained-AoA's 0.545, a
4.3× gain from mask design alone. You were right to record the trigger and refuse
the inference. Write round-4 falsifiers so that does not recur: state the trigger,
and state only what it licenses.

---

## Gate D — validate the error model before optimising it

`c ≈ 3.4e-4` is fitted on five families at one r under one quantiser convention.
Do not optimise a model that has not been tested out of sample.

1. Predict `err(tol)` from the model for **every** family × r × tolerance
   combination already in `R7_regularised_writer/data.csv`, and report
   predicted-versus-actual: correlation, median absolute relative error, and the
   worst case.
2. Report `c` fitted separately at r = 16 and r = 32, and under both quantiser
   conventions. If `c` is not stable to within ~±25 % across these, the model is
   too crude to serve as an objective — say so, and fall back to optimising the
   measured min-over-tolerance error by finite differences on a small mask basis.
3. Check the model's failure mode at 6-bit and 4-bit as well as 8-bit. The
   quantisation term should scale as `2^-b`; verify that it does.

**Pass condition:** median absolute relative error below ~25 % across the R7 grid,
with no systematic bias in r or in tolerance.

---

## R12 — mask optimisation against the calibrated error model (R8 rerun)

**Hypothesis.** R8 failed because it optimised the coefficient-norm half of a
two-term error. Optimising the full model moves the quantity the evaluation
measures.

**Falsifier.** If optimising the calibrated model fails to improve
min-over-tolerance 8-bit error at r = 32 relative to the best round-one family
(R1-optimised, 0.124–0.127), then *this* objective does not transfer to the
evaluation metric either. That would license: mask optimisation improves
writability (already shown, 4.3× from R1-optimised over trained-AoA) but is not
reliably steerable by any closed-form dictionary objective tried so far, and the
paper should report the empirical family comparison rather than a design rule.
It would **not** license "mask design is not the lever".

1. Objective: the Gate-D-validated error model at the operating regularisation,
   with **both** terms. Report κ_F and the residual separately at every step so
   the trade the optimiser is making is visible in the log, not inferred
   afterwards.
2. Run under **both** quantiser conventions (per-prompt rescaled, fixed-range).
   These are expected to select different masks — that is the point.
3. Add a **throughput constraint** rather than a penalty: constrain
   `throughput_B >= 0.5` and report the constrained and unconstrained optima
   separately. R10 showed R1-optimised sits at 0.160; R8 reached 0.876. If
   writability at r = 32 is achievable at throughput ≥ 0.5, the paper's r = 32
   result no longer rests on the lowest-throughput dictionary in the set, which
   is currently its most exposed feature.
4. Compare seven families on the full metric set: flat, trained-AoA, random,
   R1-optimised, R8-optimised, **R12-optimised**, R12-optimised-constrained.
5. Report whether the objectives disagree — specifically whether R12-optimised
   has worse effective rank *and* worse `‖m‖/‖S‖` than R1-optimised and
   R8-optimised respectively while beating both on min-over-tolerance 8-bit error.
   If so, that is the design rule, and it is the third distinct objective this
   programme has tested, which is worth stating plainly.

**Watch for:** the same class of failure recurring. R1's objective omitted the
tail; R8's omitted the residual. Before accepting R12, ask what term *this*
objective omits that the evaluation still measures, and test it. Two for two so
far.

---

## R13 — end-to-end r = 32 with a task that reaches the tail (R11 rerun)

**Why R11 had no power.** K = 8 throughout, M ∈ {64, 256, 1024}; **163 of 180 runs
(90.6 %) landed at exactly 1.0000**, minimum accuracy 0.991. The context state
`S = Σ_j φ(k_j) v_jᵀ` has rank ≤ min(K, r), so **K = 8 fills 8 of the 32
available directions at r = 32**. The task never reached the ill-conditioned tail
that R7 truncates, so its verdict carries no information about amplification.

**Falsifier.** If accuracy at r = 32 holds up to K ≈ r and beyond with 8-bit
quantisation in the loop, then end-to-end training finds writable solutions in a
regime where the fit-then-quantise path needs regularisation — which supports
`INDEX.md`'s own reconciliation and means amplification binds the compilation
strategy rather than the architecture. If accuracy degrades as K approaches r,
amplification binds the architecture too, and R7's regularisation result does not
transfer to the trained setting.

1. Sweep **K ∈ {8, 16, 32, 64, 128}** with V scaled to keep chance level stated
   explicitly per configuration. K is the axis that matters; M is not.
2. Sweep **M ∈ {16, 32, 64, 256, 1024}** at r = 32 — M = 16 and 32 are 64× and
   32× compression and were never run. M = 16 at r = 16 was the one informative
   compressed point in X5 (0.849); its r = 32 counterpart is M = 64, which
   saturated, so go lower.
3. 8-bit and 6-bit straight-through in the loop, ≥ 5 seeds, digital control at
   equal coefficient count.
4. **Report saturation explicitly.** Give the fraction of runs at exactly 1.0000
   and the minimum accuracy for every cell. A cell with >50 % of runs at ceiling
   is uninformative and must be labelled as such in `data.csv`, not just noted in
   prose. R11's verdict was technically correct and substantively empty; the
   labelling is what prevents that being quoted later.
5. Fix the display artefact: `logit_ci` clips at ε = 1/(2n·100) = 1e-3, so a true
   1.0000 prints as 0.9990 with zero width. Either widen the clip or report
   ceiling counts alongside, so saturation is visible in the table.

---

## Housekeeping — small, and blocking quotation

1. **Reconcile 0.124 vs 0.1272.** `R7_regularised_writer` gives R1-optimised
   r = 32 min-8-bit as 0.124; `R8_mask_objective/data.csv` gives 0.1272 for the
   same family and r. Identify which differs (target ensemble, seed count, T grid)
   and record one canonical value.
2. **Table 2 of `main_v3.tex` is grid-64.** Gate C showed grid 64 and 128 agree to
   0.05 % on effective rank and differ **237 %** in the tail at r = 32. Recompute
   the R1-optimised row at grid 128 or label the table's grid. Note this is the
   bulk/tail lesson applied to the methodology that produced the bulk/tail lesson.
3. **Close `HANDOFF.md` items.** Item 4 (the 6 × 10³ figure) is closed by round-3
   Finding 1 — mark it so. Item 3 (bit-depth convention) is closed by R12's
   quantiser specification, and is upgraded from cosmetic to load-bearing.

---

## Reporting

Update `INDEX.md` with a round-4 section. Headline with CI, `falsifier_triggered`,
and claim tier for each of R12 and R13. Then answer directly:

1. **Gate D** — does the calibrated error model predict R7's measured errors out
   of sample, and is `c` stable across r and quantiser convention?
2. **R12** — does optimising the full model beat 0.124 at r = 32? What term does
   this objective omit?
3. **R12** — do the two quantiser conventions select different masks, and which
   objective is correct for which? State what hardware assumption the paper must
   therefore declare.
4. **R12** — is r = 32 writability achievable at `throughput_B ≥ 0.5`, i.e.
   without R1-optimised's 4.6× energy sacrifice?
5. **R13** — at what K does r = 32 accuracy begin to degrade with quantisation in
   the loop, and how does that compare to the retained rank at R7's best
   tolerance?
6. **R13** — how far down in M does r = 32 stay usable?

If a falsifier triggers, say so first and plainly, and state only the conclusion
the trigger licenses. Round 3's willingness to report two mis-specified
experiments as mis-specified — rather than reporting the technically-true but
empty verdicts they produced — is the reason round 4 knows what to fix.
