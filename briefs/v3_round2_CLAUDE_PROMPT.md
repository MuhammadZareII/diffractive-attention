# Claude Code prompt — v3 numerical programme, round 2

> Paste below the line into Claude Code with `Indoor Experiment/` as the working
> directory. Round 1 results are in `../D2NN LLM/paper/v3_results/`.

---

## What round 1 established, and what it left open

Round 1 (`v3_results/INDEX.md`) ran cleanly and honestly. Settled:

- **X1** — `r` is not the binding constraint: 239 usable modes at z = 100 mm
  (ε = 0.05) against `r` = 16–32.
- **X2** — uncompensated cross-frequency drift is severe (off-diagonal mixing
  **−4.26 dB** at 3 % BW, trained masks, path-delay; **−0.67 dB** resonant), and
  **full-matrix predistortion removes it to machine precision** (residual
  2.9e−16 … 4.4e−15 across all 108 rows) at **1.66 dB** noise cost.
  Diagonal-only correction fails (residual up to 0.98).
- **X6b** — one carrier suffices in both regimes; the comb is not needed in the
  datapath.
- **X5** — the block learns prompt-conditioned retrieval with physics in the
  loop: **0.998 accuracy / 0.997 paired at M = 64, r = 16** (4× compression),
  6 bits sufficient, 5 % write error tolerated, MATLAB↔PyTorch parity 2.9e−6.

Left open — and round 2 exists to close these:

1. **Dictionary conditioning was never optimised.** X3a shows reachability is
   free (`rank span{S_p} = r²`) but conditioning is the whole problem: coherence
   0.94, effective rank 74/1024, coefficient amplification `‖m‖/‖S‖ = 1.4e5` at
   r = 32. Crucially the `A`/`B` stacks were **AoA/localisation checkpoints
   trained for a different task**. Random masks already do far better
   (eff. rank 74 → 331, captured fraction 0.57 → 0.96). Nobody tried optimising.
2. **X4b fitted a writer to a fixed, task-mismatched dictionary and concluded the
   additive rule fails "structurally".** But X5 — which trains `g`, `A`, `B` and
   the readout *jointly* — succeeds completely. The same
   constraint-aware-training gap that reconciles X3b with X5 has not been applied
   to X4b, so "structural" is unproven.
3. **Real activations were never run** (`transformers` unavailable). Every X4/X4b
   number is synthetic, and the verdict swings hugely by ensemble: M₉₀/r² is 84 %
   for iid Gaussian but **15 % for correlated at r = 64**, improving with `r`.
4. **No error bars anywhere.** Every headline is a single run.

---

## Global requirements — these apply to every experiment below

**Repeats and uncertainty.** Round 1 reported point estimates. Round 2 must run
**≥ 5 seeds** for anything stochastic (training, random masks, ensemble draws)
and report **mean ± 95 % CI** in both `data.csv` and `summary.json`. A comparison
without overlapping-CI information is not a result. Add columns `seed`,
`n_seeds`, `ci_lo`, `ci_hi`.

**Pre-register the falsifier.** Before running each experiment, write into
`summary.json` a field `"falsifier"` stating the outcome that would count against
the hypothesis. Fill `"falsifier_triggered": true/false` afterwards. Do not
revise the falsifier after seeing results.

**Provenance.** `git init` both repos and commit before starting, so
`git_commit` can be filled honestly. Keep `engine_source_sha256`.

**Engine gate.** Round 1 recorded 22/23 with C2 failing (stale imaging LUT).
Either regenerate the C2 fixture with the current `gen_img_lut.m` so the run is
clean, or record an explicit signed-off waiver in `INDEX.md` noting C2 is on the
imaging path which v3 never touches. Do not silently carry the failure forward.

**Output contract** as round 1: `data.csv` + `summary.json` + `raw.mat` +
`fig_*.pdf/png` per experiment, `INDEX.md` updated, no number in `raw.mat` only.

**No fabricated numbers.** `"status": "not_run"` with a reason beats a plausible
value. This was honoured in round 1 — keep it.

---

## R1 — Dictionary-conditioned mask design ★ the lever nobody pulled

**Hypothesis.** The X3b/X4b failures are conditioning, not structure, and `A`/`B`
optimised for dictionary conditioning fix them.

**Falsifier.** If an optimised stack cannot beat random masks on effective rank
by ≥ 2×, or if X3b's 8-bit error stays above 0.5 with the optimised stack, then
conditioning is not the limiting factor and the architecture needs rethinking.

1. Define the objective directly on the physical dictionary
   `D = [vec(S_1) … vec(S_{M_cell})]`, `S_p = A e_p e_pᵀ B`:
   - maximise effective rank (participation ratio of the eigenvalues of `DᵀD` —
     use the **eigenvalue** PR, matching `run_X3_memory_block.m` after its
     correction, not the singular-value PR)
   - minimise mutual coherence `max_{p≠q} |⟨S_p,S_q⟩|/(‖S_p‖‖S_q‖)`
   - report both; optimise a weighted sum and sweep the weight
2. Optimise the phase masks in `A` and `B` by gradient descent through
   `train/physics.py`'s differentiable ASM. Keep everything else at STANDARDS
   values (28 GHz, 32×32, λ/2, K = 3 each side).
3. Compare four families on equal footing: **flat, trained-AoA, random,
   optimised**. Report effective rank, coherence, condition number,
   `‖m‖/‖S‖` amplification, and X3a.5 captured fraction at τ ∈ {0.1, 0.01, 0.001}.
4. **Re-run X3b in full with the optimised stack**: phase-only, amplitude-only,
   4/6/8 bits, 1 %/5 % write error, cell grouping 1024/256/64/16.

**Report.** Table: the four families × all conditioning metrics. Figure: X3b
realisation error vs bit depth, one curve per mask family — this is the figure
that shows whether mask design rescues precision.

**Why first.** Everything downstream inherits the dictionary. If R1 works, R2 and
the fabrication spec both change.

---

## R2 — X4b redone with joint training ★ decides the writer question

**Hypothesis.** The additive writer `m_t = Σ_j g(z_j)` fails in X4b because `g`
was fitted to a frozen task-mismatched dictionary, not because additivity is
structurally inadequate.

**Falsifier.** If held-out relative error stays above ~0.4 even with `A`, `B` and
`g` trained jointly on the optimised stack, additivity really is the obstruction
and v3 must adopt a gated or decaying update rule instead.

Run three arms, identical data, identical `r`, ≥ 5 seeds:

| arm | `A`,`B` | `g` | purpose |
|---|---|---|---|
| **A — replication** | frozen AoA-trained | fitted post hoc | reproduce X4b (expect ≈ 0.74 / 0.90) |
| **B — better dictionary** | frozen **optimised** (R1) | fitted post hoc | isolates conditioning |
| **C — joint** | **trained with `g`** | trained jointly | isolates the training gap |

Targets are X4's context states `S_t = Σ_j φ(k_j)v_jᵀ`. Sweep `r ∈ {16, 32}`,
`T ∈ {4, 16, 64, 256}`, prompt types as round 1. Report held-out relative
Frobenius error and the log–log slope vs `T` (round 1 found ≈ 0, i.e. no
accumulation — confirm this survives).

The **A → B → C gap is the result**: it decomposes the failure into conditioning
and training-regime components. Report it explicitly as a decomposition, not
three separate numbers.

If arm C still fails, immediately test one variant before concluding: a **gated**
update `m_{t+1} = λ ⊙ m_t + g(z_t)` with learned `λ`. Report whether gating
rescues it — that is a small design change with large consequences for v3.

---

## R3 — Real activations ★ the only route to a model-level claim

**Falsifier.** If real-activation `M₉₀/r²` sits above ~50 % across layers, the
compression premise fails on real data and v3 must drop all language-model-scale
claims and stand purely on the PoC.

The notebook `colab_X4_X4b_real_activations.ipynb` exists but never ran. Get
`transformers` working — `pip install transformers torch` locally, or run the
notebook on Colab and commit the outputs back.

1. Extract real key/value activations from a small pretrained transformer
   (GPT-2 small, Pythia-160M, or Hymba if loadable). Use a real corpus, not
   random tokens.
2. Re-run X4 on them: PCA spectrum, effective rank, `M₉₀/M₉₅/M₉₉`, and the
   Kronecker check. **Report per layer and per head group — do not average.**
3. Re-run R2 arm C on real activations.
4. Compare against round 1's synthetic ensembles on one axis, so the reader can
   see which synthetic case real data resembles. Round 1 found the correlated
   ensemble gives 36 % → 24 % → 15 % of `r²` as `r` goes 16 → 32 → 64; state
   whether real data follows that trend and **whether the improvement with `r`
   continues**, since that extrapolation is what any scaling claim rests on.

---

## R4 — Audit the X5 baseline, then test the inductive-bias claim

Round 1 shows the factored optical model at **0.998** beating the unconstrained
full-state baseline at **0.930**. That is surprising and, if real, is a better
story than "we lose a little to compression". It is also exactly what an
under-trained baseline looks like.

1. **Audit first.** Tune the `full` baseline properly — same budget, learning-rate
   sweep, early stopping on a validation split, ≥ 5 seeds. Report its best
   achievable accuracy with CI.
2. Only if the gap survives the audit, investigate it: is the factorisation
   acting as a regulariser? Test by sweeping training-set size and seeing whether
   the gap widens in the low-data regime.
3. Re-report the whole X5 sweep with CIs, and **lead with M = 64** (4×
   compression, 0.998) rather than M = 256 — at `r` = 16, M = 256 is `r²`, i.e.
   no compression at all, and reporting it as the headline understates the result.
4. Add the R1-optimised stack as an extra arm: does better conditioning improve
   the M = 16 point (currently 0.849 optical vs 0.998 digital)?

---

## R5 — Consolidate X2 for the v2 paper

No new simulation. Produce a short `v3_results/X2_for_v2.md` giving exactly the
numbers `main_v2.tex` §11.4 needs to replace its analytic estimate:

- off-diagonal mixing vs fractional bandwidth, per dispersion model, per mask
  family (uncompensated)
- predistortion residual (machine precision) and noise-amplification cost in dB
- the diagonal-only-correction failure, which v2 currently does not distinguish
- the implied statement: v2's Proposition 1 premise is **confirmed and stronger
  than its analytic estimate** (which assumed ~0.37 rad ⇒ ≈ −15 dB, against
  −4.26 dB measured), while its §11.4 predistortion escape is **confirmed exact**

State plainly that this both strengthens and retires the proposition, in
different senses, and give the sentence-level wording v2 should adopt.

---

## Reporting

Update `INDEX.md` with a round-2 section. For each of R1–R4 give:

- the headline number **with CI**
- `falsifier_triggered: true/false`
- which claim tier it supports: **demonstrated / simulated / projected**

Then answer these four directly:

1. **R1** — does an optimised dictionary beat random by ≥ 2× on effective rank,
   and does it fix 8-bit realisation?
2. **R2** — what is the A → B → C decomposition, and does joint training rescue
   the additive writer? If not, does gating?
3. **R3** — on real activations, what is `M₉₀/r²`, and does it keep improving
   with `r`?
4. **R4** — does the factored-beats-full result survive a properly tuned
   baseline?

If any falsifier triggers, say so first and plainly. A clean negative is worth
more to this project than a hedged positive — round 1's willingness to report
that three decisive experiments fired is why its results are usable at all.
