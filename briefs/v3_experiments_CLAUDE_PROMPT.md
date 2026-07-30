# Claude Code prompt — v3 numerical programme (MATLAB, existing D2NN engine)

> Paste everything below the line into Claude Code, with the `Indoor Experiment`
> repo open as the working directory.

---

## Context

I have two repos mounted:

- **`Indoor Experiment/`** — a validated 28 GHz free-space D2NN simulation engine
  (MATLAB + a differentiable PyTorch twin). This is the physics engine. **Do not
  rewrite it.** Reuse it.
- **`D2NN LLM/paper/`** — a paper in LaTeX. `main_v2.tex` is a published-ready
  draft arguing that *pair-resolved* optical attention obeys a detector–time
  scaling law and is expensive. I am now writing **v3**, which proposes a
  different method for the same goal and must be carried by **real numerics, not
  placeholders**.

**v3's architecture.** Instead of resolving every query–key pair optically, each
token state `z ∈ R^r` passes through a fixed diffractive stack `B`, is gated by a
single *configurable* plane holding a context state `m`, then passes through a
fixed stack `A`:

```
Δz_t = A [ m_t ⊙ (B z_t) ],      m_{t+1} = m_t + g(z_t)
```

`A`, `B` are fixed (trained weights, permanent masks). `m` is the only
prompt-dependent quantity. Crucially **tokens never interfere with each other** —
the only multiplication is a mask — so the whole apparatus is a standard D2NN
plus one programmable plane.

### Two framing constraints — read before designing anything

**(1) `diag(m)` is diagonal in the PIXEL basis, not in a modal basis.** A physical
programmable plane does `E_out(x,y) = m(x,y) E_in(x,y)`. It is *not* automatically
diagonal in an abstract mode basis. So the real chain is

```
z ∈ C^r  --B-->  field sampled at M_cell programmable cells  --m(x,y)⊙-->  --A-->  Δz ∈ C^r
```

with `M_cell` set by hardware (up to 32×32 = 1024 cells on this aperture). The
consequence is important: the rank-one dictionary atoms are **not free
parameters**. They are `a_p = A e_p` and `b_pᵀ = e_pᵀ B`, fixed by the optics, and
learnable only *through* the fixed masks in `A` and `B`. Any experiment that
treats `m` as a free modal gate is testing something unfabricable. Wherever `M`
appears below it means "number of independently addressable programmable cells",
and if `M < M_cell` you must state the physical grouping (superpixels, grouped
meta-atoms, selected active cells, or a constrained parameterisation of `m(x,y)`).

**(2) θ-routing is out of scope.** The wider architecture notes propose oblique
injection for layer-selective entry, residual routes and state-write paths. **Do
not implement or test it.** v3 names it as an available degree of freedom and
defers it to future work. Do not add experiments for it, and do not let it
influence the design of X1–X6.

Your job is to run the experiments that decide whether this works, using the
existing engine, and to write results in a form my collaborator can read.

---

## The engine — what exists, and what to reuse

Read `docs/STANDARDS.md` and `docs/PHYSICS_IDEALIZATIONS.md` **first** and obey
them. Key invariants:

| Parameter | Value |
|---|---|
| Centre frequency | 28 GHz |
| Wavelength λ | 10.714 mm |
| Element pitch | λ/2 = 5.357 mm |
| Aperture | 32 × 32 elements = **171.4 mm × 171.4 mm** |
| Phase modulation | continuous [0, 2π] per element |
| Detection | intensity, co-pol channel 1 only |
| Model naming | `D2NN-K{K}L{L_mm}-{Task}` |

Functions you must reuse rather than reimplement:

| Function | Signature | Use |
|---|---|---|
| `room_editor/asm_propagate.m` | `field_out = asm_propagate(field, z_mm, dx_mm, lambda_mm)` | all free-space propagation |
| `room_editor/d2nn_forward.m` | `[intensity, raw_sums] = d2nn_forward(E_in, net)` | K-layer mask stack |
| `room_editor/d2nn_forward_new.m` | `[intensity, detector_out] = d2nn_forward_new(E_in, d2nn)` | Python-trained models, padded-grid path |
| `room_editor/d2nn_detector.m` | `detector_out = d2nn_detector(field, d2nn)` | patch detector w/ footprint + coupling |
| `room_editor/synth_aperture.m` | `E = synth_aperture(channel, room, params)` | only if you need ray-traced inputs |
| `train/physics.py` | `ASM`, `AEDNN`, `PatchDetector`, `aperture_analysis` | differentiable twin for X5 |
| `train/crosscheck_matlab_python.py` | — | MUST pass before/after X5 |

`asm_propagate` defaults are already the STANDARDS values; pass them explicitly
anyway so the scripts are self-documenting.

**Do not invent a new propagation kernel.** If an experiment needs something the
engine cannot do (e.g. a second wavelength), extend by *parameterising* the
existing function, and add a regression test showing the 28 GHz path is unchanged.

---

## Output contract — this part is not optional

Create `../D2NN LLM/paper/v3_results/` and write every result there.

For **every** experiment `Xn`, emit all four:

```
v3_results/Xn_<name>/
    data.csv        # tidy long format: one row per measurement
    summary.json    # scalars, config, provenance (see schema below)
    raw.mat         # full arrays, for MATLAB re-use
    fig_*.pdf       # + fig_*.png at 200 dpi
```

`data.csv` and `summary.json` are read by a collaborator **who cannot open .mat
files**. If a number appears in the paper, it must be in the CSV or the JSON.
Never put a result only in `raw.mat`.

`summary.json` schema:

```json
{
  "experiment": "X2_cross_frequency",
  "git_commit": "<sha of Indoor Experiment HEAD>",
  "matlab_version": "...",
  "timestamp_utc": "...",
  "config": { "lambda_mm": 10.714, "dx_mm": 5.357, "K": 5, "...": "..." },
  "results": { "<scalar name>": <value>, "...": "..." },
  "units": { "<scalar name>": "dB | rad | mm | dimensionless" },
  "runtime_s": 0.0,
  "notes": "anything a reader needs to interpret the numbers"
}
```

Also maintain `v3_results/INDEX.md`: one table, one row per experiment, with the
headline number and a one-line statement of what it decides.

**Reproducibility.** Every script takes a `seed` and records it. Every script is
runnable standalone as `run_X2_cross_frequency()` with no manual setup. Add
`v3_results/run_all.m` that runs everything in order and stops on first failure.

---

## Experiments

**Run order: engine validation → X2 → X4 → X4b → X1 → X3 → X5 → X6.**

Three experiments are decisive and come first. X2 can retire the premise of the
v2 paper. X4 can kill v3's compression claim. X4b can kill it a different way —
by showing the state is compressible but not *writable* by a shared additive
rule. Tell me the moment any of them fires; do not carry on to the rest.

There is no X7. θ-routing is deferred (see framing constraint 2).

### X1 — Finite-aperture mode basis at the paper geometry

**Question.** How many orthonormal spatial modes survive propagation across the
171.4 mm aperture, and what is the eigenvalue spectrum?

Build the propagate-and-truncate operator `T` (propagate distance `z`, truncate
to the 32×32 aperture) using `asm_propagate`. Form `T†T` by applying `T` to each
of the 1024 aperture basis vectors. Eigendecompose.

Sweep `z ∈ {50, 100, 171.4, 250, 400, 800} mm`. For each:

- eigenvalue spectrum `λ_n`, sorted
- usable mode count `#{n : λ_n > 1−ε}` for `ε ∈ {0.01, 0.05, 0.1}`
- Fresnel number `N_F = a²/(λz)` — cross-check against
  `physics.py::aperture_analysis`
- effective rank (participation ratio) `(Σλ)²/Σλ²`

**Report.** Table of mode count vs `z` and vs `N_F`. Fig: eigenvalue spectra, one
curve per `z`. Fig: usable modes vs `N_F`.

**Label the scaling curves carefully — do not conflate 1D and 2D.** Plot as four
clearly distinguished series: (i) the one-axis heuristic `2N_F`, (ii) its naive
2D square `(2N_F)²`, (iii) the empirical usable-mode count from the full 2D
eigenspectrum, (iv) the participation-ratio effective rank. The heuristic is a
per-axis quantity and must not be drawn as though it directly gives the 2D count.

**Why it matters.** v3 assumes `r` orthonormal modes exist. This says what `r`
can actually be, and the answer should *determine* `r` rather than the reverse.
Expect three different values downstream — `r_fab < r_simulation < r_projected` —
and report which `z` and `ε` each corresponds to. Do not assume `r = 128` before
this runs.

---

### X2 — Cross-frequency operator drift and predistortion ★ decisive

**Question.** A *fixed* mask stack is not the same operator at every comb line.
How much does it drift, how much of the drift is calibratable, and does a
per-frequency input correction remove it?

Tokens sit on distinct frequencies `f_i`. Define the realised operator
`A(f) = U(f) M(f)` — propagate the `r` basis modes through the fixed stack at
frequency `f` and collect the resulting detector-plane fields as columns.

1. Build a fixed K-layer stack (K = 5, L = 40 mm; also try K = 3). Run **all
   three mask families** — a trained checkpoint from `checkpoints/`, random-but-
   fixed phase profiles, and flat masks as a control. A trained stack may carry
   larger or more structured phase excursions than a random one, so random masks
   alone will understate the drift.
2. **Include mask dispersion, not just propagation.** Varying the propagation
   wavelength alone is insufficient — the realised operator is `A(f) = U(f) M(f)`
   and the mask term matters. Test three dispersion models separately and report
   them as separate curves:
   - (a) propagation-only drift (`M` frequency-independent) — the optimistic bound
   - (b) propagation + ideal path-delay mask dispersion, `φ(f) = φ(f_c)·f/f_c` —
     the physically standard case
   - (c) propagation + a simulated resonant meta-atom response, if you can
     construct a defensible one; otherwise document why not and stop at (b)
3. For a comb spanning fractional bandwidths `Δf/f_c ∈ {0, 0.1%, 0.3%, 1%, 3%, 6%}`,
   compute `A(f)` at each line under each dispersion model.
4. Form `G(f, g) = A(f)† A(g)` and **decompose it** into
   - global phase `e^{iθ}`
   - per-mode (diagonal) phase
   - singular-value spread
   - off-diagonal mixing ‖Δ‖
   Report each separately, in dB, as a function of `Δf/f_c`. Only the last is
   fundamentally harmful after calibration — the first two are removed by the
   per-pair calibration constant a coherent receiver needs anyway, and the third
   by rescaling at a noise cost. Make that split explicit in the output.
5. **Predistortion.** Solve `C(f) = argmin_C ‖A(f) C − M₀‖_F` for a common
   target `M₀` (take `M₀ = A(f_c)`). Report:
   - residual `‖A(f)C(f) − M₀‖_F / ‖M₀‖_F`
   - condition number of `A(f)` on the target subspace
   - gain spread `max σ / min σ` of `C(f)` (this is the noise-amplification cost)
   - required coefficient dynamic range
   - implied noise amplification in dB, referred to the detector

**Report.** Fig: the four `G` components vs fractional bandwidth, before and
after predistortion. Table: residual and gain spread per bandwidth.

**Why it matters.** This is the single measurement that decides whether
`main_v2.tex`'s Proposition 1 has practical force. If the off-diagonal term is
already below −30 dB at 3% bandwidth, or if predistortion drives the residual
below the noise floor at modest gain, then v2's scaling law is retired as a
practical constraint and v3 inherits a much easier problem. **Tell me the moment
you have this number.**

---

### X3 — The memory block realised in wave optics, in the physical pixel basis

**Question.** The programmable plane multiplies pointwise in `(x,y)`. Given that,
what operators `S(m) = A diag(m) B` are actually *reachable*, and how faithfully
can the hardware hit a requested one?

Re-read framing constraint 1 before starting. The atoms `a_p = A e_p`,
`b_pᵀ = e_pᵀ B` are fixed by the optics; `m` only chooses their mixture.

**X3a — characterise the reachable set.** This is the part that matters most and
it is cheap.

1. Choose `r` from X1 (start `r = 16`, then `r = 32`). `M_cell = 32×32 = 1024`.
2. Build fixed stacks `B` (r modes → field at the programmable plane) and
   `A` (plane → r output modes) with `asm_propagate`, K = 3 each side.
3. Probe: for each cell `p`, set `m = e_p` and measure the realised rank-one
   operator `S_p ∈ C^{r×r}`. This gives the physical dictionary `{S_p}`.
4. Compute the **dictionary Gram** and its spectrum. Report:
   - rank and effective rank of `span{S_p}` — how much of the `r²`-dimensional
     matrix space the hardware can actually reach
   - coherence `max_{p≠q} |⟨S_p, S_q⟩| / (‖S_p‖‖S_q‖)` — highly coherent atoms
     mean the 1024 cells buy far fewer than 1024 independent degrees of freedom
   - how both vary with `A`/`B` mask design: trained vs random vs flat
5. **Cross-reference X4.** Project the context-state subspace found in X4 onto
   `span{S_p}` and report the captured fraction. *This is the single number that
   says whether the architecture works*: the states must be low-dimensional
   **and** lie inside what the optics can reach.

**X3b — fidelity and hardware constraints.** For target operators drawn from the
X4 subspace, solve for the best `m` and measure realisation error under:

- ideal continuous complex `m`
- phase-only (`|m| = 1`)
- amplitude-only (`m ∈ [0,1]` real)
- quantised to `{4, 6, 8}` bits
- write error 1 %, 5 %
- cell-count reduction: `M ∈ {1024, 256, 64, 16}` via superpixel grouping —
  **state the grouping explicitly**, e.g. 2×2 or 4×4 blocks driven in common

Report relative Frobenius error `‖S_realised − S_target‖_F / ‖S_target‖_F`.

**Report.** Fig: reachable-subspace spectrum and coherence vs mask family. Fig:
realisation error vs bit depth, write error and cell count. Table: the captured
fraction from X3a.5.

**Why it matters.** X3a gives the precision and cell-count spec the fabrication
section needs, and the captured-fraction number is where v3 either stands or
falls. A modal gate that is not diagonal in pixels is not buildable, so do not
report one.

---

### X4 — Effective rank of the context state ★ decisive

**Question.** `S = A diag(m) B` spans a fixed `M`-dimensional subspace of the
`r × r` matrix space. Is the *real* context state low-rank enough to live there?

This one is pure linear algebra — no wave optics — but it decides v3's central
parameter.

1. Generate an ensemble of context states `S = Σ_j φ(k_j) v_jᵀ` for many random
   prompts. Use (a) i.i.d. Gaussian `k, v`; (b) correlated `k, v` drawn with
   prescribed covariance spectra; (c) if you can get them, real key/value
   activations from any small pretrained transformer.
2. PCA on `vec(S)`. Plot the spectrum. Report effective rank.
3. **Test the analytic prediction:** if `φ(k)` and `v` are independent with
   covariances `Σ_φ`, `Σ_v`, then `Cov(vec S) = Σ_v ⊗ Σ_φ`, so the eigenvalues
   should be the **outer product** of the two marginal spectra and the effective
   rank should be `ρ_φ · ρ_v` (product of participation ratios). Verify this
   numerically and report the agreement. Then check how it degrades when `k` and
   `v` are correlated (which they are in a real model, since both derive from the
   same token).
4. Report `M_90`, `M_95`, `M_99` — components needed for 90 / 95 / 99 % of the
   context-state variance.

**Real activations are required for any model-level claim.** Synthetic Gaussian
and correlated draws validate the machinery, but the architectural conclusion
must rest on real key/value activations from a pretrained transformer. Use the
smallest convenient one (GPT-2 small, Pythia-160M, or a Hymba checkpoint if you
can load it). Report per layer and per head group; do not average them away.

**Report.** Fig: PCA spectrum with the Kronecker prediction overlaid, synthetic
vs real. Table: `M_90/95/99` vs `r`, per layer.

**Why it matters.** If the required `M` approaches `r²`, the factorisation buys
nothing and the architecture collapses to storing a full matrix — kill criterion.
If `M ≈ ρ_φ ρ_v ≪ r²`, v3's compression claim is grounded before any hardware
argument. Pass the resulting subspace to X3a.5.

---

### X4b — Is the state *writable* by a shared additive rule? ★ decisive

**Question.** X4 asks whether context states are low-dimensional. That is
necessary but **not sufficient**. The architecture also requires

```
m_t = Σ_j g(z_j)
```

— a single shared, additive, per-token writer. A subspace can be perfectly
low-rank and still not reachable this way, in which case the architecture fails
for a reason X4 cannot see.

1. Fit a shared writer `g` (start linear, then a small MLP) on training prompts.
2. On **held-out** prompts, form `m̂_t = Σ_j g(z_j)` and
   `Ŝ_t = A diag(m̂_t) B`.
3. Measure `‖S_t − Ŝ_t‖_F / ‖S_t‖_F`.

Sweep across context length, layer, head group, prompt type, and both synthetic
and real activations. Report whether the error grows with context length — if it
does, the additive rule is accumulating error and the architecture needs a decay
or gating term, which is a design change worth knowing about early.

**Report.** Fig: reconstruction error vs context length, one curve per layer.
Table: held-out error for linear vs MLP writer.

**Why it matters.** This is the difference between "the state is compressible"
and "our hardware can produce it". Only the second justifies the architecture.

---

### X5 — Proof-of-concept training: optical associative recall

**Question.** Does a network built on this block actually learn prompt-conditioned
retrieval, with the physics in the loop?

**Task.** Present `K` key–value pairs, then a query; output the matching value.
Use `K = 8` keys and `V = 8` values so a fixed classifier is capped at 12.5 % and
there are 8⁸ ≈ 1.7 × 10⁷ distinct prompt assignments — memorisation is
impossible. Draw a fresh random assignment every episode.

**Model.** Encode tokens into `r` spatial modes; `m_prompt = Σ_j g(k_j, v_j)`
written to the configurable plane; query passes `A[m ⊙ (Bq)]`; a small fixed
optical MLP maps the retrieved latent to output classes.

**Implementation.** Train in PyTorch reusing `train/physics.py` (`ASM`, `AEDNN`,
`PatchDetector`) so the forward model is the *same physics* as the MATLAB path.
Follow the conventions in `train/train_loc.py`. Run
`train/crosscheck_matlab_python.py` before and after and record the parity error
in `summary.json` — if MATLAB and PyTorch disagree, the result is void.

**Baselines — all four, this is what makes the result meaningful:**
1. fixed classifier with no context state (should sit at ~12.5 %)
2. unconstrained linear attention with a full `r × r` state, same `r`
3. the factored `A diag(m) B` model, swept over `M`
4. a **digital** low-rank model with the same number of context coefficients as
   (3) — this isolates what the optics costs from what the factorisation costs

Train under the programmable-plane constraints from X3b, not in the ideal limit.

**Report.**
- accuracy vs `M`, vs bit depth, vs write error
- accuracy on **held-out prompt assignments** never seen in training
- a **paired test**: same query, two different prompts, two different correct
  answers — report the joint success rate, which is the headline claim
- confusion matrix **over the 8 value classes** (not over prompt assignments —
  there are 8⁸ of those and such a matrix is meaningless)

The headline claim to test:

> same query + different configured prompt → different, correct output.

Keep it small: `r = 16`, `M ∈ {16, 32, 64, 128}`, K = 3 layers. This is a PoC,
not a language model. It should train in minutes on CPU.

---

### X6 — Resource accounting

Straight bookkeeping, no simulation, using parameters established by X1–X5. For
`r = 16, 32, 64` and the `M` chosen by X4/X3a.

**State and write path**
- configurable-plane state size (numbers, bytes); physical cell count after
  I/Q, precision and grouping from X3b
- write bandwidth per token; full-prompt write latency; one-token update latency
- write energy; state retention, refresh rate, drift tolerance, temperature
  sensitivity

**Optical path**
- fixed-mask element count; aperture area; propagation distance; total volume
- insertion loss; route splitting loss

**Electronic path — likely the dominant term**
- source and (if retained) comb generation
- DAC and ADC requirements
- detector count and readout
- **O/E/O conversions per token per block, and the total for a 12–16 block
  model** — v3 must state this number prominently rather than in a caveat
- calibration overhead, including the per-frequency predistortion of X2 if used

**Comparison set — all five**
1. exact-attention KV traffic
2. full linear-attention state
3. factored digital state
4. factored optical state
5. a digital baseline at the *same* `r` and `M`

**Report.** One table. Say plainly where the optical path loses — a section that
only reports wins will not be believed.

---

### X6b — Is frequency multiplexing still needed?

A short analysis section, not a simulation. v3 inherited the frequency comb from
v2, where it existed to address `N²` token *pairs*. In v3 tokens do not interfere
and the configurable plane supplies the multiplication, so during
one-token-at-a-time decode **a single carrier may be sufficient**.

State exactly where frequency is still doing work, if anywhere:
- simultaneous prompt loading (many tokens at once)
- multi-token parallel processing during prefill
- token identity where tokens must coexist in the aperture
- multiplexed model channels or head groups
- experimental convenience only

Then give the per-regime verdict: how many carriers does decode need, and how
many does prefill need? **Do not retain the comb merely because v2 had one.** If
one carrier suffices in decode, say so — it removes the entire cross-frequency
problem of X2 from the decode path and that is a result worth stating.

---

## Ground rules

- **No fabricated numbers.** If an experiment does not run, write
  `"status": "not_run"` in the JSON and say why. Never fill a gap with a
  plausible value.
- **Every claim traceable.** Each number in `INDEX.md` cites the script and the
  CSV column that produced it.
- **Sanity-check against the engine's own validation.** Run
  `room_editor/validation/validate_engine.m` first and record that it passes.
- **Commit per experiment**, message `v3: X<n> <name> — <headline result>`.
- Keep scripts under `experiments/v3_optical_attention/`, one file per
  experiment, named `run_X<n>_<name>.m`.

## Report back

When done, give me a summary keyed to the four decision points:

1. **X2** — does cross-frequency drift bind under *mask* dispersion, not just
   propagation, and does predistortion remove it at modest gain?
2. **X4** — what `M` is required, and is it `≪ r²`? Does the Kronecker
   prediction hold on real activations?
3. **X4b** — is the state reachable by a shared additive writer on held-out
   prompts, and does the error grow with context length?
4. **X3a.5** — what fraction of the X4 subspace lies inside the reachable set
   `span{S_p}` of the physical pixel-basis dictionary?

Then state which of the three claim tiers each result supports:

- **demonstrated** (ran in simulation with the validated engine)
- **simulated** (ran, but under idealisations you should list)
- **projected** (extrapolated — say so explicitly)

plus anything that surprised you or that contradicts the assumptions above. If an
assumption in this prompt turns out to be wrong, say so directly rather than
working around it.
