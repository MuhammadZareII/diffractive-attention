# Handoff — optical attention project

**Written:** 2026-07-30. **For:** continuing this work in a fresh session.
Read this file first, then `v3_results/INDEX.md`.

---

## 1. What this project is

Two companion papers on hosting transformer attention in free-space diffractive
hardware at 28 GHz. They take opposite routes to the same problem and each is
stronger with the other cited.

| | file | status |
|---|---|---|
| **v2** | `main_v2.tex` → `main_v2.pdf` | 36 pp, builds clean. A **boundary result**: pair-resolved attention obeys a conditional detector–time scaling law. |
| **v3** | `main_v3.tex` → `main_v3.pdf` | 20 pp, builds clean, 20 figures placed. A **design-constraints result**: the state-form alternative, with the finding that *conditioning, not capacity, is the binding constraint*. |

`main.tex` is the original draft 2 (23 pp), kept for reference. Do not edit it.

**The two theses in one line each:**

- **v2** — Under an uncompensated encoder, `D·T ≳ C_geom·P·√d_k/(ε·f_c)`, where `P`
  is the pair count. Prefill (`P = N²/2`) is unaffordable at every operating
  point; decode (`P = N`) is not. Stated as **Proposition 1, conditional**, with
  two named escapes: a one-pair-per-tile spatial construction, and per-frequency
  predistortion.
- **v3** — Capacity is never the problem (239 modes available vs 16–32 needed;
  reachable set spans all of ℂ^{r×r}; real GPT-2 states have effective rank 14–21;
  the additive writer exists in closed form, exact to 1e−15). The architecture
  fails at `r = 32` purely from coefficient amplification `‖m‖/‖S‖ ≈ 1e5`.

---

## 2. The one experiment that matters most

**Closed-form writer evaluated on the R1 conditioning-optimised dictionary at
`r = 32`.** Everything about v3's scaling story turns on it.

Why it is not done: `R1_dictionary_design/optimised_masks.mat` stores *phase
profiles* `theta_A_r{16,32}`, `theta_B_r{16,32}`, each `(3,32,32)` — not the
`A`/`B` operators. Reproducing the operators needs the ASM pipeline re-run with
X1's mode basis.

**What to do:** export `A_r16_optimised`, `B_r16_optimised`, `A_r32_optimised`,
`B_r32_optimised` into `X3_memory_block/AB_export.mat` (same format as the
existing `A_r32` etc.), then run:

```
python3 v3_results/R6_closed_form_writer/run_R6.py
```

It already handles multiple dictionary families; add `optimised` to the family
loop. ~20 s, pure NumPy/SciPy.

**How to read the result:**

- If `‖m‖/‖S‖` at r = 32 drops toward the r = 16 range (~150), the architecture
  scales, 8-bit becomes usable at r = 32, and v3's conclusion strengthens a lot.
- If it stays near 1e5, conditioning optimisation helps the dictionary but does
  not rescue writability, and v3's scope stays honestly at r = 16.

Either outcome is publishable. §5.3 and §9 item 1 of `main_v3.tex` are written to
be updated with whichever it is.

---

## 3. Everything else outstanding, by priority

### Blocking submission (v3)

1. **Optimised r = 32 writer** — §2 above.
2. **Three-way end-to-end mask comparison** — task-trained vs conditioning-only
   vs jointly optimised, on the recall task. Currently the design rule rests on
   dictionary metrics alone; the one end-to-end datapoint (optimised stack at
   M = 16: 0.854 vs 0.849) is inside the noise. §9 item 4 says so explicitly.
   **Expected result: joint optimisation wins.** Until run, the paper deliberately
   stops short of "design for conditioning instead of the task".
3. ~~**Bit-depth convention**~~ — **CLOSED, round 4.** Pinned in
   `quantisers.py`, which defines four conventions and records allocation,
   scale, full-scale reference and signedness in every `summary.json`. This was
   listed as cosmetic; it is not. Gate D measured that the convention decides
   *what the design rule optimises*:
   * per-prompt rescaled, and fixed-range **sized to the dictionary** —
     `kappa_F = ||D||_F * ||D^+||_F` governs (held-out log-MSE 0.004 vs 0.76 for
     the scale-dependent alternative). These are the *same* design problem;
     sizing a rail to the ensemble cancels gain just as a per-prompt gain does.
   * fixed-range at an **absolute** rail — the failure is *clipping*, not
     coarser quantisation (up to 99.99 % of DAC words saturate, and error stops
     improving with bit depth: α_bits = 0.20 against 1.01 elsewhere). It enters
     as a **constraint** max|m| ≤ rail, not as a cost.
   Also measured: err ∝ 2^−b to within 1.3 % for all three dictionary-referenced
   conventions, so bit depth itself behaves as assumed.
4. ~~**The 6×10³ amplification figure**~~ — **CLOSED, round 3, dropped.** R6
   showed the target distribution does not explain it (155–172 ×10³ at r = 32
   under every distribution tested) and round 3's Finding 1 accounted for the
   discrepancy by other means. No definition reproducing 6×10³ was ever
   recovered, so it is dropped rather than re-derived. Do not re-introduce it.

### Blocking submission (v2)

5. **`refs.bib` has 7 `{Anonymous}` author fields.** Two are load-bearing:
   `nonlinear2025` carries the whole "28 GHz is a demonstrated platform"
   argument. Fill these.
6. **ε = 0.05 rad** is an assumed score-fidelity budget that sets every number in
   v2 §11. Replace with a measured value, or keep as a sensitivity study (the
   table is already there).
7. **Feed v3's R5 numbers back into v2 §11.4.** `v3_results/X2_for_v2.md` has the
   exact wording. Headlines: uncompensated off-diagonal mixing −4.26 dB at 3 %
   BW (v2's analytic estimate was optimistic); predistortion residual at machine
   precision (2.9e−16…4.4e−15) at 1.66 dB noise cost; **diagonal-only correction
   fails** (residual to 0.98) — a distinction v2 does not currently draw, which
   makes the r²-per-line coefficient cost non-optional. R5 also notes it could
   not find the "≈0.37 rad ⇒ −15 dB" estimate it was asked to compare against.

### Both papers

8. **Affiliation, acknowledgements, repository link** — `\TODO{}` markers.
9. **V2 figure (`V2_memory_block.pdf`) is 7.16 × 1.74 in** — very wide and short,
   so it renders small at text width. Candidate for redrawing taller.
10. **`V7_theta_routing_outlook.pdf` exists but is deliberately NOT placed.**
    Decision on record: θ-routing is named and deferred; a figure would imply it
    is part of the work. Add only if an X7-style experiment is ever run.

---

## 4. Things that were corrected mid-project — do not re-introduce

These were all found and fixed. If a number resurfaces from an old note, check
here first.

| claim | status | why |
|---|---|---|
| X3b 8-bit realisation error **53.1 (5307 %)** | **withdrawn → 1.19** | round 1 used MATLAB `D \ T` on an ill-conditioned dictionary; R1 re-measured with a rank-truncated pseudo-inverse. Inflated ~45×. |
| "Factored **beats** full-state (0.998 vs 0.930)" | **withdrawn** | 0.930 was an under-trained baseline; tuned it reaches 0.979, Welch p = 0.194. A learning-rate artefact (at lr = 1e−3 the same baseline scores 0.560). |
| "The additive writer fails **structurally**" | **withdrawn** | R6 showed `g(z) = D⁺vec(φ(k)vᵀ)` is exactly additive and exact to 1e−15 on the real dictionaries. R2 measured an MLP *learnability* failure, 11–14 orders of magnitude away from what exists. |
| Amplification discrepancy "explained by target distribution" | **wrong** | R6 tested it directly: 155–172 ×10³ at r = 32 across every distribution. Not the explanation. |
| Engine gate "22/23, C2 fails, stale imaging LUT" | **wrong diagnosis → now 23/23** | the stored LUT was correct; C2's own analytic reference was not. Fixing it moved per-pixel phase error 3.05 → 0.007–0.30 rad against an unchanged 0.50 threshold. |
| v2: `D·T` as a **lower bound** | **restated as conditional** | the error model is a *sufficient* design estimate, not a necessary inequality. Now Proposition 1 with six named hypotheses, two of which fail for constructions the paper itself exhibits. |
| v2: "no wavelength is cheap" | **softened** | only the addressing side is quantified; no field-synthesis cost law vs λ exists, so the crossover cannot be located. |
| v3 cache: "waveform replay 35× worse" | **corrected → 1.4×** | round 1 compared prefill hardware against a decode baseline with an inconsistent T. On one decode basis it is ~break-even — which still fails the claim, but for a different reason. |

---

## 5. Where things live

```
D2NN LLM/paper/
  main_v2.tex / .pdf          boundary paper (36 pp)
  main_v3.tex / .pdf          design-constraints paper (20 pp)
  main.tex / main.pdf         draft 2, reference only
  refs.bib                    40 entries, 7 need real authors
  figs/                       v2 figures (fig1–11)
  figs_v3/                    v3 figures + FIGURE_LOG.md + README.md
  v3_results/                 all experiment output — START HERE
      INDEX.md                every number → script → CSV column
      X1..X6b, R1..R4, R6/    per-experiment data.csv + summary.json + raw.mat
      X2_for_v2.md            R5: the numbers v2 §11.4 needs
      R6_closed_form_writer/  VERDICT.md — the writer correction
  v3_prompts/                 the Claude Code briefs used to produce all of it
  HANDOFF.md                  this file

Indoor Experiment/            the validated 28 GHz D2NN engine (separate repo)
  docs/STANDARDS.md           binding spec: 28 GHz, 32×32, λ/2, 171.4 mm
  room_editor/asm_propagate.m, d2nn_forward.m, d2nn_detector.m
  train/physics.py            differentiable PyTorch twin
  train/crosscheck_matlab_python.py   parity check (2.9e−6)
```

**Engine invariants** (from `STANDARDS.md`, obey these): 28 GHz, λ = 10.714 mm,
pitch λ/2 = 5.357 mm, 32×32 elements = 171.4 mm aperture, phase-only continuous
[0,2π], intensity detection co-pol only. Model naming `D2NN-K{K}L{L}-{Task}`.

---

## 6. Working conventions that were established

- **Output contract for experiments:** every experiment writes `data.csv` +
  `summary.json` + `raw.mat` + figures. *Anything quoted in a paper must be in
  the CSV or JSON* — `.mat` alone is not readable in the analysis sandbox
  without scipy.
- **Pre-registered falsifiers.** Each round-2 experiment recorded what would
  count against it *before* running, then whether it triggered. Keep this.
- **≥5 seeds and 95 % CIs** for anything stochastic. Round-1 experiments are
  single runs and are marked as such.
- **No fabricated numbers.** `"status": "not_run"` with a reason, never a
  plausible fill. This was honoured throughout.
- **Superseded values are recorded, not overwritten** — see §4 and `INDEX.md`.
- Statistics on bounded quantities use **logit intervals**, not t-intervals (a
  t-interval on accuracy exceeded 1.0 in an earlier pass). Comparisons use a
  test, not interval overlap.

---

## 7. Strategic decisions on record

- **Keep v2 and v3 separate.** An earlier plan folded v2 into v3 as "Part I —
  motivation". That wastes a 36-page result as throat-clearing. Two papers that
  cite each other are worth more.
- **v3 claims feasibility and a precision spec — not advantage.** At M = 64 the
  optical model scores 0.9985 and the digital equivalent ~0.9996. Optics matches,
  does not beat. With 28 O/E/O conversions per token for a 14-block model and a
  writer costing 1.06e6 MAC/token at r = 32, the energy story is probably
  unfavourable. Do not let an advantage claim creep back in.
- **v3's real contribution is the design rule**, not the architecture (which is
  FiLM in a learned basis, with prior art in 1980s volume-holographic
  associative memory — both cited). The rule: *conditioning of the reachable
  operator set is a first-class design objective for any reconfigurable
  diffractive processor.* That generalises beyond attention.
- **`r = 128` was abandoned.** From `d_model = 1600` that is a ~10 M-parameter
  model, not a compressed 1.5 B one. Any Hymba comparison must control for width:
  compare optically-constrained vs unconstrained models *at the same r*.
- **Venue realism:** simulation-only is acceptable given the 23/23 engine and
  MATLAB↔PyTorch parity. Optics Express / APL Photonics / Nanophotonics is the
  right tier. Not a Nature-family paper — no fabrication, no demonstrated
  advantage.

---

## 8. Suggested opening message for the next session

> Continuing the optical attention project. Read
> `D2NN LLM/paper/HANDOFF.md` first, then `v3_results/INDEX.md`.
> Both papers build clean. The decisive open item is §2 of the handoff — the
> closed-form writer on the conditioning-optimised r = 32 dictionary. [Then say
> what you want to do.]
