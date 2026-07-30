# Paper — Overleaf package

Upload `main_v2.tex`, `refs.bib` and the `figs/` folder. Compiler: pdfLaTeX.
Bibliography via BibTeX (Overleaf runs it automatically).

`main_v2.tex` builds clean at **36 pages, 11 figures, no undefined references**.
`main.tex` (23 pp.) is retained as the previous draft; v2 does not overwrite it.

## What v2 is

Draft 2 was structured as *"here are two architectures, one is better."* Draft 3
is structured as *"here is a scaling law, here is what escapes it, and here is
what survives either way."* The physics is unchanged; the claims and their status
are not.

Title: **Beat-Frequency-Addressed Attention in Free-Space Wave Hardware: A
Conditional Detector–Time Scaling Law, and What Escapes It**.

### Revision 2 — the main result is now conditional

The previous revision presented Eq. (17) as a lower bound. It is not one. The
error model ε ≈ Φ·Δf/f_c is a *sufficient* design estimate — keeping the span
small keeps the error small — and a lower bound on T requires the converse, that
every larger span *necessarily* produces unacceptable error. That was never
proved. The result is now **Proposition 1** with six named hypotheses, and two of
them fail for constructions the paper exhibits itself:

- **§11.3** — one pair per tile on a shared carrier: no comb, no Fourier
  condition, no cross-frequency error. Escapes by paying D = P detectors. Fixes
  the boundary of the claim rather than leaving it implicit.
- **§11.4** — **per-frequency predistortion**, the serious one. The coefficient
  bank already stores a programmable value per (feed, tone, token, dimension), so
  it can store `C(f)x` instead of `x`. With `A(f)C(f) ≈ M₀` the Gram is identity by
  construction, for **0.8 % of a decode step's arithmetic** and 262 k fixed stored
  numbers. Residual cost is conditioning and noise amplification, not phase.

Also: Φ is replaced by **Φ_eff ≤ Φ**, since global and per-mode phase are removed
by the calibration the receiver needs anyway (§11.2) — only off-diagonal mixing
corrupts the inner product irreducibly. The constant is now `C_geom ≈ 3.2` rather
than a bare 3.17, because the d_k → N_F → Φ chain is geometry-dependent.

## Structure

1. Introduction — the asymmetry; the Amdahl ceiling *computed*; why 28 GHz is the result rather than the setting
2. Related work, with positioning that concedes prior photonic attention
3. Assumptions and scope
4. Reference model and the three structural facts
5. Encoding — isometry, Slepian basis, the generator, **the price of passivity**
6. Scores by interference
7. Addressing pairs — counting bound, repaired frequency plan, erasure proposition, tiling
8. Prefill, decode, and where the cache lives — **now with the cache costed**
9. Value mixing — the ordering obstruction
10. Normalisation
11. **The dispersive addressing bound** ← new section, the paper's main result
12. Two architectures — separated by regime
13. Open problems (10, was 6)
14. Validation programme (V0–V7, reordered by decisiveness, with kill criteria)
15. Conclusion

## The main result

If the encoder is a fixed structure whose phase follows a path length, and if
several pairs share a tile by beat frequency, then keeping the non-calibratable
cross-frequency error below ε caps the comb span, hence the beat spacing, hence
(by Fourier uncertainty) the readout time. With the detector tiling, tile geometry
cancels:

> **D · T ≳ C_geom · P √d_k / (ε f_c)**,  C_geom ≈ 3.2

`P` = number of pair scores required. Conditional on six named hypotheses, not a
universal bound.

Within the class it separates the regimes rather than condemning both:

| Regime | P | D·T floor | Binds? |
|---|---|---|---|
| Prefill | N²/2 | 0.6 tile·s | yes, hard |
| Decode | N | 1.5×10⁻⁴ tile·s | no |

Dispersion penalises the *one-shot parallelism*, not the algorithm. The constant
scales as 1/f_c — but the paper no longer claims "no wavelength is cheap", because
only the addressing side of that trade is quantified. A field-synthesis cost law
versus λ is now open problem 4.

## What changed from draft 2

**Corrections**

- Table 2 split into decode and prefill panels. The old "64× fewer detectors" compared Architecture I's prefill against Architecture II's decode; in decode both need ~128 channels
- Held state now counts **values**: `N(d_k+d_v)` = 1,572,864, so the ratio is **192×**, not 64×
- Fan-out recomputed with *both* sides splitting: **−78.3 dB** prefill (was −57.2), −39.1 dB decode
- §7.3's factor 2.02 now propagates into the span budget, which it did not before
- "Reproduces softmax exactly" → "targets"; the post-softmax value path is unspecified and now says so
- §1.1's "every optical accelerator leaves attention in electronics" contradicted §2's own citations — fixed
- "Conservation law" → "pair-resolved channel-counting bound" throughout, with a note that Architecture II is not bound by it at all

**New quantitative material**

- The dispersive bound (§11) with figure `fig11_dispersive_bound.pdf`
- Amdahl ceiling table: global attention is 45.3 % of KV traffic at N=8192, so a *perfect* device caps end-to-end gain at **1.83×**
- Cache implementation costing (**recomputed in rev. 2 on a single decode basis** — the previous figures compared prefill hardware against a decode baseline, and the T used was inconsistent with the stated δ). Corrected: waveform replay **1.4×** the 315 GB/s baseline, not 35× — break-even, so it relocates the read without removing it; NCO bank ~10³× in arithmetic; analogue tone bank the only one that discharges the claim, at 1.57×10⁶ cells/head group. Ratios are invariant in δ
- Footprint table: 140–1400 m² prefill, 2–22 m² decode
- Cross-frequency Gram matrix `G_ij` introduced as the object Eq. (8) actually assumes to be `I`

**Scoping additions**

- Remark: Architecture II is specified more weakly than Architecture I, and the comparison is asymmetric in I's disfavour
- Every V-experiment carries an explicit kill criterion, including two that would retire the paper's own main result (V0, V0b)
- Footprint table relabelled as *one representative geometry*, not a lower bound; the near-field claim was too strong and is now attributed to coupling/reactive fields rather than to the mode analysis failing
- Figure captions synced: Fig. 1 is the score-generation path, not the full pipeline; Fig. 7 says "targets", not "reproduces"
- True-time-delay ambiguity fixed — TTD gives φ ∝ f, the very scaling identified as the problem; the requirement is properly stated on the realised operator A(f)
- ε sensitivity table added (0.01–0.25 rad, ±5×); tables labelled sensitivity studies
- ~20 % of the defensive register cut ("we state this plainly", "the honest form", "not pedantry" …)

## Before submission

- `\TODO{}` markers: affiliation, acknowledgements
- `refs.bib` has `{Anonymous}` author fields on ~6 entries — **fill these**; two are load-bearing (`nonlinear2025` supports the whole 28 GHz platform argument)
- ε = 0.05 rad is an assumed score-fidelity budget and sets every number in §11. Replace with a measured value from V0
- Five `[Results to be inserted]` boxes await the V programme
- Figures are 3–5 MB each (main_v2.pdf is ~37 MB). Downsample before journal submission if size limits apply
