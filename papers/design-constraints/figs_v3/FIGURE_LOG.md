# v3 figure log

Regenerated 2026-07-30 from `v3_results/` by
`Indoor Experiment/experiments/v3_figures/run_all_figures.m`.
**No simulation was run.** 12 figures, 64 s total.

House style is enforced by one shared helper, `figstyle.m`: single column
3.4 in / double column 7.0 in, never taller than 4.2 in; serif throughout at
8 pt labels / 7 pt ticks / 8 pt legend / 9 pt panel letters; figures created at
final physical size and never scaled on export; ticks inward on four sides;
no gridlines; no legend boxes; vector PDF + 300 dpi PNG.

Colour is never the only channel — every series carries a distinct line style
and marker as well, so all figures survive greyscale.

---

## Per-figure record

| file | source | shows | passes | what was fixed |
|---|---|---|---|---|
| `fig03_mode_spectra` | `X1_mode_basis/data_spectra.csv`, `data.csv` | (a) eigenvalue spectra of `TᴴT` per z; (b) usable modes vs `N_F`, four series | 2 | panel letters were clipped by `tiledlayout` padding → replaced with explicit `axgrid` margins; `M_cell` label collided with the legend → legend moved to SE, label to the right edge |
| `fig04_drift_components` | `X2_cross_frequency/data.csv` | 4 Gram components vs bandwidth, panel per dispersion model, line style per mask family | 3 | legends sat on the data (12 curves/panel leaves no free interior) → moved to a strip below; explanatory annotation wrapped and collided → widened; −30 dB label sat where four curves cross → moved into the caption strip |
| `fig05_predistortion` | `X2_cross_frequency/data.csv` | (a) full vs diagonal `C` residual; (b) noise amplification and gain spread | 3 | `figstyle` crashed on `yyaxis` (`ax.YAxis` is a 2-element array) → use `set()`; both in-plot labels lay on the curves → moved into the empty 12-decade band |
| `fig06_phase_masks` **(new)** | `R1_dictionary_design/optimised_masks.mat`, `room_editor/exports/FullD2NN-K3L40-AoA-chamber_fixed-Ap32.mat` | B₁₋₃ and A₁₋₃ masks, trained-AoA vs optimised, + radial spatial spectra | 4 | literal cell indexing is illegal in MATLAB; `\color[rgb]{}` is a **TeX** command and printed as raw source under the latex interpreter → caption now names line styles; colourbar ticks collided with the caption → bottom band re-laid out |
| `fig07_reachable_set` | `R1_dictionary_design/data.csv` | (a) effective rank + CI with `r²` ceilings; (b) coherence; (c) captured fraction vs τ | 4 | invalid marker string; **legend covered the red and ochre curves in (c)** → family legend moved below the panels; `r²=256` label collided with the optimised bars → moved to the left where bars are short; whitespace tightened |
| `fig08_realisation_error` | `R1_dictionary_design/data_X3b.csv` | realisation error vs bit depth per family, r = 16 / 32, 0.5 criterion | 1 | — |
| `fig09_compressibility` | `R3_real_activations/data.csv`, `X4_context_rank/data.csv` + `raw.mat` | (a) `M₉₀/r²`, (b) `M₉₉/r²` vs r, real vs synthetic; (c) PCA spectrum vs Kronecker | 1 | — |
| `fig10_compressibility_per_layer` | `R3_real_activations/data.csv` | `M₉₀/r²`, `M₉₉/r²` per GPT-2 layer with min–max head band | 1 | — |
| `fig11_writer` | `R2_writer_arms/data_aggregate.csv`, `R6_closed_form_writer/data.csv` | (a) learned arms vs closed-form writer, 1e−16…1; (b) `‖m‖/‖S‖` and the precision it destroys | 2 | pandas writes booleans as `True`/`False` text, so `gated` was not logical; threshold label overlapped the markers; `--` printed as two hyphens in a plain-text object → en dash |
| `fig12_poc_accuracy` | `R4_x5_audit/data_aggregate.csv` | accuracy vs M with CIs, all four baselines | 4 | optical M=16 point was completely hidden behind the R1-optimised diamond → nudged + open-faced; long diagonal arrow crossed the data → short tick + label; **two-thirds of the axis was empty** → broken y-axis (working range / chance range) with break marks; the optimised-stack CI was then clipped at the break → upper range extended to 0.72 |
| `fig13_poc_precision` | `X5_assoc_recall/data.csv` | accuracy vs bit depth and vs write error, phase-only | 2 | phase-only was plotted on the **write-error abscissa**, implying a 5.6 % write error that was never run → moved to panel (a) as a horizontal reference, which is where plane-precision constraints belong |
| `fig14_resources` | `X6_resources/data_comparison.csv` | (a) context-state numbers, five variants × r; (b) required vs usable, optical | 3 | `\times` outside math mode is invalid under the latex interpreter; both legends sat on the bars → moved below; category labels shortened for the 30° rotation |

**Most passes:** fig07 and fig12 (4 each), then fig06 (4). fig07 and fig12 were
both re-done after a review pass flagged them: fig07's legend covered two
curves, and fig12 wasted most of its height on an empty band.

---

## Data gaps and things deliberately not plotted

- **`R6_closed_form_writer` was already in `v3_results/` and is not part of the
  round-2 runs I executed.** It is used by `fig11` as the brief specifies. Its
  `VERDICT.md` withdraws R2's "structural" conclusion — a closed-form additive
  writer `g(z) = D⁺vec(φ(k)vᵀ)` reconstructs to 1e−15…1e−12. `fig11` is
  composed to make the learned-vs-closed-form contrast, not the arm-to-arm
  contrast, the thing the eye lands on.
- **`fig13` has no error bars, and that is the data.** X5 ran one seed per
  precision configuration and round 2 never repeated that sweep (R4 re-ran the
  M sweep with 5 seeds, not the bit-depth/write-error sweep). Drawing a CI
  would be inventing one; the single-seed status is stated on the figure.
- **`flat` is absent from `fig08`.** Only `trained_AoA`, `random` and
  `optimised` were pushed through the X3b suite, so there is no flat row in
  `data_X3b.csv`.
- **Real activations exist only at r = 16 and 32** (`fig09`). The synthetic
  ensembles run to r = 64. Two points are a direction, not a trend, and no
  curve is extended past the measured range.
- **The Kronecker overlay in `fig09(c)` is synthetic-only.** `R3` stored
  `M₉₀/₉₅/₉₉` and effective ranks but not the eigenvalue spectra, so the
  measured-vs-predicted overlay cannot be drawn for real GPT-2 data. Panel (c)
  is labelled "synthetic, r = 32" for that reason.
- **X6 insertion loss is not plotted anywhere** — the simulation is lossless by
  construction (`PHYSICS_IDEALIZATIONS.md` §2), so the quantity was never
  measured. `fig14`'s caption carries the O/E/O count instead, which was.

## Round-1 values superseded by round 2 (round-2 values are plotted)

- **X3b 8-bit realisation error, trained-AoA, r = 32: 53.1 → 1.19.** Round 1
  used MATLAB `D \ T` on an ill-conditioned dictionary; R1 re-measures with a
  rank-truncated pseudo-inverse. `fig08` plots the R1 value.
- **X5 `full` baseline: 0.930 → 0.979.** Round 1's was under-trained; R4 tuned
  it (LR sweep, early stopping, 5 seeds). `fig12` plots the R4 value **and**
  draws its CI as a band, because that CI overlaps the optical model's — the
  "factored beats full" claim did not survive the audit and the figure must not
  re-assert it.

## Figures I would still flag

- **`fig04` is dense** — 12 curves per panel, which is what the brief asks for
  (4 components × 3 mask families). It is legible at double-column width but is
  at the limit; if space allows, splitting the singular-value-spread component
  into its own panel would help, since it is the only one on a different scale.
- **`fig12`'s lower axis carries only two flat lines.** That is honest — nothing
  else is near chance — but it is a lot of panel for two numbers. An inset
  would be an alternative.
- **`fig06`'s mask tiles are 0.52 in square.** They read as texture rather than
  as individually resolvable 32×32 elements. That is the correct trade at
  single-column width with six rows; a full-page version would resolve them.
