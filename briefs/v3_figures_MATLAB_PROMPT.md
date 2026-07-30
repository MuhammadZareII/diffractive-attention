# Claude Code prompt — regenerate all v3 figures to publication quality (MATLAB)

> Paste below the line into Claude Code. Working dir: `Indoor Experiment/`.
> Data is already in `../D2NN LLM/paper/v3_results/`. **No new simulation.**

---

## Task

Regenerate **every figure** for the v3 preprint from the data already in
`../D2NN LLM/paper/v3_results/`, in MATLAB, to publication standard. Write them
to `../D2NN LLM/paper/figs_v3/`. The paper (`main_v3.tex`) already
`\includegraphics` these exact filenames, so **filenames are a contract** — use
them verbatim.

The existing `fig_*.pdf` in the results directories were quick diagnostics. Some
are not publishable. Treat them as data references, not as templates.

## Non-negotiable house style

Apply to every figure via one shared helper `figstyle.m` that you write once and
call everywhere:

- **Size**: single-column 3.4 in wide, double-column 7.0 in wide. Height by
  content, never taller than 4.2 in.
- **Fonts**: serif throughout, 8 pt axis labels, 7 pt ticks, 8 pt legend, 9 pt
  panel letters. **Font size on the page must match the paper body text** — never
  scale a large canvas down; set `figsize` correctly at creation.
- **Colours**, colourblind-safe, consistent across all figures:
  `#B4331F` red (primary/signal), `#2E7D52` green (programmable/state),
  `#2F5D8A` blue (fixed optics), `#8A6A2F` ochre (fourth series),
  greys for reference lines. Never rely on colour alone — pair with line style
  or marker.
- **No chartjunk**: no gridlines unless the reader must read values off the plot,
  no boxes around legends, no drop shadows, no 3-D effects, ticks inward on all
  four sides.
- **Error bars everywhere they exist.** Round-2 data has `ci_lo`/`ci_hi`; use
  them. A mean without its CI is not publishable when the CI was measured.
- **Log axes** where the data spans decades — several of these do.
- Export **both** `.pdf` (vector, for LaTeX) and `.png` at 300 dpi.
- Panel letters `(a)`, `(b)` … top-left, bold, outside the axes.

## Self-check loop — do this for every figure, it is the point of the task

After generating each figure:

1. Rasterise it (`print -dpng -r150`) and **actually look at it** with the Read
   tool.
2. Check against this list:
   - any text clipped, overlapping, or colliding with data?
   - legend covering data points?
   - axis labels present, with units?
   - tick labels legible at final print size (mentally scale to 3.4 in wide)?
   - all series distinguishable in greyscale?
   - CIs visible where they exist?
   - does the figure make its single point without the caption?
3. If **any** check fails, fix and regenerate. Repeat until clean.
4. Record in `figs_v3/FIGURE_LOG.md`: filename, source CSV, what it shows, how
   many regeneration passes it took, and what you fixed.

Do not skip step 1. A figure you have not looked at is not finished.

## Figure list

Source columns are in the CSVs; `INDEX.md` maps every number to its column.

| file | source | content |
|---|---|---|
| `fig03_mode_spectra.pdf` | `X1_mode_basis/data_spectra.csv`, `data.csv` | (a) eigenvalue spectra of the propagate-and-truncate operator, one curve per `z`, log y. (b) usable modes vs Fresnel number with **four clearly distinguished series**: 1-axis heuristic `2N_F`, its 2-D square, empirical usable count, participation ratio. Do not let (b) imply the 1-D heuristic gives the 2-D count. |
| `fig04_drift_components.pdf` | `X2_cross_frequency/data.csv` | Four `G` components (global phase, per-mode phase, singular-value spread, off-diagonal mixing) in dB vs fractional bandwidth. Panel per dispersion model (prop-only / path-delay / resonant); line style per mask family. Mark the −30 dB reference. |
| `fig05_predistortion.pdf` | same | Before/after predistortion. Show that residual is at machine precision (log y, ~1e−16) and that **diagonal-only correction fails** (`predistort_residual_diagC` up to 0.98) — the contrast is the message. Second panel: noise amplification (dB) and gain spread vs bandwidth. |
| `fig06_phase_masks.pdf` | `R1_dictionary_design/optimised_masks.mat`, plus a trained-AoA checkpoint from `checkpoints/` | **NEW — see below.** |
| `fig07_reachable_set.pdf` | `X3_memory_block/data.csv`, `R1_dictionary_design/data.csv` | Dictionary conditioning by mask family (flat / trained-AoA / random / optimised): (a) effective rank with CI, (b) coherence, (c) captured fraction vs τ. Show the r² ceiling as a horizontal reference in (a) — it is why R1's "2× over random" was unreachable at r = 16. |
| `fig08_realisation_error.pdf` | `R1_dictionary_design/data_X3b.csv` | Realisation error vs bit depth, one curve per mask family, log y, `r = 16` and `r = 32` panels. Mark the 0.5 criterion. |
| `fig09_compressibility.pdf` | `R3_real_activations/data.csv`, `X4_context_rank/data.csv` | Real GPT-2 vs synthetic ensembles: `M₉₀/r²` and `M₉₉/r²` vs `r`. Real must be visually distinct from synthetic. Include the PCA spectrum with the Kronecker prediction overlaid as an inset or second panel. |
| `fig10_compressibility_per_layer.pdf` | `R3_real_activations/data.csv` | `M₉₉/r²` per GPT-2 layer, with per-head spread shown (min/max band or box). The dip at layers 2–3 and the wide head spread are both the point. |
| `fig11_writer.pdf` | `R2_writer_arms/data_aggregate.csv`, `R6_closed_form_writer/data.csv` | **The paper's key comparison.** Learned writers (arms A/B/C/gated, with CIs) against the **closed-form** writer, on a log axis spanning 1e−15 to 1. The 11–14 order-of-magnitude gap must be immediately visible. Second panel: coefficient amplification `‖m‖/‖S‖` and the resulting 8-bit / 1 %-write error by `r` and dictionary — this is what actually binds. |
| `fig12_poc_accuracy.pdf` | `R4_x5_audit/data_aggregate.csv`, `X5_assoc_recall/data.csv` | Accuracy vs `M` with CIs: optical, digital, `full`, `none`. Mark chance (0.125) and the `M = r²` point (no compression). **Lead the eye to M = 64**, not M = 256. |
| `fig13_poc_precision.pdf` | `X5_assoc_recall/data.csv` | Accuracy vs bit depth and vs write error, plus the phase-only point. CIs where available. |
| `fig14_resources.pdf` | `X6_resources/data_comparison.csv` | Resource comparison across the five configurations. Grouped bars or parallel coordinates. **Show rows where the optical path loses** — a figure that only shows wins will not be believed. |

## fig06 — phase masks (new figure, no existing version)

This is the one figure with no prior version, and the reader wants to see what
the hardware actually is.

`R1_dictionary_design/optimised_masks.mat` contains `theta_A_r16`, `theta_B_r16`,
`theta_A_r32`, `theta_B_r32`, each `(3, 32, 32)` — three phase planes for `A` and
three for `B`, 32×32 elements at λ/2 = 5.357 mm, i.e. 171.4 mm aperture.

Produce a panel grid:

- **rows**: `B` planes 1–3, then `A` planes 1–3
- **columns**: trained-AoA (from a `checkpoints/` model, for contrast) and
  R1-optimised, at `r = 32`
- **colour**: cyclic colormap for phase (`hsv` is acceptable but `twilight`/
  `phasemap` is better — phase is periodic and a non-cyclic map will invent a
  discontinuity at the 0/2π wrap). Shared colourbar labelled `[0, 2π]`.
- **axes**: physical millimetres, not element indices. Mark the 171.4 mm extent.
- Add a right-hand column of **radially-averaged spatial-frequency spectra** of
  each mask, so the reader can see that the optimised masks carry more
  high-spatial-frequency content than the task-trained ones — that is the visual
  explanation for why their dictionary is better conditioned (coherence
  0.94 → 0.30).

Caption should state that these are the actual masks used, and that the optimised
pair is the one that achieves 8-bit realisation error 0.0048 at `r = 16`.

If the trained-AoA checkpoint's mask layout does not match (different K, different
aperture), say so in `FIGURE_LOG.md` and show the optimised masks alone rather
than forcing a mismatched comparison.

## Ground rules

- **Plot only what is in the CSVs.** If a figure needs a quantity that was never
  measured, say so in `FIGURE_LOG.md` and omit the panel. Do not interpolate,
  smooth, or extend beyond the measured range.
- **No re-running experiments.** If data is missing, report it; do not generate it.
- Keep one `figstyle.m` and one `run_all_figures.m`. Every figure script must be
  independently runnable.
- Where round 1 and round 2 disagree (X3b 8-bit error 53.1 → 1.19; X5 `full`
  0.930 → 0.979), **plot the round-2 value** and note the supersession in the log.

## Report back

`figs_v3/FIGURE_LOG.md` plus a one-paragraph summary: which figures needed the
most regeneration passes, which data gaps you hit, and any figure you think still
is not publication quality and why.
