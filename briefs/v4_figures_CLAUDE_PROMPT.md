# Claude Code prompt — v4 figures (rounds 3–4)

> Paste below the line into Claude Code. Working dir: `Indoor Experiment/`.
> Data is already in `../D2NN LLM/paper/v3_results/`. **No new simulation.**

---

## Task

`main_v4.tex` supersedes `main_v3.tex` and needs **four new figures and two
modified ones**. Write them to `../D2NN LLM/paper/figs_v4/`. Everything else is
inherited unchanged from `figs_v3/` — `main_v4.tex` has both directories on its
`\graphicspath`, so **do not copy or regenerate unchanged figures**.

Filenames below are a contract; `main_v4.tex` already `\includegraphics` them.

House style is unchanged and is already implemented: reuse `figstyle.m` from the
v3 figure programme verbatim (single column 3.4 in / double column 7.0 in, never
taller than 4.2 in; serif 8 pt labels / 7 pt ticks / 8 pt legend / 9 pt panel
letters; created at final physical size, never scaled on export; ticks inward on
four sides; no gridlines; no legend boxes; colour never the only channel; vector
PDF + 300 dpi PNG). Colours: `#B4331F` red, `#2E7D52` green, `#2F5D8A` blue,
`#8A6A2F` ochre, greys for reference lines.

Run the same self-check loop as the v3 programme: render, look at the PNG, fix
collisions and clipping, repeat. Append a per-figure record to
`figs_v4/FIGURE_LOG.md` in the same table format as `figs_v3/FIGURE_LOG.md`,
including what you fixed on each pass.

---

## Data hygiene — read this before plotting anything

Three rows in the round-4 data are **not to be plotted**, and one is not to be
trusted. Getting this wrong would put an artefact in the paper.

1. **`R12_calibrated_objective/data.csv`, family `random`, both ranks — EXCLUDE.**
   It was regenerated with a non-physical normalisation: `D_frob` 31.95 against
   round 3's 0.158, and `throughput_B` **63.95**, which is a fraction of input
   energy and cannot exceed 1. Its apparent `min_q8 = 0.113` at r = 32 would be
   the best writability figure in the programme and is meaningless. The
   `trained_AoA` and `R1_optimised` rows in the same file are loaded from disk
   and match round 3 to every digit — those are fine.
2. **`R12_*` and `R14_*` optimised families — DO NOT plot as results.** Neither
   run retained its masks, and both are reported in `main_v4.tex`
   §\ref{sec:limits} item 2 as mis-specified rather than as results. They may
   appear only in the withdrawn/corrected context of Figure 7 panel (c) if you
   find that useful; if in doubt, leave them out.
3. **Never label any design "infeasible".** The `throughput_B >= 0.5` floor used
   in rounds 3–4 was an arbitrary round number with no link budget behind it.
   Plot throughput as a measured axis, never as a pass/fail.
4. **`R13` cells flagged `at_ceiling` or `at_floor`** must be visually
   distinguished from informative cells — see figure 4 below. 21 of 40 8-bit
   cells are uninformative and at K = 64 the optical path reads "better" than
   digital purely as noise at 1–3× chance.

---

## Figure 1 (new) — `fig15_tolerance_sweep.pdf` · double column

**Source:** `R7_regularised_writer/data.csv`, `data_headline.csv`,
`data_real_layer_spread.csv`.

The paper's central new result. Show that total realisation error has an interior
optimum in the solve tolerance that machine-precision evaluation misses.

- **(a)** r = 16 and **(b)** r = 32, error versus solve tolerance $\tau$ on log–log
  axes, one panel each. Per panel, three mask families (trained-AoA, random,
  optimised) and for each, **three curves**: reconstruction residual
  $\rho(\tau)$, the quantisation term, and their combination. Mark the minimum of
  the combination with a filled marker and annotate its value.
- The story a reader must get from panel (b) in five seconds: the two terms cross,
  the total has a minimum near $\tau = 3\times10^{-3}$, and the machine-precision
  end of the axis is catastrophically worse (84.0 against 0.124). Make the
  machine-precision end visible — do not truncate the axis to flatter the result.
- **(c)** hard truncation against Tikhonov for the same three families at r = 32
  (0.548/0.221/0.124 against 0.478/0.206/0.110).
- **(d)** real GPT-2 context states against synthetic, with the across-layer
  spread from `data_real_layer_spread.csv` as the error bar. **Not** the seed CI
  — the real arm's five seeds reuse one deterministic prompt set and its seed
  interval is zero-width by construction. This panel makes a negative point: real
  states behave the same as synthetic (0.516/0.220/0.124), not better.

Panel (a) should look boring — that is the point, nothing at r = 16 moves.

---

## Figure 2 (new) — `fig16_error_model.pdf` · double column

**Source:** `GateD_error_model/data.csv`, `data_validation.csv`,
`data_bit_scaling.csv`, `data_r_exponent.csv`.

- **(a)** predicted against measured error, log–log, all 3240 cells, coloured by
  held-out split, with the identity line. Annotate median |relative error| and
  log-correlation. Points span five orders of magnitude — this is why the fit is
  in log space, and it is worth a one-line note in the caption.
- **(b)** predictor comparison: held-out log-MSE for $\kappa_F$, `pinv_frob`
  and `D_frob`, grouped by quantiser convention. The $199\times$ gap between
  $\kappa_F$ (0.0038) and `pinv_frob` (0.756) under `perprompt_iq` is the panel's
  point. Use a log axis; the `fixedrange_abs` group breaks the pattern and should
  be visibly separated from the other three.
- **(c)** bit-depth scaling, error against $b$ for 4/6/8 bits, showing slope
  $\approx 2^{-b}$ for the three dictionary-referenced conventions
  ($\alpha_{\text{bits}}$ = 1.013 / 1.002 / 1.000) and the flat
  $\alpha_{\text{bits}} = 0.20$ under an absolute rail.
- **(d)** clipping fraction against dictionary gain under an absolute rail,
  showing saturation reaching 99.99 %. This panel is what justifies
  Remark 2 in the paper — that an absolute rail is a different regime governed by
  a constraint, not a cost.

Caption must state that the fitted $1/r$ exponent is convention-dependent
(0.85 / 1.20 / 0.55 / 2.50 across the four conventions at 8 bits), since the
paper quotes the model with $p = 1$ held fixed.

---

## Figure 3 (new) — `fig17_throughput_conditioning.pdf` · single column

**Source:** `R10_throughput_audit/`, `R8_mask_objective/data.csv` (rows
`flat`, `trained_AoA`, `random`, `R1_optimised` only).

Scatter: optical throughput `throughput_B` on one axis against a conditioning
metric (coherence, or $\kappa_F$ — try both, keep whichever separates the
families more legibly) on the other, one marker per family, r = 16 and r = 32
distinguished by marker fill. Annotate the 4.7× throughput spread.

The reader should see that the best-conditioned families are the lossiest, and
that these are two axes rather than one trade-off. **No shaded "feasible" region,
no threshold line** — see data hygiene note 3.

---

## Figure 4 (new) — `fig18_K_sweep.pdf` · double column

**Source:** `R13_end_to_end_K_sweep/data_agg.csv`.

The second constraint, and the figure most likely to be misread, so the labelling
matters more than the aesthetics.

- **(a)** accuracy against $K \in \{8,16,32,64,128\}$ at r = 32, one line per $M$,
  digital and optical distinguished by line style, with logit CIs. Draw the chance
  level per $K$ as a stepped reference. **Shade the ceiling region and the floor
  region** and label them in-plot — a reader must not be able to read the K = 64
  cells, where optical reads 0.041 against digital 0.018 purely as noise at
  1–3× chance, as an optical win.
- **(b)** the optical–digital gap at K = 16 against $M$ (0.298 / 0.124 / 0.012 at
  M = 64 / 256 / 1024), showing it closing only as compression is surrendered.
  Mark the compression ratio $r^2/M$ on a second axis.
- **(c)** bit-depth panel: optical accuracy at 8 bits, 6 bits and unquantised for
  the informative cells (0.3245 / 0.3263 / 0.3287 at (K,M) = (16,16);
  0.666 / 0.656 / 0.668 at M = 64). Flat lines. This panel carries the paper's
  claim that precision is not the limiter, so make the flatness unmissable — do
  not autoscale the y-axis to magnify noise into apparent structure.

---

## Figure 5 (modified) — `fig07_reachable_set.pdf` · double column

**Source:** `R8_mask_objective/data.csv` (four legitimate families),
`R1_dictionary_design/data_aggregate.csv`, `R7_regularised_writer/`.

The v3 version plotted effective rank, coherence and captured fraction. It must
now also carry the tail metrics, because the paper's Proposition 1 is that these
two groups disagree.

- **(a)** bulk metrics: effective rank with the $r^2$ ceiling, and coherence.
- **(b)** tail metrics: coefficient amplification $\|m\|/\|S\|$ and $\kappa_F$.
- **(c)** the disagreement made explicit — families ranked by (a) against ranked
  by (b), so the reordering is visible at a glance.

Use grid-128 float64 values throughout. Note in the caption that the v3 version of
this figure and its table used grid 64, which agrees to 0.05 % on effective rank
and differs 237 % on the tail at r = 32.

---

## Figure 6 (modified) — `fig08_realisation_error.pdf` · single column

**Source:** `R7_regularised_writer/data.csv`.

The v3 version plotted realisation error against plane bit depth at machine
precision only. Add the **regularised** curve per family, so the two are on one
axis: at r = 32 the unregularised curves are off the top of any usable scale
(84.0, 9.10) while the regularised ones sit at 0.548 / 0.221 / 0.124. Keep a
$0.5$ criterion line. Log y-axis.

---

## Retirement check

`fig12_poc_accuracy.pdf` and `fig13_poc_precision.pdf` are inherited unchanged,
but both plot the K = 8 regime that R13 shows is saturated. **Do not modify
them** — `main_v4.tex` handles this in prose (Remark 3) rather than by altering
the figures. Flag in `FIGURE_LOG.md` that they depict a saturated regime, so the
next person does not quote them without the caveat.

---

## Deliverables

1. Six files in `figs_v4/`, PDF and PNG each.
2. `figs_v4/FIGURE_LOG.md` in the v3 format, including the data-hygiene
   exclusions you applied and why.
3. A one-line confirmation for each of the four hygiene rules above, stating
   where in the code it is enforced.
4. Compile `main_v4.tex` and report page count, any undefined references, and any
   figure that overflows its column.
