# v4 figure log

Generated 2026-07-30 from `v3_results/` by
`Indoor Experiment/experiments/v4_figures/run_all_figures_v4.m`.
**No simulation was run.** 6 figures, 46 s total.

House style is inherited from the v3 programme. `v4_figures/figstyle.m` is
byte-identical to `v3_figures/figstyle.m` **except for `outdir()`**, which
points at `figs_v4/` — so the v3 set is never overwritten and inherited figures
resolve through `main_v4.tex`'s `\graphicspath{{figs_v4/}{figs_v3/}}`.

Single column 3.4 in / double column 7.0 in, never taller than 4.2 in; serif at
8 pt labels / 7 pt ticks / 8 pt legend / 9 pt panel letters; created at final
physical size and never scaled on export; ticks inward on four sides; no
gridlines; no legend boxes; vector PDF + 300 dpi PNG. Colour is never the only
channel — every series also carries a line style and a marker.

---

## Data hygiene — where each rule is enforced

| rule | enforced in | how |
|---|---|---|
| **1. Exclude `R12` family `random`** | `fig17_throughput_conditioning.m:28`, `fig07_reachable_set.m:36` | Neither figure opens `R12_calibrated_objective/data.csv` at all. Both read `R8_mask_objective/data.csv` and select `fams = {flat, trained_AoA, random, R1_optimised}`, where `random` is R8's own row. **Verified independently:** R12's `random` rows carry `throughput_B` = 63.95 (r = 16) and 32.13 (r = 32); throughput is a fraction of input energy and cannot exceed 1, so both are non-physical. `D_frob` is 31.95/32.10 against round 3's 0.158. |
| **2. Never plot `R12_*` / `R14_*` optimised arms as results** | `fig07_reachable_set.m:38`, `fig17_throughput_conditioning.m:30` | The `fams` cell array is an explicit allow-list of four names. `R8_optimised`, `R8_optimised_thrpen`, `R12_kappaF`, `R12_rail`, `R14_mu_robust` and `R14_rail` are never named, so no code path can reach them. They do not appear in Figure 7 panel (c) either — that panel needed no additional families. |
| **3. Never label a design "infeasible"; no threshold line on throughput** | `fig17_throughput_conditioning.m:77–87` | Throughput is a plain measured `YScale`/`YLim` axis. There is no `patch`, no shaded band and no `href` line anywhere in the file. The word "feasible" appears only in the header comment explaining *why* it is absent. The one annotated quantity is the measured 4.7× spread. |
| **4. Distinguish `at_ceiling` / `at_floor` cells** | `fig18_K_sweep.m:33–35, 52–62` | Both flags are **recomputed** from `frac_at_ceiling` and `mean_accuracy × K` rather than read as booleans, then drawn as two shaded grey bands with in-plot labels "ceiling — no information" and "floor — at chance, no information". The floor band is stepped, since chance = 1/K varies along the axis. |

**Additional exclusion applied, not requested.** `flat` is plotted in
Figures 7 and 17 but labelled *degenerate*: an unmodulated plane passes all its
energy, so its `throughput_B` = 1.000 is a definition rather than a measurement.
The 4.7× spread quoted in Figure 17 is therefore across the three **physical**
families; including `flat` would give 6.2×, which is not a design range.

---

## Per-figure record

| file | source | shows | passes | what was fixed |
|---|---|---|---|---|
| `fig15_tolerance_sweep` **(new)** | `R7_regularised_writer/{data,data_headline,data_real_layer_spread}.csv` | (a,b) residual / quantisation / total against τ at r = 16, 32; (c) truncation vs Tikhonov; (d) real GPT-2 vs synthetic | 3 | line-kind key sat on the optimised and random curves → moved to the empty upper band of (a); "machine precision" annotation lay on the blue curve → moved to the left edge, clear of the legend; the minimum label was clipped at the axis floor → moved below-right of the marker; **seed aggregation was arithmetic and printed 0.125 against the paper's canonical 0.124 → switched to the geometric mean `data_headline.csv` uses**; the machine-precision figure was recomputed as 83.9 → now read from `data_headline.q8_at_machine_prec` (84.0) |
| `fig16_error_model` **(new)** | `GateD_error_model/{data,data_validation,data_bit_scaling,data_r_exponent}.csv` | (a) predicted vs measured, 3240 cells; (b) predictor comparison; (c) bit scaling; (d) clipping vs dictionary gain | 3 | (b) was drawn as bars on a log axis, which rendered the κ_F values as slivers whose length was set by the arbitrary baseline → replaced with a stem-and-dot plot; (c) legend sat on the red curve → moved NE, the only free quadrant for falling curves; (d) `%.2f` printed 99.997 % as a flat "100.00 %", reading as total saturation → three decimals; (d) open/filled note crossed the saturation curve → right-aligned at the right edge; x tick label `a/\phi` rendered with a distracting gap → plain "amp/ph" |
| `fig17_throughput_conditioning` **(new)** | `R8_mask_objective/data.csv` (4 families), cross-checked against `R10_throughput_audit/data.csv` | throughput against coherence, κ_F as marker area, r by fill | 2 | open/filled note sat on the optimised markers and the 4.7× bracket → moved to the bottom-right; marker-area range too wide, making `flat` a blob and the rest indistinguishable → range compressed |
| `fig18_K_sweep` **(new)** | `R13_end_to_end_K_sweep/data_agg.csv` | (a) accuracy vs K per M with ceiling/floor bands; (b) optical–digital gap vs M at K = 16; (c) bit depth is not the limiter | 3 | **first render was completely empty**: `readtable` type-detection parsed `bits_label` values `'8'`/`'6'` as numbers and `'none'` as `NaN`, so every `strcmp` matched nothing → text columns typed explicitly via `setvartype`; `a.mode_` is not the column name (`mode` is) → bracket indexing; legend collided with the line-style note at bottom-left → moved NE |
| `fig07_reachable_set` **(modified)** | `R8_mask_objective/data.csv`, grid-128 | (a) bulk metrics + r² ceiling; (b) tail metrics; (c) the ranking disagreement | 3 | `r²` ceiling labels collided with the random/optimised bars → moved to the left edge; the (b) legend note sat on the `flat` bar → right-aligned; the "trained-AoA" label in (c) was clipped by the left spine → x-limit widened; **panel (c) originally compared effective rank against κ_F and showed *no* disagreement — see the correction below** |
| `fig08_realisation_error` **(modified)** | `R7_regularised_writer/{data,data_headline}.csv` | machine-precision vs regularised writer against bit depth, r = 32 | 3 | **the v3 source was wrong for this purpose** — see the correction below; "0.5 criterion" label lay on the trained-AoA curve → moved to the right; line-kind note overlapped the blue curve → moved into the empty mid band |

---

## Two corrections where the brief's premise did not hold in the data

**Figure 5 panel (c) — the bulk/tail disagreement is narrower than stated.**
The brief asks for families "ranked by (a) against ranked by (b)". Ranked over
the four legitimate families, **effective rank and κ_F agree exactly, at both
r = 16 and r = 32**:

| metric | r = 16 order | r = 32 order |
|---|---|---|
| effective rank | optimised, random, trained, flat | optimised, random, trained, flat |
| κ_F | optimised, random, trained, flat | optimised, random, trained, flat |
| ‖m‖/‖S‖ | **random, trained, optimised**, flat | optimised, random, trained, flat |

So the reordering is not bulk-against-tail. It is **scale-invariant against
scale-dependent**, and it appears only at r = 16, where the optimised stack is
first on effective rank and third on gain. κ_F is tail-*sensitive* but
scale-*invariant*, so it sorts with the bulk — which is the round-4 correction
to Finding 3 in miniature. Panel (c) plots the comparison that actually
disagrees; drawing a bulk-against-tail crossing would have been an invention.

**Figure 6 — the v3 source was not the unregularised arm.**
The v3 figure took its curves from `R1_dictionary_design/data_X3b.csv`. Those
values are **already rank-truncated**: `HANDOFF.md` records that X3b was
re-measured with a truncated pseudo-inverse after the original `D\T` solve was
withdrawn, and its 8-bit r = 32 entry is **1.19**, not 84.0. Using it as the
machine-precision arm would have understated the effect by ~70×. Both arms are
now taken from `R7`, which sweeps tolerance and therefore contains both
endpoints of the same measurement. The figure was also moved from double to
single column, per the brief.

---

## Retirement check

`fig12_poc_accuracy` and `fig13_poc_precision` are **not modified**, as
instructed. Flagged for whoever quotes them next:

> Both depict the **K = 8** regime. R13 measures that regime as saturated —
> 7 of 8 cells at K = 8 sit at the ceiling, and every cell with M ≥ 64 reaches
> exactly 1.0000. Accuracy figures from that regime carry no information about
> capacity and must not be quoted as evidence that the architecture works at
> r = 32. The informative range is K = 16 and K = 32; see `fig18_K_sweep`.

**Note for the paper build:** `main_v4.tex` does not currently
`\includegraphics` `fig08_realisation_error`, nor `fig10`, `fig11`, `fig12`,
`fig13` or `fig14`. `fig08` is delivered as specified but will not appear in the
compiled PDF until a `\FIGBODY{fig08_realisation_error.pdf}` is added. The
retirement note above is therefore currently moot for v4 — fig12 and fig13 are
not included either.
