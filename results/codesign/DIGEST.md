# Co-design tests — number digest

Every value below is read from `results/**/data.csv` at generation time. Regenerate with `python verify/codesign_digest.py`.

## L5 — surrogate ladder (the S4−S3 gap)

Teacher **T1 (linear attention)**, bert-tiny layer 1 head 0, one seed. Affine baseline VNME **0.067193** (R² 0.9328). Status `partial` — 11/24 cells.

| rung | C | VNME | R² | % of affine residual | params | sweeps | cap |
|---|---|---|---|---|---|---|---|
| S0 | 0 | 1.000000 | 0.0000 | -1388.26 % | 64 | 0 | no |
| S1 | 0 | 0.067193 | 0.9328 | 0.00 % | 262,208 | 0 | no |
| S2 | 8 | 0.065667 | 0.9343 | 2.27 % | 264,512 | 0 | no |
| S2 | 16 | 0.063639 | 0.9364 | 5.29 % | 270,912 | 0 | no |
| S2 | 32 | 0.061196 | 0.9388 | 8.92 % | 296,000 | 0 | no |
| S2 | 64 | 0.057797 | 0.9422 | 13.98 % | 395,328 | 0 | no |
| S3 | 4 | 0.061510 | 0.9385 | 8.46 % | 263,488 | 131 | no |
| S3 | 16 | 0.052218 | 0.9478 | 22.29 % | 267,328 | 306 | no |
| S3 | 64 | 0.033869 | 0.9661 | 49.59 % | 282,688 | 400 | **yes** |
| S4 | 4 | 0.053631 | 0.9464 | 20.18 % | 265,280 | 377 | no |
| S4 | 16 | 0.029986 | 0.9700 | 55.37 % | 274,496 | 400 | **yes** |

- **gap at R=4** (0.098 % of the exact rank 4096): ratio **1.1469×**, trilinear share **11.73 points**
- **gap at R=16** (0.391 % of the exact rank 4096): ratio **1.7414×**, trilinear share **33.09 points**

> S4 at R=64 was never fitted, and the entire T3 (softmax) arm is absent. Cap-flagged rows are bounds, and the cap penalises the higher-capacity rung, so the gaps are understated.

## T1 — hidden-state spectra

| object | layer | dims | K90 | K95 | K99 | participation ratio |
|---|---|---|---|---|---|---|
| token | 0 | 128 | 78 | 94 | 111 | 44.8 |
| sample_vecH | 0 | 4096 | 1682 | 2144 | 2876 | 385.8 |
| token | 1 | 128 | 83 | 96 | 111 | 57.4 |
| sample_vecH | 1 | 4096 | 1462 | 1954 | 2774 | 148.7 |

Layer-0 vs layer-1 principal cosines: K=8 min 0.8355 / mean 0.9508, K=16 min 0.1588 / mean 0.8158, K=32 min 0.0840 / mean 0.7895, K=64 min 0.0503 / mean 0.8128

> Not low-rank. 96 of 128 dims for 95 % of token variance. **Variance is not accuracy** — T3 prices compression, not this.

## T2 — query-only control

**Layer 0** *(positive control — not a result)*

| variant | features | T1 R² | T3 R² |
|---|---|---|---|
| S1-full | 4096 | 0.8314 | 0.8216 |
| S1-query | 128 | 0.0000 | 0.0000 |
| S1-querypool | 256 | 0.8685 | 0.8694 |
| S1-shuffled | 4096 | -0.0005 | -0.0006 |
| S1-position | 33 | 0.1951 | 0.0262 |

**Layer 1**

| variant | features | T1 R² | T3 R² |
|---|---|---|---|
| S1-full | 4096 | 0.9328 | 0.9124 |
| S1-query | 128 | 0.8273 | 0.8805 |
| S1-querypool | 256 | 0.9510 | 0.9373 |
| S1-shuffled | 4096 | 0.5986 | 0.7185 |
| S1-position | 33 | 0.0404 | 0.0115 |

> Context is real: shuffling it costs R² 0.933 → 0.599 at layer 1 / T1. But it enters as a **pool** — 256 features beat 4096.

## T2b — learning curve of the affine baselines

**T1**  
| n_train | S1-full | S1-querypool | gap |
|---|---|---|---|
| 1000 | 0.142753 | 0.059570 | +0.083184 |
| 2000 | 0.106176 | 0.055058 | +0.051118 |
| 4000 | 0.080637 | 0.050606 | +0.030031 |
| 7082 | 0.067193 | 0.049036 | +0.018156 |
  closed 78 % — *closing -- N9 needs qualifying*

**T3**  
| n_train | S1-full | S1-querypool | gap |
|---|---|---|---|
| 1000 | 0.155095 | 0.077989 | +0.077106 |
| 2000 | 0.122741 | 0.069827 | +0.052913 |
| 4000 | 0.100743 | 0.064717 | +0.036025 |
| 7082 | 0.087608 | 0.062722 | +0.024886 |
  closed 68 % — *closing -- N9 needs qualifying*

> The pooled feature space is a linear subspace of the full one, so the gap must vanish with enough data. **The ladder is data-limited at n=7082**, which biases against the higher-capacity rung.

## T3 — compression sweep (S2 on real data)

| K | monomials | T1 VNME | T3 VNME | planes (N_i=K) |
|---|---|---|---|---|
| 8 | 36 | 0.066616 | 0.085632 | 2 |
| 16 | 136 | 0.065247 | 0.082582 | 4 |
| 32 | 528 | 0.062617 | 0.078050 | 8 |
| 64 | 2,080 | 0.058562 | 0.073565 | 16 |
| 96 | 4,656 | 0.055834 | 0.072366 | 24 |

> K=128 not measurable on this machine (Gram exceeds RAM). Recorded, not silently dropped.
> Monotone, **no knee** — PCA compression is not free. But S2's PCA is *unsupervised*, so this is a **lower bound** on what a learned ρ-dimensional bottleneck (constraint C4) could achieve.

## T4 — carrier allocation

| T | span | construction | unit spacing | T_int | pairs | 3rd-order combos |
|---|---|---|---|---|---|---|
| 8 | 44 | greedy | 19090.9 kHz | 0.1 µs | 28 | 512 |
| 16 | 251 | greedy | 3346.6 kHz | 0.3 µs | 120 | 4,096 |
| 32 | 1,522 | greedy | 551.9 kHz | 1.8 µs | 496 | 32,768 |
| 64 | 8,458 | erdos-turan | 99.3 kHz | 10.1 µs | 2,016 | 262,144 |

> Pairwise (quadratic) products **resolve** — all differences distinct by construction, inside 3 % fractional bandwidth. **The cubic product does not**: `f_q − f_j + f_j = f_q` lands on a carrier, degenerate with the linear term, for every j. No carrier assignment fixes it. Upside: the sum over j is free.

## T5 — readout budget, electronic (IM3 from a diode/amplifier)

`P_IM3 = 3·P_in − 2·IIP3`. At the **measured chain** (NF 5 dB, 1 MHz, 16-bit) the noise floor is -109.0 dBm.

| IIP3 (dBm) | feasible drive P_in (dBm) |
|---|---|
| -10 | -30, -20 |
| 0 | -30, -20, -10 |
| 10 | -20, -10, 0 |
| 20 | -10, 0 |
| 30 | -10, 0 |

**339 of 675** swept combinations feasible. Window is always `P_in ≈ IIP3 − 10..30 dB` — bounded below by the noise floor, above by compression. Required dynamic range in the window: 14–74 dB.

## T5b — readout budget, material χ⁽³⁾ (bulk Kerr)

Threshold **φ_NL ≥ 6.2e-06 rad** (inherited from T5). At the existing 10 dBm over the full aperture the intensity is **0.34 W/m²**.

| material anchor (optical-band n₂) | n₂ | φ_NL at 10 dBm | shortfall |
|---|---|---|---|
| fused silica | 2.7e-20 | 5.39e-19 | 13.1 decades |
| high-index glass | 1.0e-18 | 2.00e-17 | 11.5 decades |
| chalcogenide | 1.0e-17 | 2.00e-16 | 10.5 decades |
| semiconductor near-resonance | 1.0e-15 | 2.00e-14 | 8.5 decades |
| optimistic engineered | 1.0e-13 | 2.00e-12 | 6.5 decades |

**18 of 200** combinations reach the threshold, all at extreme corners. > Bulk Kerr cannot supply the field-preserving branch at these powers. The electronic route (T5) is unaffected.

---

All tests present.