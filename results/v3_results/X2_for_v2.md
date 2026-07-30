# X2 consolidated for `main_v2.tex` §11.4 (V0 / V0b)

**Purpose.** Replace v2's analytic dispersion estimate with measured numbers.
No new simulation: every figure below is a column of
`v3_results/X2_cross_frequency/data.csv` (108 rows), produced by
`experiments/v3_optical_attention/run_X2_cross_frequency.m` on the validated
engine (23/23 scenes clean, `engine_validation_round2_clean.log`).

**Geometry.** 28 GHz, 32×32 aperture at λ/2, K = 5 layers, L = 40 mm, r = 32
modes. `A(f) = U(f)M(f)` obtained by launching the r X1 modes and projecting
onto the same frequency-independent mode basis — i.e. a fixed receiver mode
filter, which is what hardware has.

> **Metric note.** v2's Eq. (gramsplit) decomposition is computed here as
> `G = A(f_c)⁺ A(f)` (pseudo-inverse), which is exactly `I` at zero bandwidth
> and so measures drift alone. Read as a conjugate transpose instead, `A†A` is
> ≈ −2.4 dB off-diagonal even at **zero** bandwidth, because the launch modes
> are not eigenvectors of the stack — that quantity is dominated by the
> encoder's intrinsic mode mixing and is blind to frequency. v2 should state
> which it means; only the pseudo-inverse form corresponds to
> `Φ_eff`, the *non-calibratable* part.

---

## 1. Uncompensated off-diagonal mixing vs fractional bandwidth

The quantity in v2's V0 kill criterion (`Δ_ij`, non-calibratable leakage), in dB,
worst comb line, K = 5:

| Δf/f_c | mask family | propagation-only | + path-delay | + resonant (Q = 20) |
|---|---|---|---|---|
| 0.1 % | trained | −31.10 | −30.82 | −21.52 |
| 0.3 % | trained | −22.68 | −22.28 | −12.20 |
| 1 % | trained | −12.52 | −12.10 | −3.75 |
| **3 %** | **trained** | **−4.56** | **−4.26** | **−0.67** |
| 6 % | trained | −1.73 | −1.56 | −0.30 |
| 3 % | random | −0.45 | −0.45 | −0.19 |
| 3 % | flat | −25.40 | −25.40 | −25.40 |

**V0's kill criterion is *not* met.** v2 says: *"if non-calibratable
off-diagonal leakage stays below −30 dB across the span required for B = 64, the
premise of Proposition 1 fails and the dispersion argument is withdrawn."*
Measured leakage is **−4.26 dB at 3 %** and only reaches −30 dB at ≈ 0.1 %
fractional bandwidth. The premise therefore **holds, with a large margin**.

Two findings v2 does not currently anticipate:

- **Mask dispersion dominates propagation dispersion.** Adding a physically
  standard path-delay term barely moves the number (−4.56 → −4.26 dB), but a
  resonant meta-atom response moves it by ~4 dB (−4.56 → −0.67 dB). A
  propagation-only analysis is optimistic by roughly that margin. The resonant
  model here is **phase-only** (all-pass, Q = 20), so it is a *lower* bound on
  true resonant-cell drift.
- **Trained masks drift *less* than random ones**, not more. The trained AoA
  stack has phase std 0.396 rad against 1.809 rad for random, and correspondingly
  −4.26 dB against −0.45 dB. Any estimate calibrated on random phase profiles
  **overstates** the drift for a realistically gentle trained encoder.

---

## 2. Predistortion: exact, at a modest noise cost

`C(f) = argmin_C ‖A(f)C − M_0‖_F` with `M_0 = A(f_c)`, solved per comb line.

| quantity | value | note |
|---|---|---|
| residual `‖A C − M₀‖_F/‖M₀‖_F` | **2.90e−16 … 4.36e−15** across all 108 rows | machine precision |
| noise amplification (detector-referred) | **1.66 dB** at 3 %, trained/path-delay | 3.77 dB resonant |
| gain spread `max σ/min σ` of `C` | **15.4×** (≈ 23.7 dB) at 3 %, trained/path-delay | 80× resonant |
| cond `A(f)` on the target subspace | 257 at 3 %, trained/path-delay | |
| coefficients per comb line | `r² = 1024` complex | matches v2's `B d_k²` accounting |

**Why the residual is exactly zero, and what that means.** `A(f)` here is square
(r × r) and well conditioned, so the unconstrained least-squares solution is
*exact by construction*. The residual column therefore carries **no
information** — it cannot distinguish a good design from a bad one. v2 should
not quote "residual" as the figure of merit for V0b. The informative quantities
are the noise amplification, the gain spread, and the coefficient count.

**On v2's V0b kill criterion.** v2 says predistortion defeats hypothesis 2 *"if
the residual falls below the V0 error and the gain spread is under a few dB."*
The two clauses now split:

- residual ≪ V0 error — **satisfied**, decisively (machine precision);
- "gain spread under a few dB" — **depends which quantity is meant.** The
  detector-referred *noise amplification* is 1.66 dB, comfortably "a few dB".
  The *gain spread of C* is 15.4× ≈ 23.7 dB, which is not. v2 should
  disambiguate: the noise penalty is small, but the analogue coefficient bank
  must carry ~24 dB of dynamic range per comb line.

---

## 3. The diagonal-only correction fails — a distinction v2 does not draw

v2 treats predistortion as a single option. It is not: a *per-mode diagonal*
correction (r coefficients per comb line) is far cheaper than a full r × r
matrix (r² = 1024 coefficients), and it does **not** work.

| Δf/f_c | diagonal-C residual, trained/path-delay | trained/resonant | random/resonant |
|---|---|---|---|
| 0.1 % | 0.0017 | 0.0069 | 0.048 |
| 1 % | 0.0145 | 0.0763 | 0.361 |
| 3 % | **0.0431** | 0.245 | 0.826 |
| 6 % | 0.0853 | 0.428 | **0.981** |

The full-matrix correction is exact everywhere; the diagonal one leaves 4.3 %
residual at 3 % bandwidth for the best case and fails almost completely (0.98)
in the worst. **The `r²`-per-line coefficient cost in v2's §11.4 is therefore not
optional** — it is what buys the exactness, and v2's arithmetic-cost argument
should say so explicitly rather than leaving the reader to assume a cheaper
correction would do.

---

## 4. What v2 should say

The result **strengthens the proposition's premise and retires its practical
force**, in different senses, and both halves need stating together.

Suggested wording for §11.4:

> Direct simulation of the realised encoder at 28 GHz (32 × 32 aperture, K = 5,
> r = 32) measures the non-calibratable off-diagonal mixing `Δ` at **−4.26 dB**
> across 3 % fractional bandwidth — far above the −30 dB at which the dispersion
> argument would have been withdrawn, and reaching −30 dB only near 0.1 %.
> Including the mask's own dispersion, rather than propagation alone, degrades
> this further to **−0.67 dB** for a resonant meta-atom response. The premise of
> Proposition 1 is therefore confirmed by measurement, and by a wider margin than
> the analytic estimate suggested.
>
> The predistortion escape of this section is likewise confirmed, and more
> strongly than argued: because `A(f)` is square and well conditioned on the
> target subspace, `C(f) = A(f)⁺M₀` is **exact to machine precision**
> (residual < 4.4 × 10⁻¹⁵ across every configuration tested), at a
> detector-referred noise cost of **1.66 dB** at 3 % bandwidth. The price is
> `r² = 1024` complex coefficients per comb line and ~24 dB of coefficient
> dynamic range; a cheaper per-mode diagonal correction leaves a 4.3 % residual
> at 3 % and fails outright (98 %) under resonant mask dispersion.
>
> Equation (dtbound) is thus retired as a practical constraint on a *predistorted*
> architecture, and retained — as v2 already proposes — as a statement about
> uncompensated encoders, where it now rests on measurement rather than estimate.

**One caveat v2 must carry.** All of the above concerns a *multi-carrier* system.
Round 1's X6b finds that v3's decode path needs **one carrier**, because the
programmable plane is a single physical object and cannot hold a different `m`
for different comb lines — so frequency multiplexes nothing that does not already
share a plane state. Where v3 inherits v2's comb, that inheritance should be
justified rather than assumed.

---

## 5. Unverified claim from the round-2 brief

The brief states that v2's analytic estimate "assumed ~0.37 rad ↔ ≈ −15 dB".
**I could not locate a 0.37 rad figure in `main_v2.tex`.** What the paper does
state is a tolerance `ε = 0.05 rad` (§ around line 1575) and the −30 dB V0 kill
criterion. The nearest 0.37-like quantity in the *measurements* is the trained
stack's own phase std, **0.396 rad** (`data.csv:mask_phase_std_rad`), which is a
round-1 output, not a v2 assumption. The comparison "0.37 rad → −15 dB vs −4.26 dB
measured" is therefore **not reproduced here**; the defensible comparison is
against the −30 dB kill criterion, which is what §1 above uses. If v2 does carry
that estimate somewhere, point me at the line and I will redo this section
against it.

---

### Provenance

- Source: `v3_results/X2_cross_frequency/{data.csv, summary.json}`
- Script: `experiments/v3_optical_attention/run_X2_cross_frequency.m`
- Engine gate: 23/23 scenes pass (`engine_validation_round2_clean.log`)
- Columns used: `offdiag_mixing_dB`, `predistort_residual`,
  `predistort_residual_diagC`, `noise_amplification_dB`, `gain_spread`,
  `cond_A`, `mask_phase_std_rad`
