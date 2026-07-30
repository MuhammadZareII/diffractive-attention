# R6 — Closed-form additive writer: R2's "structural" verdict is withdrawn

**Status:** ran. **Falsifier: NOT triggered.** Tier: **demonstrated** (exact
linear algebra on the round-1 dictionaries in `X3_memory_block/AB_export.mat`).

---

## Claim under test

R2 concluded that the shared additive writer `m_t = Σ_j g(z_j)` fails
*structurally* — that neither better conditioning (arm B), nor joint training
(arm C), nor a learned gate rescues it, and that round 1's verdict therefore
stands.

That conclusion is wrong. A shared additive writer exists **in closed form**:

```
g(z) = D⁺ vec( φ(W_k z) (W_v z)ᵀ ),     D = [ vec(S_1) … vec(S_M_cell) ],  S_p = A e_p e_pᵀ B
```

Because `D⁺` is a fixed linear operator and `vec(S_t) = Σ_j vec(s_j)`,

```
m_t = D⁺ vec(S_t) = Σ_j D⁺ vec(s_j) = Σ_j g(z_j)
```

is **exactly additive by construction**, and exactly reconstructing, because X3a
already established `rank span{S_p} = r²` — the dictionary spans the whole
matrix space, so every context state is reachable.

## Result

Measured on the actual round-1 `A`, `B` operators, 60 prompts per cell,
`T ∈ {4,16,64,256}`, prompt types {gaussian, heavy-tail, repeated}:

| r | dictionary | **closed-form additive error** | R2's learned writer |
|---|---|---:|---:|
| 16 | trained-AoA | **6.4 × 10⁻¹⁵** | 0.738 (arm A) / 0.762 (arm C) |
| 16 | random | **3.3 × 10⁻¹⁵** | 0.842 (arm B) |
| 32 | trained-AoA | **8.7 × 10⁻¹²** | 0.909 (arm A) / 0.887 (arm C) |
| 32 | random | **9.9 × 10⁻¹³** | 0.920 (arm B) |

The gap is **eleven to fourteen orders of magnitude**. The result is independent
of how the context states are generated, since exactness follows from
`span{S_p} = C^{r×r}` and holds for *any* target in that span — so it cannot be
an artefact of mismatched prompt statistics.

**R2 measured a learnability failure of an MLP parameterisation, not a structural
property of the additive rule.** The likely mechanism: supervision flows through
`Σ_j`, giving 1500 prompt-level gradients for a 1024-dimensional output whose
target has a very large dynamic range. This also explains R2's otherwise puzzling
finding that a *better-conditioned* dictionary made the learned writer *worse*
(A→B = −0.104 at r = 16) — a representational failure would improve with
conditioning; a regression-scaling failure need not.

## What actually binds: coefficient amplification

Exactness is not the whole story. The closed-form `m` must be physically written,
so `‖m‖/‖S‖` sets the sensitivity to quantisation and write error:

| r | dictionary | ‖m‖/‖S‖ | 8-bit | 1 % write error |
|---|---|---:|---:|---:|
| 16 | trained-AoA | 156 | **0.030** | **0.048** |
| 16 | random | 141 | **0.008** | **0.011** |
| 32 | trained-AoA | 1.6 × 10⁵ | 92.3 | 16.2 |
| 32 | random | 5.0 × 10⁴ | 8.9 | 4.4 |

So the honest statement is:

> The additive writer is exact, and at r = 16 it is also **practically usable** —
> 3 % error at 8 bits, 5 % at 1 % write error, and under 1 % on the
> better-conditioned random dictionary. At r = 32 it is exact but not usable on
> either round-1 dictionary, because coefficient amplification reaches 10⁴–10⁵.

The binding constraint is therefore **conditioning**, exactly as X3a/R1 found —
not additivity. This unifies the programme's findings instead of leaving R2 as an
unexplained structural wall.

## Consequences

1. **R2's headline conclusion is withdrawn.** The A/B/C/gated arms remain valid as
   a statement about *learned* writers, and should be reported that way.
2. **The architecture's central mechanism is confirmed**, not refuted: a fixed
   diffractive stack with one programmable plane can hold a context state written
   by a shared additive per-token rule.
3. **v3's writer section becomes a positive result** with a precise caveat, rather
   than a negative one.
4. The r = 16 / r = 32 split makes conditioning the paper's central engineering
   quantity, which R1 already addresses (optimised stack: coherence 0.94 → 0.39,
   8-bit realisation error 0.0048 at r = 16).

## Not done here

- **The R1-optimised stack was not tested.** `optimised_masks.mat` stores phase
  profiles `(3,32,32)`, not the `A`/`B` operators, so reproducing them requires
  re-running the ASM pipeline with X1's mode basis. **This is the highest-value
  remaining run**: if the optimised stack brings r = 32 amplification down to the
  r = 16 range, the architecture works at r = 32 too, and the paper's scaling
  story is materially stronger. Export `A_r*_optimised` / `B_r*_optimised`
  alongside the masks and re-run this script.
- Real-activation targets (R3's GPT-2 states) were not used here. Exactness is
  distribution-independent, but the amplification numbers are not — re-run with
  R3's states to get the operational figures.
- `‖m‖/‖S‖` at r = 32 here (1.6 × 10⁵) is ~25× larger than X3b's reported 6023.
  Both are measured on the same operators, so the difference is the target
  distribution (X3b drew from the X4 subspace; R6 uses generic rank-T sums).
  Worth reconciling before either number is quoted.

## Reproduce

`python3 R6_closed_form_writer/run_R6.py` — no GPU, ~20 s, pure NumPy/SciPy.
Inputs: `X3_memory_block/AB_export.mat`. Outputs: `data.csv`, `summary.json`.
