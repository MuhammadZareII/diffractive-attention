# v3 figure plan — what to generate with AI, what to draw in vector

## Division of labour

| Figure | Method | Why |
|---|---|---|
| **A1** physical architecture (hero) | **AI** | photoreal 3D hardware; AI is genuinely better |
| **A3** same query, different state | **AI** | same, and it carries the headline claim |
| V1 token → wavefield | **vector** | explanatory maths; needs exact mode structure |
| V2 memory block `A diag(m) B` | **vector** | algebraic block diagram |
| V3 physical basis of the plane | **vector** | must be geometrically exact |
| V4 prompt-write / decode timeline | **vector** | timing diagram |
| V5 associative-memory workflow | **vector** | experimental protocol |
| V6 architecture comparison | **vector, from data** | replaces the old A4 — see note |
| all quantitative plots | **vector, from X1–X6 output** | never AI |

**Rule: any figure containing a number is plotted directly from experiment
output.** No exceptions.

**Text inside AI images is unreliable.** Generate A1 and A3 *without labels*, then
overlay symbols and equations in Illustrator / Inkscape / TikZ.

**House style — append to every AI prompt:**

> Rendered as a clean technical illustration for a physics paper. Muted, restrained
> palette: warm dark red `#B4331F` for the signal path, deep green `#2E7D52` for the
> programmable element, slate blue `#2F5D8A` for fixed optical hardware, neutral
> greys for structure. White or very light background. Soft even studio lighting,
> subtle depth, no dramatic shadows, no lens flare, no glow effects, no sci-fi
> styling, no holographic clichés. Isometric or gentle three-quarter perspective.
> Generous empty margin around the subject for later annotation. No text, no
> numbers, no letters anywhere in the image.

Aspect 3:2, request 4K.

---

# AI-generated figures

## A1 — Hero: the millimetre-wave diffractive computing stack ★

> An isometric technical illustration of a **millimetre-wave diffractive computing
> stack**. A horizontal beam travels left to right through a row of seven flat
> square plates suspended in air on thin mounts, evenly spaced along the beam axis,
> each about the size of a paperback book and covered in a fine square grid of
> small raised phase elements — a micro-machined chequerboard with varying cell
> heights. Six plates are matte slate blue, identical in character, clearly
> permanent passive hardware with no wiring of any kind. **One plate, third from
> the right, is visibly a different class of object**: warm green, slightly
> thicker, its surface showing a regular lattice of individually addressable
> meta-atom cells with fine metallic bias traces running between them to a
> connector at the plate edge, where a slim ribbon cable leaves downward. Its
> difference from the others is structural and electrical — visible control
> wiring and a distinct cell architecture — not luminous. At the far left, a small
> 8×8 array of square patch antennas launches the beam. At the far right, a compact
> detector array receives it. The wavefront between plates is shown as faint
> translucent surfaces changing shape at each plate. Leave clear empty space above
> and below the stack.

*Overlay later:* `B` over the first fixed plates, `diag(m)` on the green plane,
`A` over the last, `z_t` in, `Δz_t` out, ribbon labelled *context write*.

**Acceptance test:** fixed and programmable planes must be instantly
distinguishable **by structure, not by glow**. No internal light emission — a
metasurface does not glow. If it looks like science fiction, regenerate.

---

## A3 — Same query, different context state ★

> A technical illustration arranged as two horizontal rows sharing an identical
> left-hand element. Each row shows the same square input panel on the left
> displaying an identical wave pattern. Each beam passes through an identical stack
> of three slate-blue fixed plates, then a single green programmable plate with
> visible bias traces, then three more identical blue plates, ending at a detector
> array. **The only difference between the rows is the green plate**: in the top
> row its cell pattern is one arrangement of light and dark cells, in the bottom
> row a clearly different arrangement. The detector arrays light up in visibly
> different positions. A thin vertical dashed guide separates the identical part of
> the figure from the differing part. Clean, symmetric, diagrammatic.

*Overlay:* `q` on both inputs, `m₁`/`m₂` on the plates, different retrieved values
at the detectors.

This is v3's headline experimental claim in one image. Generate several variants.

---

# Vector figures

## V1 — Token as a wavefield

Left: a column of `r` numbers. Centre: flow lines fanning out. Right: one square
aperture showing a single delocalised interference pattern filling the whole
panel. Message: `z ∈ R^r → E(x,y) = Σ_a z_a φ_a(x,y)` — **all** coefficients
contribute to **one** field; a vector does not map to isolated pixels.

Draw the actual Slepian modes from X1 output, not an artist's impression.

## V2 — The memory block

`z --B--> u ∈ C^{M} --m⊙--> ũ --A--> Δz`, drawn as a ribbon that widens `r → M`,
is unevenly modulated by a comb of varying tooth heights, then narrows `M → r`.
The widening and narrowing must read clearly.

## V3 — Physical basis of the programmable plane ★ new, and important

The figure that stops a reader interpreting `diag(m)` as an abstract modal
operation. Show explicitly:

1. `B` expands the compact input into a field **sampled at the physical
   programmable cells**;
2. the plane performs **local, pointwise** multiplication `E_out(x,y) = m(x,y)E_in(x,y)`
   — draw one cell enlarged in a callout;
3. `A` contracts the modulated field back into `r` output modes.

Include the superpixel grouping from X3b if `M < M_cell`.

## V4 — Prompt-write and decode timeline ★ new

Two phases on one time axis, visually separated by cost:

- **prompt load** — `m_prompt = Σ_j g(z_j)`, written once, slow, wide bar
- **decode** — `Δz_t = A[m_t ⊙ (Bz_t)]` repeated fast, narrow bars, with a small
  `m_{t+1} = m_t + g(z_t)` update between them

This figure carries the memory argument. Use real latencies from X6 once
available.

## V5 — Associative-memory demonstrator ★ new

The experimental protocol: `(k₁,v₁)…(k_K,v_K) → m_prompt`, then `q → v̂`. Show
prompt programming, fixed backbone, query injection, output detector class, and
one same-query/different-prompt pair.

## V6 — Architecture comparison, from data ★ replaces the old A4

The previous version of this figure asked an image generator to draw the
pair-resolved architecture as chaotic and room-sized and the state form as
elegant and desk-sized. **That is arguing by illustration before the measurement
exists**, and it has been dropped.

Replace with a plain quantitative vector figure — grouped bars or a parallel-
coordinates plot — comparing v2's pair-resolved architecture against v3 on:
detector count, held state, configurable coefficients, update bandwidth,
footprint, readout time, O/E/O conversions per token. Numbers from `main_v2.tex`
and from X6. Let the data carry the comparison; if some rows favour v2, show them.

## V7 — θ-routing (outlook only)

Only if it appears at all: a small figure in future-work, clearly marked as **not
implemented or tested in this paper**. One route entering early, one oblique route
entering at a later layer, coherent reunion. Do not present it as a demonstrated
element of v3.

---

# Production notes

- Generate 4+ variants of A1 and A3; the rest are supporting.
- If a model insists on adding text: *"completely free of any writing, symbols,
  numbers or annotation of any kind — a blank technical rendering intended for
  labels to be added later."*
- Physical plausibility check before accepting: beam continuous through all
  plates, even spacing, square regular patch array, no floating or intersecting
  geometry, **no glowing optics**.
- Keep `figs/ai_source/` with raw generations and exact prompts, so figure
  provenance is reproducible.
- **Disclose it.** In the figure notes: *"Figures A1 and A3 are conceptual
  illustrations produced with generative image tools and annotated manually; they
  are schematic and not to scale. All other figures are vector drawings, and all
  quantitative figures are plotted directly from simulation output."*
