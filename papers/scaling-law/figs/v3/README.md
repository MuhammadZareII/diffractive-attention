# v3 IEEE figure set

The v3 figures use IEEE publication dimensions, white backgrounds, thin
engineering linework, 8 pt type at final size, and a restrained blue-family
palette designed to remain interpretable in grayscale.

Every final is supplied as editable SVG, vector PDF, and 500 dpi PNG.
A1 and A3 retain their conceptual hardware artwork. V1--V7 are tightly cropped,
evidence-led paper figures with figure-specific heights rather than a shared
presentation canvas.

| Figure | File stem | PDF size (in) | PNG pixels | Construction |
|---|---|---:|---:|---|
| A1 | `A1_hero_stack` | 7.16 x 4.77 | 3580 x 2387 | conceptual hardware base with vector annotations |
| A3 | `A3_same_query_different_state` | 7.16 x 4.77 | 3580 x 2387 | matched two-state base with vector annotations |
| V1 | `V1_token_wavefield` | 7.16 x 2.61 | 3580 x 1304 | X1 Slepian field with normalized physical axes |
| V2 | `V2_memory_block` | 7.16 x 1.74 | 3580 x 869 | compact operator chain with matrix dimensions |
| V3 | `V3_physical_programmable_plane` | 7.16 x 2.66 | 3580 x 1330 | 32 x 32 cells, M = 256, 2 x 2 driven group |
| V4 | `V4_prompt_decode_timeline` | 7.16 x 1.87 | 3580 x 933 | X6 broken-axis prompt/decode timing |
| V5 | `V5_associative_memory` | 7.16 x 3.12 | 3580 x 1560 | X5 protocol plus held-out paired-joint accuracy |
| V6 | `V6_architecture_comparison` | 7.16 x 2.48 | 3580 x 1240 | log-scale resources plus scoped metrics |
| V7 | `V7_theta_routing_outlook` | 7.16 x 1.79 | 3580 x 895 | compact outlook schematic, marked unimplemented |

Build sources:

- `prepare_v3_figures.cjs`: A1 and A3 conceptual figure build.
- `prepare_v3_paper_figures.cjs`: paper-layout build for V1--V7.
- `vector_source/V1_slepian_field.csv`: X1 physical field matrix.
- `ai_source/`: retained A1/A3 conceptual sources and prompts.

Figures A1 and A3 are conceptual illustrations produced with a generative image
tool and then annotated deterministically. They are schematic and not to scale.
V1--V7 are vector drawings; quantitative values come from the manuscript and
recorded v3 experiment outputs.

