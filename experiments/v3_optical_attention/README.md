# v3 optical attention — experiment scripts

Numerics for the v3 paper (`D2NN LLM/paper`, `main_v3`). Results are written to
`../../../D2NN LLM/paper/v3_results/`, one directory per experiment, each with
`data.csv`, `summary.json`, `raw.mat`, `fig_*.pdf` + `fig_*.png`.

The engine (`room_editor/`, `train/physics.py`) is **reused, not rewritten**. No new
propagation kernel exists here: every free-space hop goes through
`room_editor/asm_propagate.m` or `train/physics.py::ASM`.

## Running everything

```matlab
>> run('../../../D2NN LLM/paper/v3_results/run_all.m')
```

Executes: engine validation → X1 → X2 → X4 → X3 → X4b → X5 → X6 → X6b, stopping on the
first failure. The order differs from the experiment brief for two hard dependency
reasons documented at the top of `run_all.m`.

## Running one at a time

| Experiment | Command | Approx. runtime (this workstation) |
|---|---|---|
| X1 mode basis | `matlab -batch "run_X1_mode_basis()"` | 110 s |
| X2 cross-frequency | `matlab -batch "run_X2_cross_frequency()"` | ~25 min |
| X3 memory block | `matlab -batch "run_X3_memory_block()"` | 95 s |
| X4 context rank | `python run_X4_context_rank.py` | ~6 min |
| X4b writer | `python run_X4b_writer.py` | ~8 min |
| X5 assoc recall | `python run_X5_assoc_recall.py` | ~30 min |
| X6 resources | `python run_X6_resources.py` | < 1 s |
| X6b frequency need | `python run_X6b_frequency_need.py` | < 1 s |

Every script takes a `seed` argument and records it in `summary.json`.

## Google Colab

Two notebooks cover the parts that cannot run here.

**`colab_X4_X4b_real_activations.ipynb`** — the real-transformer arm of X4 and X4b.
`transformers` is not installed on this workstation, and the brief requires real
key/value activations for any model-level claim. Writes `data_real.csv` and
`summary_real.json` into the X4 and X4b result directories.

**`colab_X5_assoc_recall.ipynb`** — X5 with a wider sweep on GPU. The local runner
already produces a complete X5 result; this is for broadening `M`, bit depth and
write-error sweeps.

Both need a bundle built first:

```bash
python make_colab_bundle.py     # -> v3_colab_bundle.zip (~64 MB)
```

Upload that zip when the notebook's first cell asks. It carries `v3_py.py`,
`physics.py`, `x5_assoc_recall.py`, the X3 dictionary (`AB_export.mat`), the X4
subspace, the X1 mode basis, and the trained mask stack — so Colab **rebuilds** the
optical operators with `physics.py` and checks parity against MATLAB rather than
trusting a precomputed answer.

> Rebuild the bundle after re-running X3 or X4 — it snapshots their outputs.

## File map

| File | Role |
|---|---|
| `v3_config.m` | single source of truth for physical constants (all from `docs/STANDARDS.md`) |
| `v3_provenance.m`, `v3_py.py::provenance` | provenance block shared by every `summary.json` |
| `v3_write_outputs.m`, `v3_py.py::write_outputs` | the four-artefact output contract |
| `v3_mode_basis.m` | top-`r` modes of the propagate-and-truncate operator (X1's construction, cached) |
| `v3_stack_forward.m` | K-layer fixed stack at an arbitrary wavelength; states its crop convention explicitly |
| `x5_assoc_recall.py` | X5 task, model and operator construction (shared by local + Colab) |

## Conventions worth knowing before editing

- **`v3_stack_forward.m` propagates then crops on the last hop** (the `PHYSICS_FIX_PLAN.md`
  F11 "unhoused device" convention), *not* `d2nn_forward_new.m`'s Ap32 crop-first rule.
  v3's programmable plane sits in an open relay, so last-hop energy diffracting outside
  the aperture really does return. The docstring explains why; don't "fix" it to match.
- **Column-major everywhere.** `vec(S)` means MATLAB's `S(:)`. The Python side converts
  explicitly (`np.transpose(S, (0,2,1)).reshape(...)`). Getting this wrong makes `A` and
  `B` describe different operators — `x5_assoc_recall.verify_against_matlab` exists to
  catch exactly that and did catch it once.
- **Provenance has no git sha.** Neither repo is a git working tree, so `summary.json`
  carries `"git_commit": "not_a_git_repository"` plus a SHA-256 over the engine sources.
