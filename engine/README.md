# engine/ — DECISION PENDING, deliberately not populated

**This directory is empty on purpose.** The 28 GHz D2NN engine lives in a
separate repository with its own history and possibly its own ownership, so
whether and how to include it here is not a decision this packaging step should
make. Three options are set out below. Nothing has been vendored.

## What the results depend on

Every dictionary, mode basis and propagation in `results/` was produced by five
source files:

| file | role |
|---|---|
| `docs/STANDARDS.md` | the pinned physical constants — 28 GHz, λ = 10.714286 mm, dx = λ/2, 32×32 aperture, K = 3 layers, L = 40 mm |
| `room_editor/asm_propagate.m` | angular spectrum propagation |
| `room_editor/d2nn_forward.m` | forward stack |
| `room_editor/d2nn_detector.m` | detector model |
| `train/physics.py` | the PyTorch port used by every differentiable experiment |

These are the files hashed into `engine_source_sha256` in every `summary.json`.
That hash is the provenance anchor for the Colab runs, which have no git commit
(see the top-level README, "Provenance").

`train/physics.py` **is** present in this repository, under
`experiments/v3_optical_attention/` — it was shipped inside the Colab bundles
and is therefore already part of the released code. The four MATLAB files are
not.

## The three options

**(a) Vendor the five hashed files, read-only, with their SHA-256.**
Minimum that makes the results independently checkable: with these five files a
reader can re-derive the mode basis and the dictionaries from scratch, and can
confirm the hash recorded in every `summary.json`. Link to the engine repository
for everything else. *This is the recommended option* — without it, roughly half
the results tree can be inspected but not regenerated.

**(b) Include the engine as a git submodule.**
Preserves the engine's own history and attribution cleanly, and avoids
duplicating a codebase that is maintained elsewhere. Costs: readers must
`--recurse-submodules`, a submodule pinned to a moving branch can drift away
from the recorded hash, and if the engine repository is private or later made
private the results become uncheckable with no warning.

**(c) Omit the engine and publish only the hashes.**
Smallest footprint and no ownership question at all. But `engine_source_sha256`
then anchors to something a reader cannot obtain, which weakens exactly the
property this repository exists to demonstrate.

## To act on this

Populate this directory per the chosen option and replace this file. If (a),
copy the five files verbatim, add a `SHA256SUMS` generated from them, and check
those sums against `engine_source_sha256` in any `summary.json` before
committing — if they disagree, the results were produced by a different engine
revision than the one being vendored, and that must be resolved first.
