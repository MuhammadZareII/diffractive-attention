"""T1 -- hidden-state spectra.  Budget 5 min.

QUESTION. How many dimensions do BERT-tiny's hidden states actually occupy, and
do layers 0 and 1 occupy the same subspace? This sets the optical bottleneck rho
and therefore the plane count via K >~ 2*N_i*N_o/1024.

FOUR MEASUREMENTS, all on TRAINING rows only, padded positions excluded:

  1. token spectrum   SVD of the stacked real token states (N*T_real x 128).
                      "How many dimensions does a token occupy."
  2. sample spectrum  SVD of vec(H) per sample (N x 4096). "How many dimensions
                      does a whole sequence occupy" -- what S2 actually sees.
                      These are different questions and both matter.
  3. layer overlap    principal angles between layer-0 and layer-1 top-K
                      subspaces at K in {8,16,32,64}. If they largely coincide,
                      one input encoding serves both blocks; if not, the
                      encoding is per-layer, which is acceptable because it is
                      electronic.
  4. optical scale    the same statistics for the stored mode basis, so the data
                      rank and the optical mode count sit in one table.

INTERPRETATION, RECORDED BEFORE RUNNING. If 95% of variance arrives by K = 32,
Eq. (3) of the proposal gives ~8 planes instead of ~32 -- a 4x reduction in
stack depth, which is the difference between a buildable stack and not.

The mode basis is LOADED, never recomputed: eigenvalues are near-degenerate
across the r = 16 boundary and two decompositions agreeing to 1e-15 span
different subspaces (smallest principal-angle cosine 0.018).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
INTERNSHIP = REPO.parent
sys.path.insert(0, str(REPO / "experiments" / "colab"))

from s1lib import contract              # noqa: E402

BUDGET_S = 5 * 60
CACHES = {
    0: "bert-tiny_L0_H0_f878e461185d25a1.npz",
    1: "bert-tiny_L1_H0_ef6fac6499d100dc.npz",
}
MODE_BASIS = (INTERNSHIP / "Indoor Experiment" / "experiments" /
              "v3_optical_attention" / "mode_basis_r32.npy")
K_OVERLAP = (8, 16, 32, 64)

PREREGISTERED = {
    "recorded": "before any spectrum was computed",
    "if_95pct_by_K32": (
        "Eq. (3) with N_i = 32, N_o = 128 gives K ~ 8 planes instead of ~32 at "
        "N_i = 128 -- a 4x reduction in stack depth."),
    "if_layers_overlap": (
        "one input encoding serves both transformer blocks"),
    "if_layers_do_not_overlap": (
        "the encoding is per-layer. Acceptable: the encoding is electronic, so "
        "a second one costs parameters rather than optical hardware."),
    "not_a_test_of": (
        "whether a rho-dimensional bottleneck preserves accuracy. T1 measures "
        "how many dimensions the states OCCUPY; T3 measures what compressing "
        "to them COSTS. A low effective rank does not by itself license a "
        "small rho."),
}


def variance_K(sv, fracs=(0.90, 0.95, 0.99)):
    """Smallest K reaching each variance fraction."""
    e = np.asarray(sv, dtype=np.float64) ** 2
    c = np.cumsum(e) / e.sum()
    return {f"K_{int(f*100)}": int(np.searchsorted(c, f) + 1) for f in fracs}


def participation_ratio(sv):
    """(sum s^2)^2 / sum s^4 -- an effective dimension insensitive to a cutoff."""
    e = np.asarray(sv, dtype=np.float64) ** 2
    return float(e.sum() ** 2 / (e ** 2).sum())


def principal_cosines(A, B):
    """Cosines of the principal angles between two subspaces, descending.

    A, B have orthonormal columns. The singular values of A'B are the cosines.
    """
    return np.linalg.svd(A.T @ B, compute_uv=False)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", default=str(REPO / "results" / "stage_minus1" / "_cache"))
    ap.add_argument("--outdir", default=str(REPO / "results" / "codesign"))
    args = ap.parse_args()

    cache_dir = pathlib.Path(args.cache_dir)
    outdir = pathlib.Path(args.outdir) / "T1_spectra"

    print("=" * 72)
    print("T1 -- hidden-state spectra")
    print("=" * 72)
    print(f"  budget {BUDGET_S}s;  >2x is a stop-and-report condition")
    print("  PRE-REGISTERED: 95% variance by K=32 implies ~8 planes, not ~32.")
    print()

    t0 = time.perf_counter()
    rows, spectra, bases = [], {}, {}

    for layer in (0, 1):
        z = np.load(cache_dir / CACHES[layer], allow_pickle=True)
        H = z["H"].astype(np.float64)
        mask = z["mask"]
        tr = z["idx_train"]
        meta = json.loads(str(z["meta"]))
        is_ctrl = bool(meta.get("is_positive_control", layer == 0))

        # (1) token spectrum -- real tokens only, train split only
        toks = H[tr].reshape(-1, H.shape[-1])[mask[tr].reshape(-1)]
        toks = toks - toks.mean(axis=0)
        sv_tok = np.linalg.svd(toks, compute_uv=False)
        # basis for the overlap test: right singular vectors of the token matrix
        _, _, Vt = np.linalg.svd(toks, full_matrices=False)
        bases[layer] = Vt.T                                   # (128, 128)

        # (2) sample spectrum -- vec(H), which is what S2 and the affine base see
        Xs = (H[tr] * mask[tr][:, :, None]).reshape(len(tr), -1)
        Xs = Xs - Xs.mean(axis=0)
        sv_smp = np.linalg.svd(Xs, compute_uv=False)

        for name, sv, n, p in (("token", sv_tok, toks.shape[0], toks.shape[1]),
                               ("sample_vecH", sv_smp, Xs.shape[0], Xs.shape[1])):
            r = {"object": name, "layer": layer, "n_rows": int(n),
                 "n_dims": int(p), "participation_ratio": participation_ratio(sv),
                 "is_positive_control": is_ctrl}
            r.update(variance_K(sv))
            rows.append(r)
            spectra[f"L{layer}_{name}"] = sv.tolist()
            print(f"  layer {layer} {name:12s} n={n:<7d} d={p:<5d} "
                  f"K90={r['K_90']:<5d} K95={r['K_95']:<5d} K99={r['K_99']:<5d} "
                  f"PR={r['participation_ratio']:.1f}"
                  f"{'   [positive control]' if is_ctrl and name=='token' else ''}")

    # (3) layer-0 vs layer-1 subspace overlap
    print()
    overlap = {}
    for K in K_OVERLAP:
        c = principal_cosines(bases[0][:, :K], bases[1][:, :K])
        overlap[f"K={K}"] = {"min_cosine": float(c.min()),
                             "mean_cosine": float(c.mean()),
                             "max_cosine": float(c.max())}
        rows.append({"object": "layer_overlap", "layer": -1, "n_dims": K,
                     "min_cosine": float(c.min()), "mean_cosine": float(c.mean()),
                     "max_cosine": float(c.max())})
        print(f"  layer0 vs layer1 top-{K:<3d} principal cosines: "
              f"min {c.min():.4f}  mean {c.mean():.4f}  max {c.max():.4f}")

    # (4) optical scale, from the STORED basis
    print()
    V = np.load(MODE_BASIS)
    rows.append({"object": "optical_mode_basis", "layer": -1,
                 "n_rows": int(V.shape[0]), "n_dims": int(V.shape[1]),
                 "note": "stored propagate-and-truncate basis, r=32"})
    print(f"  optical mode basis: {V.shape[0]} aperture cells, "
          f"{V.shape[1]} stored modes  (loaded, never recomputed)")

    elapsed = time.perf_counter() - t0
    print()
    print("=" * 72)
    print(f"  done in {elapsed:.1f}s of {BUDGET_S}s budget")
    print("=" * 72)

    def get(obj, layer):
        return next((r for r in rows if r["object"] == obj and r["layer"] == layer), None)

    tok1, smp1 = get("token", 1), get("sample_vecH", 1)
    planes = {}
    for Ni in (16, 32, 64, 128):
        planes[f"N_i={Ni}"] = round(2 * Ni * 128 / 1024, 1)

    summary = {
        "experiment": "T1_spectra",
        "status": "ran",
        "question": ("how many dimensions the hidden states occupy, and whether "
                     "layers 0 and 1 share a subspace"),
        "preregistration": PREREGISTERED,
        "headline": {
            "layer1_token_K90": tok1["K_90"], "layer1_token_K95": tok1["K_95"],
            "layer1_token_K99": tok1["K_99"],
            "layer1_token_participation_ratio": tok1["participation_ratio"],
            "layer1_vecH_K95": smp1["K_95"], "layer1_vecH_K99": smp1["K_99"],
            "layer_overlap": overlap,
        },
        "plane_count_from_eq3": {
            "formula": "K >= 2*N_i*N_o/1024 with N_o = 128",
            "planes": planes,
        },
        "spectra": spectra,
        "budget_s": BUDGET_S, "elapsed_s": elapsed,
        "over_budget": elapsed > BUDGET_S,
        "stop_and_report": elapsed > 2 * BUDGET_S,
        "caveats": [
            "layer 0 is a POSITIVE CONTROL: its states are embedding+position "
            "then LayerNorm, so its spectrum reflects the embedding table, not "
            "contextual representation. The layer-0/layer-1 overlap therefore "
            "compares an embedding basis against a contextual one and a low "
            "overlap is expected rather than informative.",
            "effective rank is not a licence for a small rho. T1 measures how "
            "many dimensions are OCCUPIED; T3 measures what compressing to them "
            "COSTS. Variance is not accuracy.",
            "the token spectrum and the vec(H) spectrum answer different "
            "questions; vec(H) is what the affine base and S2 actually see.",
        ],
        "config_fingerprint": contract.config_fingerprint(
            experiment="T1", caches=CACHES, K_overlap=list(K_OVERLAP),
            mode_basis=MODE_BASIS.name),
        "provenance": contract.provenance(),
    }

    contract.write_outputs(outdir, "T1_spectra", rows, summary)
    print(f"\n  wrote {outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
