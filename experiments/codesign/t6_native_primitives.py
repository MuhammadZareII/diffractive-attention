"""T6 -- approximation and cubic-addressability screens for the paper revision.

This script adds two inexpensive, reproducible calculations:

1. The exact singular spectrum of the BERT-tiny layer-1/head-0 score--value
   coefficient tensor under the (a,c)|(b,d) flattening.  Its singular values
   are the pairwise products of those of A=W_Q^T W_K/sqrt(d_head) and B=W_V.
   We also evaluate the nested optimal coefficient truncation on the cached
   bias-free linear-attention output T1b.
2. Exact third-order collision counts for uniform, Sidon, and a role-routed
   dual-grid carrier plan.  The latter places Q on a grid scaled beyond the
   K/V span, so Q_a-K_b+V_c reaches query output i only when a=i and b=c.

The calculations are screens, not trained-model or hardware demonstrations.
Every headline number is accompanied by a numerical invariant checked here.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import pathlib
import sys
from collections import Counter

import numpy as np
from scipy.io import savemat

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "experiments" / "colab"))
sys.path.insert(0, str(HERE))

from s1lib import config as cfg  # noqa: E402
from s1lib.extract import head_weights  # noqa: E402
from t4_carriers import erdos_turan_sidon, greedy_sidon  # noqa: E402

MODEL_ID = "google/bert_uncased_L-2_H-128_A-2"
CACHE = "bert-tiny_L1_H0_ef6fac6499d100dc.npz"
R_GRID = (1, 4, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
T_GRID = (8, 16, 32, 64)


def _load_head():
    from transformers import AutoModel

    model = AutoModel.from_pretrained(
        MODEL_ID, local_files_only=True, attn_implementation="eager")
    model.eval()
    return head_weights(model, cfg.MODELS["bert-tiny"], layer=1, head=0)


def _best_sidon(T: int) -> list[int]:
    g, e = greedy_sidon(T), erdos_turan_sidon(T)
    return g if max(g) <= max(e) else e


def _multiplicity_single_grid(carriers: list[int]) -> np.ndarray:
    counts = Counter(a - b + c for a, b, c in itertools.product(carriers, repeat=3))
    return np.asarray([counts[x] for x in carriers], dtype=int)


def _multiplicity_dual_grid(carriers: list[int]) -> np.ndarray:
    """Role-routed Q grid; K and V share the base grid.

    Q_i = scale*g_i, K_j = V_j = g_j, with scale > base span.  Exact integer
    equality scale*(g_a-g_i) = g_b-g_c then forces a=i, after which b=c.
    """
    span = max(carriers) - min(carriers)
    scale = span + 1
    q = [scale * x for x in carriers]
    kv = carriers
    counts = Counter(a - b + c for a, b, c in itertools.product(q, kv, kv))
    return np.asarray([counts[x] for x in q], dtype=int)


def _write_csv(path: pathlib.Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--outdir", default=str(REPO / "results" / "codesign" / "T6_native_primitives"))
    args = ap.parse_args()
    outdir = pathlib.Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    head = _load_head().bias_free()
    A = head.W_Q.T @ head.W_K / np.sqrt(head.d_head)
    B = head.W_V
    Ua, sa, Vha = np.linalg.svd(A, full_matrices=False)
    Ub, sb, Vhb = np.linalg.svd(B, full_matrices=False)
    rank_A = int(np.linalg.matrix_rank(A))
    rank_B = int(np.linalg.matrix_rank(B))
    exact_rank = rank_A * rank_B
    assert rank_A == rank_B == 64 and exact_rank == 4096

    products = sa[:, None] * sb[None, :]
    order = np.argsort(products.ravel())[::-1]
    spectrum = products.ravel()[order]
    coeff_energy = spectrum**2
    coeff_total = float(coeff_energy.sum())
    kron_norm_rel = abs(np.sqrt(coeff_total) - np.linalg.norm(A, "fro") * np.linalg.norm(B, "fro")) / np.sqrt(coeff_total)
    assert kron_norm_rel < 1e-12

    cache = np.load(REPO / "results" / "stage_minus1" / "_cache" / CACHE, allow_pickle=True)
    test = cache["idx_test"]
    H = cache["H"][test].astype(np.float64)
    mask = cache["mask"][test].astype(np.float64)
    t_idx = cache["t_idx"][test]
    H *= mask[:, :, None]
    hq = H[np.arange(len(H)), t_idx]

    qa = hq @ Ua
    ka = H @ Vha.T
    vb = H @ Vhb.T
    cross = np.einsum("nlp,nlq->npq", ka, vb, optimize=True)
    term_scalar = cross * qa[:, :, None] * products[None, :, :]

    full_c = term_scalar.sum(axis=1)
    y_full = full_c @ Ub.T
    y_cached = cache["Y_T1b"][test].astype(np.float64)
    full_match = float(np.linalg.norm(y_full - y_cached) / np.linalg.norm(y_cached))
    assert full_match < 2e-6, f"full coefficient expansion mismatch: {full_match:.3e}"

    train_mean = cache["Y_T1b"][cache["idx_train"]].astype(np.float64).mean(axis=0)
    denom_vnme = float(np.sum((y_full - train_mean) ** 2))
    rank_rows = []
    prev_coeff = np.inf
    for R in R_GRID:
        keep = np.zeros(products.size, dtype=bool)
        keep[order[:R]] = True
        keep = keep.reshape(products.shape)
        cR = np.einsum("npq,pq->nq", term_scalar, keep, optimize=True)
        yR = cR @ Ub.T
        coeff_err = float(np.sqrt(max(coeff_energy[R:].sum(), 0.0) / coeff_total))
        out_rel = float(np.linalg.norm(yR - y_full) / np.linalg.norm(y_full))
        out_vnme = float(np.sum((yR - y_full) ** 2) / denom_vnme)
        assert coeff_err <= prev_coeff + 1e-14
        prev_coeff = coeff_err
        rank_rows.append({
            "R": R,
            "fraction_exact_channels": R / exact_rank,
            "coefficient_relative_frobenius_error": coeff_err,
            "coefficient_energy_retained": 1.0 - coeff_err**2,
            "T1b_output_relative_frobenius_error": out_rel,
            "T1b_output_VNME": out_vnme,
        })
    assert rank_rows[-1]["coefficient_relative_frobenius_error"] < 1e-14
    assert rank_rows[-1]["T1b_output_relative_frobenius_error"] < 2e-14
    _write_csv(outdir / "rank_curve.csv", rank_rows)

    # A reproducible r=32 score target for the detector-form screen.  PCA is
    # fitted only on valid training tokens, matching the fixed-PCA convention
    # used elsewhere in the paper.  The detector experiment fits the Hermitian
    # part because a single monochromatic square-law bank with real signed
    # recombination spans Hermitian forms.
    Htr = cache["H"][cache["idx_train"]].astype(np.float64)
    mtr = cache["mask"][cache["idx_train"]]
    toks = Htr.reshape(-1, Htr.shape[-1])[mtr.reshape(-1)]
    toks -= toks.mean(axis=0, keepdims=True)
    cov = toks.T @ toks / max(len(toks) - 1, 1)
    ew, P = np.linalg.eigh(cov)
    P = P[:, np.argsort(ew)[::-1][:32]]
    target_directed = P.T @ A @ P
    target_hermitian = 0.5 * (target_directed + target_directed.T)
    savemat(outdir / "target_score_r32.mat", {
        "P_pca32": P,
        "target_directed_r32": target_directed,
        "target_hermitian_r32": target_hermitian,
    })

    cumulative = np.cumsum(coeff_energy) / coeff_total
    energy_counts = {
        f"R_{pct}": int(np.searchsorted(cumulative, pct / 100) + 1)
        for pct in (90, 95, 99)
    }

    collision_rows = []
    for T in T_GRID:
        plans = {
            "uniform": list(range(T)),
            "sidon": _best_sidon(T),
        }
        for name, carriers in plans.items():
            m = _multiplicity_single_grid(carriers)
            assert np.all(m >= T)
            collision_rows.append({
                "T": T,
                "plan": name,
                "span_units": max(carriers) - min(carriers),
                "mean_multiplicity": float(m.mean()),
                "worst_multiplicity": int(m.max()),
                "mean_count_purity": float(np.mean(T / m)),
                "worst_count_purity": float(T / m.max()),
            })
        sidon = plans["sidon"]
        m = _multiplicity_dual_grid(sidon)
        assert np.all(m == T), "dual-grid construction did not isolate b=c"
        span = (max(sidon) - min(sidon)) * ((max(sidon) - min(sidon)) + 1)
        collision_rows.append({
            "T": T,
            "plan": "role-routed dual grid",
            "span_units": span,
            "mean_multiplicity": float(m.mean()),
            "worst_multiplicity": int(m.max()),
            "mean_count_purity": 1.0,
            "worst_count_purity": 1.0,
        })
    _write_csv(outdir / "collision_curve.csv", collision_rows)

    summary = {
        "experiment": "T6_native_primitives",
        "status": "ran",
        "checkpoint": MODEL_ID,
        "layer": 1,
        "head": 0,
        "rank_A": rank_A,
        "rank_B": rank_B,
        "exact_separable_rank": exact_rank,
        "coefficient_energy_counts": energy_counts,
        "validation": {
            "kronecker_frobenius_identity_relative_error": kron_norm_rel,
            "full_expansion_vs_cached_T1b_relative_error": full_match,
            "full_rank_output_relative_error": rank_rows[-1]["T1b_output_relative_frobenius_error"],
            "dual_grid_multiplicity_equals_T": True,
        },
        "interpretation": {
            "rank_curve": "optimal coefficient truncation under the theorem's flattening, evaluated on the bias-free unnormalised attention output",
            "collision_curve": "exact integer-frequency count; amplitudes and overlap coefficients are not assumed",
            "dual_grid": "requires Q role routing and a Q grid scaled beyond the K/V span; it exchanges collision purity for occupied bandwidth",
        },
    }
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    print("\nRank checkpoints:")
    for r in rank_rows:
        print(f"  R={r['R']:4d}  coeff={r['coefficient_relative_frobenius_error']:.4f}  output={r['T1b_output_relative_frobenius_error']:.4f}")
    print("\nCollision screen:")
    for r in collision_rows:
        print(f"  T={r['T']:2d} {r['plan']:<22s} worst={r['worst_multiplicity']:5d} purity={r['worst_count_purity']:.4f} span={r['span_units']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
