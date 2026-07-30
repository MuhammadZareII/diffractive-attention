"""X4 -- Effective rank of the context state.  DECISIVE.

Question. S = A diag(m) B spans a fixed M-dimensional subspace of the r x r
matrix space. Is the real context state low-rank enough to live there?

Pure linear algebra -- no wave optics -- but it decides v3's central parameter.

The context state of a linear-attention block after T tokens is

    S_T = sum_j  phi(k_j) v_j^T                (r x r)

We build ensembles of such states over many random prompts, diagonalise the
covariance of vec(S), and report the effective rank and M_90 / M_95 / M_99.

ANALYTIC PREDICTION TESTED HERE. If phi(k) and v are independent and both
zero-mean, then vec(S) = sum_j (v_j kron phi_j) has

    Cov(vec S) = T * (Sigma_v  kron  Sigma_phi)

so the state eigenvalues are the OUTER PRODUCT of the two marginal spectra and
the effective rank is the PRODUCT of the marginal participation ratios,
rho_phi * rho_v. This script verifies that, then breaks it deliberately in the
two ways a real model breaks it:
  - a positive feature map (elu+1) makes phi(k) non-zero-mean;
  - k and v derived from the SAME token embedding makes them correlated.

FINITE-SAMPLE BIAS -- read before interpreting any number here.
The raw participation ratio of a SAMPLE covariance is biased downward by
O(d/n) with d = r^2: for a white population it converges to d/(1 + d/n), not
d. A first version of this script used n = 4000 at r = 64 (d = 4096) and
reported an effective rank of 2022 against a Kronecker prediction of 4096 --
a factor of 2 that looks like a violated prediction but is pure sampling bias.
Two things are done about it:
  (1) n is raised well above d by streaming the covariance (v3_py.CovAccumulator)
      instead of holding n x d in memory;
  (2) the effective rank is also reported with Srivastava's unbiased
      correction (`effective_rank_debiased`).
The SAME bias inflates the leading eigenvalues and so makes M_90/M_95/M_99
look SMALLER than the truth -- i.e. it flatters the architecture. Any M_99
that is already close to r^2 under this bias is a conservative statement.

REAL ACTIVATIONS. The architectural conclusion must rest on real key/value
activations from a pretrained transformer. `transformers` is not installed
here, so that arm runs in colab_X4_X4b_real_activations.ipynb, which writes
data_real.csv into this directory. Everything below is the synthetic
machinery-validation arm, labelled source='synthetic' in data.csv.

Run:  python run_X4_context_rank.py
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

import v3_py as V


# ── ensemble definitions ─────────────────────────────────────────────────
def _powerlaw_cov(d: int, alpha: float, rng) -> np.ndarray:
    lam = (np.arange(1, d + 1, dtype=float)) ** (-alpha)
    lam = lam / lam.sum() * d
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    return (Q * lam) @ Q.T


def feature_map(k: np.ndarray, kind: str) -> np.ndarray:
    if kind == "identity":
        return k
    if kind == "elu1":                      # standard linear-attention map
        return np.where(k > 0, k + 1.0, np.exp(np.clip(k, -30, 0)))
    raise ValueError(kind)


class Ensemble:
    """Fixed-parameter generator so every chunk is drawn from the SAME
    population (the projection matrices / covariances must not be re-drawn
    per chunk, or the accumulated covariance is meaningless)."""

    def __init__(self, kind: str, r: int, fmap: str, rng):
        self.kind, self.r, self.fmap, self.rng = kind, r, fmap, rng
        if kind == "correlated":
            self.Lk = np.linalg.cholesky(_powerlaw_cov(r, 1.0, rng) + 1e-9 * np.eye(r))
            self.Lv = np.linalg.cholesky(_powerlaw_cov(r, 1.5, rng) + 1e-9 * np.eye(r))
        elif kind == "kv_coupled":
            self.d_model = 4 * r
            self.Wk = rng.standard_normal((self.d_model, r)) / np.sqrt(self.d_model)
            self.Wv = rng.standard_normal((self.d_model, r)) / np.sqrt(self.d_model)

    def chunk(self, n: int, T: int):
        r, rng = self.r, self.rng
        if self.kind == "iid_gaussian":
            Kk = rng.standard_normal((n, T, r))
            Vv = rng.standard_normal((n, T, r))
        elif self.kind == "correlated":
            Kk = rng.standard_normal((n, T, r)) @ self.Lk.T
            Vv = rng.standard_normal((n, T, r)) @ self.Lv.T
        elif self.kind == "kv_coupled":
            Z = rng.standard_normal((n, T, self.d_model))
            Kk = Z @ self.Wk
            Vv = Z @ self.Wv
        else:
            raise ValueError(self.kind)
        Phi = feature_map(Kk, self.fmap)
        # S = sum_j phi_j v_j^T  -> batched matmul (BLAS), not einsum
        S = np.matmul(np.transpose(Phi, (0, 2, 1)), Vv)      # (n, r, r)
        return S, Phi, Vv


def _vec_fortran(S: np.ndarray, r: int) -> np.ndarray:
    """vec(S) in column-major order, matching MATLAB's S(:)."""
    return np.transpose(S, (0, 2, 1)).reshape(S.shape[0], r * r)


def measure(kind: str, r: int, fmap: str, T: int, n_total: int, chunk: int,
            rng, want_vectors: bool = False):
    ens = Ensemble(kind, r, fmap, rng)
    d = r * r
    acc = V.CovAccumulator(d)
    acc_p = V.CovAccumulator(r)
    acc_v = V.CovAccumulator(r)

    done = 0
    while done < n_total:
        c = min(chunk, n_total - done)
        S, Phi, Vv = ens.chunk(c, T)          # S: (c, r, r)
        acc.add(_vec_fortran(S, r))
        acc_p.add(Phi.reshape(-1, r))
        acc_v.add(Vv.reshape(-1, r))
        done += c

    lam, Vecs = acc.eigh()
    Sig = acc.cov()
    lam_p, _ = acc_p.eigh()
    lam_v, _ = acc_v.eigh()

    rho_p = V.debiased_participation_ratio(acc_p.cov(), acc_p.n)
    rho_v = V.debiased_participation_ratio(acc_v.cov(), acc_v.n)
    lam_pred = np.sort(np.outer(lam_v, lam_p).ravel())[::-1]

    out = dict(
        lam=lam, lam_pred=lam_pred,
        eff_rank=V.participation_ratio(lam),
        eff_rank_debiased=V.debiased_participation_ratio(Sig, acc.n),
        rho_phi=rho_p, rho_v=rho_v, rho_product=rho_p * rho_v,
        M90=V.components_for_variance(lam, 0.90),
        M95=V.components_for_variance(lam, 0.95),
        M99=V.components_for_variance(lam, 0.99),
        n=acc.n,
    )
    if want_vectors:
        out["U"] = Vecs[:, :min(512, Vecs.shape[1])]
    return out


def selfcheck(rng):
    """White Gaussian: the debiased effective rank must return d, the raw one
    must not. Printed so the correction is visibly doing its job."""
    d, n = 256, 1000
    X = rng.standard_normal((n, d))
    acc = V.CovAccumulator(d)
    acc.add(X)
    lam, _ = acc.eigh()
    raw = V.participation_ratio(lam)
    deb = V.debiased_participation_ratio(acc.cov(), n)
    print(f"[X4][selfcheck] white d={d} n={n}: raw PR={raw:7.1f}  "
          f"debiased PR={deb:7.1f}  (truth {d})")
    return raw, deb


def main(seed: int = V.SEED_DEFAULT):
    t0 = time.time()
    rng = np.random.default_rng(seed)

    sc_raw, sc_deb = selfcheck(rng)

    r_list = [16, 32, 64]
    ensembles = ["iid_gaussian", "correlated", "kv_coupled"]
    fmaps = ["identity", "elu1"]
    T_ref = 64
    CHUNK = 1000

    rows, raw, subspaces = [], {}, {}

    # ── main sweep: n >> d, at the reference context length ──────────────
    for r in r_list:
        d = r * r
        n_main = max(20000, 12 * d)          # >= 12 d keeps the O(d/n) bias small
        for ens in ensembles:
            for fmap in fmaps:
                want = (fmap == "elu1")
                m = measure(ens, r, fmap, T_ref, n_main, CHUNK, rng, want_vectors=want)
                rows.append(dict(
                    experiment="X4", ensemble=ens, feature_map=fmap, r=r,
                    r_squared=d, context_length=T_ref, n_prompts=m["n"],
                    n_over_d=m["n"] / d,
                    effective_rank=m["eff_rank"],
                    effective_rank_debiased=m["eff_rank_debiased"],
                    rho_phi=m["rho_phi"], rho_v=m["rho_v"],
                    rho_product_predicted=m["rho_product"],
                    rank_rel_err_vs_kron=abs(m["eff_rank_debiased"] - m["rho_product"])
                    / max(m["rho_product"], 1e-12),
                    M_90=m["M90"], M_95=m["M95"], M_99=m["M99"],
                    M_90_over_r_squared=m["M90"] / d,
                    M_99_over_r_squared=m["M99"] / d,
                    source="synthetic", sweep="main",
                ))
                print(f"[X4] r={r:3d} {ens:14s} {fmap:8s} n={m['n']:6d} (n/d={m['n']/d:5.1f})  "
                      f"effrank={m['eff_rank']:8.1f} deb={m['eff_rank_debiased']:8.1f}  "
                      f"pred={m['rho_product']:8.1f}  "
                      f"M90={m['M90']:5d} ({m['M90']/d:5.1%})  M99={m['M99']:5d} ({m['M99']/d:5.1%})")
                if want:
                    k = f"{ens}_r{r}"
                    raw[f"lam_{k}"] = m["lam"]
                    raw[f"lam_pred_{k}"] = m["lam_pred"]
                    subspaces[f"U_{k}"] = m["U"]
                    subspaces[f"lam_{k}"] = m["lam"][:m["U"].shape[1]]

    # ── context-length sweep (smaller n; only to show T-independence) ────
    for T in [8, 64, 512]:
        for ens in ensembles:
            r = 32
            d = r * r
            n_T = 8000
            m = measure(ens, r, "elu1", T, n_T, CHUNK, rng)
            rows.append(dict(
                experiment="X4", ensemble=ens, feature_map="elu1", r=r,
                r_squared=d, context_length=T, n_prompts=m["n"], n_over_d=m["n"] / d,
                effective_rank=m["eff_rank"], effective_rank_debiased=m["eff_rank_debiased"],
                rho_phi=m["rho_phi"], rho_v=m["rho_v"],
                rho_product_predicted=m["rho_product"],
                rank_rel_err_vs_kron=abs(m["eff_rank_debiased"] - m["rho_product"])
                / max(m["rho_product"], 1e-12),
                M_90=m["M90"], M_95=m["M95"], M_99=m["M99"],
                M_90_over_r_squared=m["M90"] / d, M_99_over_r_squared=m["M99"] / d,
                source="synthetic", sweep="context_length",
            ))
            print(f"[X4][T] r=32 {ens:14s} T={T:4d}  effrank_deb={m['eff_rank_debiased']:8.1f}  "
                  f"M99={m['M99']:5d}")

    df = pd.DataFrame(rows)
    out_dir = V.RESULTS_ROOT / "X4_context_rank"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── subspace export for X3a.5 (MATLAB-readable, column-major vec) ────
    from scipy.io import savemat
    savemat(str(out_dir / "x4_subspace.mat"),
            {**subspaces, "r_list": np.array(r_list),
             "note": "columns of U_<ensemble>_r<r> span the context-state subspace "
                     "in vec(S) coordinates, COLUMN-MAJOR (MATLAB S(:)) ordering; "
                     "lam_<ensemble>_r<r> are the matching variances."},
            do_compression=True)

    # ── figures ──────────────────────────────────────────────────────────
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    for ax, ens in zip(axes, ensembles):
        for r in r_list:
            k = f"{ens}_r{r}"
            if f"lam_{k}" not in raw:
                continue
            lam, lp = raw[f"lam_{k}"], raw[f"lam_pred_{k}"]
            p = ax.semilogy(lam / lam[0], lw=1.6, label=f"measured r={r}")
            ax.semilogy(lp / lp[0], "--", lw=1.1, color=p[0].get_color(),
                        label=f"Kronecker r={r}")
        ax.set_title(ens); ax.set_xlabel("component index")
        ax.grid(alpha=.3); ax.set_xlim(0, 400)
    axes[0].set_ylabel("normalised eigenvalue"); axes[0].set_ylim(1e-8, 2)
    axes[-1].legend(fontsize=7, ncol=2)
    fig.suptitle("X4: context-state PCA spectrum vs Kronecker prediction "
                 "(synthetic, elu+1 feature map, T=64)")
    V.savefig(fig, out_dir, "pca_spectrum_vs_kronecker")

    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    mk = {"iid_gaussian": "o", "correlated": "s", "kv_coupled": "^"}
    for ens in ensembles:
        sub = df[(df.sweep == "main") & (df.ensemble == ens) &
                 (df.feature_map == "elu1")].sort_values("r")
        ax.plot(sub.r, sub.M_99, "-" + mk[ens], label=f"{ens}  $M_{{99}}$")
        ax.plot(sub.r, sub.M_90, "--" + mk[ens], alpha=.55, label=f"{ens}  $M_{{90}}$")
    rr = np.array(r_list)
    ax.plot(rr, rr ** 2, "k-", lw=2, label="$r^2$  (kill criterion)")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks(rr)
    ax.set_xticklabels([str(x) for x in rr])
    ax.set_xlabel("r"); ax.set_ylabel("components required")
    ax.set_title("X4: components needed for 90% / 99% of context-state variance")
    ax.grid(alpha=.3); ax.legend(fontsize=8)
    V.savefig(fig, out_dir, "M99_vs_r")

    # ── headline scalars ─────────────────────────────────────────────────
    res = {"selfcheck_white_PR_raw": sc_raw, "selfcheck_white_PR_debiased": sc_deb,
           "selfcheck_white_truth": 256}
    for ens in ensembles:
        for r in r_list:
            p = df[(df.sweep == "main") & (df.ensemble == ens) & (df.r == r) &
                   (df.feature_map == "elu1")].iloc[0]
            res[f"M90_{ens}_r{r}"] = int(p.M_90)
            res[f"M99_{ens}_r{r}"] = int(p.M_99)
            res[f"M90_over_r2_{ens}_r{r}"] = float(p.M_90_over_r_squared)
            res[f"M99_over_r2_{ens}_r{r}"] = float(p.M_99_over_r_squared)
            res[f"eff_rank_debiased_{ens}_r{r}"] = float(p.effective_rank_debiased)
            res[f"kron_rank_rel_err_{ens}_r{r}"] = float(p.rank_rel_err_vs_kron)

    summary = dict(
        experiment="X4_context_rank",
        status="ran_synthetic_only",
        config=dict(r_list=r_list, ensembles=ensembles, feature_maps=fmaps,
                    T_reference=T_ref, context_lengths=[8, 64, 512],
                    n_main_rule="max(20000, 12 * r^2)", chunk=CHUNK, seed=seed),
        results=res,
        units={"M_90": "dimensionless (count)", "M_95": "dimensionless (count)",
               "M_99": "dimensionless (count)",
               "effective_rank_debiased": "dimensionless (participation ratio)",
               "M99_over_r2": "dimensionless (fraction)"},
        runtime_s=time.time() - t0,
        notes=(
            "SYNTHETIC ARM ONLY -- machinery validation, not an architectural "
            "conclusion. The real-activation arm required for any model-level "
            "claim runs in colab_X4_X4b_real_activations.ipynb. "
            "Effective rank is reported both raw and with Srivastava's "
            "finite-sample correction; the raw value is biased DOWN by O(r^2/n) "
            "and the same bias makes M_90/M_95/M_99 look SMALLER than the truth, "
            "so any M_99 already near r^2 is a conservative statement. "
            "The Kronecker prediction Cov(vec S) = Sigma_v kron Sigma_phi is exact "
            "only for independent zero-mean phi and v; ensemble='kv_coupled' and "
            "feature_map='elu1' are the two deliberate violations."),
    )

    V.write_outputs("X4_context_rank", summary, df, raw)
    print(f"[X4] done in {time.time()-t0:.1f} s")
    return df


if __name__ == "__main__":
    main()
