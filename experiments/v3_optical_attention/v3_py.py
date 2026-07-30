"""Shared output-contract helpers for the v3 Python experiments.

Mirrors v3_write_outputs.m / v3_provenance.m so a Python experiment emits the
same four artefacts (data.csv, summary.json, raw.mat, fig_*.pdf/png) with the
same provenance block.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

# ── paths ────────────────────────────────────────────────────────────────
HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent                       # Indoor Experiment/
RESULTS_ROOT = (REPO_ROOT.parent / "D2NN LLM" / "paper" / "v3_results").resolve()

ENGINE_FILES = [
    REPO_ROOT / "room_editor" / "asm_propagate.m",
    REPO_ROOT / "room_editor" / "d2nn_forward.m",
    REPO_ROOT / "room_editor" / "d2nn_forward_new.m",
    REPO_ROOT / "room_editor" / "d2nn_detector.m",
    REPO_ROOT / "train" / "physics.py",
]

# ── STANDARDS.md constants ───────────────────────────────────────────────
FC_GHZ = 28.0
LAMBDA_MM = 3e8 / 28e9 * 1e3
DX_MM = LAMBDA_MM / 2
N_AP = 32
M_CELL = N_AP * N_AP
SEED_DEFAULT = 20260729


def resolve_device() -> str:
    """Device for round-2 torch work.

    Round 2's R1/R2/R4 are batched-FFT and small-training workloads that run
    ~30x faster on a GPU. Honour V3_DEVICE if set, else use cuda when present.
    The physics is identical either way -- the ASM kernel is the same code --
    but complex64 reductions can differ in the last bits, so anything that
    compares against MATLAB keeps its own explicit parity gate.
    """
    import os
    d = os.environ.get("V3_DEVICE")
    if d:
        return d
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


DEVICE = resolve_device()


def _git(repo: Path, *args) -> str:
    """Best-effort git query; returns '' if the repo is not a working tree."""
    import subprocess
    try:
        out = subprocess.run(["git", "-C", str(repo), *args],
                             capture_output=True, text=True, timeout=30)
        return out.stdout.strip() if out.returncode == 0 else ""
    except Exception:
        return ""


def provenance() -> dict:
    """Same provenance block as the MATLAB side.

    Round 2: both repos were `git init`-ed and committed, so `git_commit` is now
    a real sha (round 1 had to record "not_a_git_repository"). The SHA-256 over
    the engine sources is kept alongside it -- it is the finer-grained anchor,
    since it changes only when the physics actually changes.
    `git_dirty` flags uncommitted edits at run time, which matters more than the
    sha itself for reproducibility.
    """
    h = hashlib.sha256()
    hashed = []
    for f in ENGINE_FILES:
        if f.exists():
            h.update(f.read_bytes())
            hashed.append(str(f.relative_to(REPO_ROOT)).replace("\\", "/"))
    sha = _git(REPO_ROOT, "rev-parse", "HEAD") or "not_a_git_repository"
    dirty = bool(_git(REPO_ROOT, "status", "--porcelain"))
    return {
        "git_commit": sha,
        "git_dirty": dirty,
        "git_commit_paper_repo": _git(RESULTS_ROOT, "rev-parse", "HEAD")
                                 or "not_a_git_repository",
        "engine_source_sha256": h.hexdigest(),
        # Only the files ACTUALLY present are hashed, and only those are listed.
        # This matters when running from the Colab bundle, which ships
        # train/physics.py but none of the MATLAB engine files -- there the
        # digest is sha256(physics.py) alone and would otherwise be silently
        # incomparable with a local run that hashes all five.
        "engine_source_files_hashed": hashed,
        "engine_source_files_expected": [
            str(f.relative_to(REPO_ROOT)).replace("\\", "/") for f in ENGINE_FILES],
        "engine_source_files_missing": [
            str(f.relative_to(REPO_ROOT)).replace("\\", "/")
            for f in ENGINE_FILES if not f.exists()],
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "platform": platform.platform(),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        v = float(o)
        return v if np.isfinite(v) else None
    if isinstance(o, np.ndarray):
        return [_jsonable(x) for x in o.tolist()]
    if isinstance(o, (list, tuple)):
        return [_jsonable(x) for x in o]
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def write_outputs(exp_dir_name: str, summary: dict, df=None, raw: dict | None = None) -> Path:
    """Emit the four mandated artefacts. Nothing may live only in raw.mat."""
    out_dir = RESULTS_ROOT / exp_dir_name
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = dict(summary)
    summary.update(provenance())
    (out_dir / "summary.json").write_text(
        json.dumps(_jsonable(summary), indent=2), encoding="utf-8")

    if df is not None:
        df.to_csv(out_dir / "data.csv", index=False)

    if raw:
        from scipy.io import savemat
        savemat(str(out_dir / "raw.mat"),
                {k: v for k, v in raw.items() if v is not None},
                do_compression=True)

    print(f"[v3] wrote {out_dir}")
    return out_dir


def savefig(fig, out_dir: Path, name: str) -> None:
    """fig_<name>.pdf + fig_<name>.png at 200 dpi."""
    fig.savefig(out_dir / f"fig_{name}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"fig_{name}.png", dpi=200, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)


# ── analysis primitives shared by X4 / X4b / X5 ──────────────────────────
def participation_ratio(lam: np.ndarray) -> float:
    """Effective rank (Sum lam)^2 / Sum lam^2. lam must be non-negative."""
    lam = np.asarray(lam, dtype=float)
    lam = lam[lam > 0]
    if lam.size == 0:
        return 0.0
    return float(lam.sum() ** 2 / (lam ** 2).sum())


def components_for_variance(lam: np.ndarray, frac: float) -> int:
    """Smallest #components capturing `frac` of total variance."""
    lam = np.sort(np.asarray(lam, dtype=float))[::-1]
    lam = np.clip(lam, 0, None)
    tot = lam.sum()
    if tot <= 0:
        return 0
    return int(np.searchsorted(np.cumsum(lam) / tot, frac) + 1)


def pca_spectrum(X: np.ndarray) -> np.ndarray:
    """Eigenvalues of the covariance of rows of X (n_samples x n_features),
    computed via SVD of the centred matrix. Returns descending, length
    min(n-1, d)."""
    Xc = X - X.mean(axis=0, keepdims=True)
    n = Xc.shape[0]
    s = np.linalg.svd(Xc, compute_uv=False)
    return (s ** 2) / max(n - 1, 1)


class CovAccumulator:
    """Streaming (chunked) sample covariance.

    Needed because the honest measurement of a d = r^2 dimensional state
    covariance requires n >> d samples, and holding n x d in memory at
    r = 64 (d = 4096) is not practical. Accumulates sum(x) and sum(x x^T)
    chunk by chunk instead; cost is n*d^2 BLAS flops, which is far cheaper
    than an SVD of the tall matrix.
    """

    def __init__(self, d: int):
        self.d = d
        self.n = 0
        self._s = np.zeros(d, dtype=np.float64)
        self._o = np.zeros((d, d), dtype=np.float64)

    def add(self, X: np.ndarray) -> None:
        X = np.asarray(X, dtype=np.float64)
        self.n += X.shape[0]
        self._s += X.sum(axis=0)
        self._o += X.T @ X

    def cov(self) -> np.ndarray:
        mu = self._s / self.n
        S = (self._o - self.n * np.outer(mu, mu)) / (self.n - 1)
        return (S + S.T) / 2

    def eigh(self):
        """(eigenvalues descending, eigenvectors as columns)."""
        w, V = np.linalg.eigh(self.cov())
        idx = np.argsort(w)[::-1]
        return np.clip(w[idx], 0, None), V[:, idx]


def debiased_participation_ratio(S: np.ndarray, n: int) -> float:
    """Finite-sample-corrected effective rank of a covariance matrix.

    The raw participation ratio (tr S)^2 / tr(S^2) of a SAMPLE covariance is
    biased DOWNWARD by O(d/n): for a white population of dimension d it
    converges to d/(1 + d/n), not d. At n = 4000, d = 4096 that is a factor
    of ~2 -- large enough to masquerade as a violation of the Kronecker
    prediction when nothing is wrong.

    Uses Srivastava's unbiased estimators of tr(Sigma)/d and tr(Sigma^2)/d:
        a1 = tr(S)/d
        a2 = n^2/((n-1)(n+2)) * [ tr(S^2)/d - (tr S)^2/(d n) ]
    so that PR = (d a1)^2 / (d a2) = d a1^2 / a2.
    Reduces to d for a white population, as it must.

    Reference: Srivastava, M.S. (2005), "Some tests concerning the covariance
    matrix in high dimensional data", J. Japan Statist. Soc. 35(2), 251-272.
    """
    d = S.shape[0]
    tr1 = float(np.trace(S))
    tr2 = float(np.sum(S * S.T).real)          # tr(S^2) for symmetric S
    a1 = tr1 / d
    a2 = (n ** 2) / ((n - 1) * (n + 2)) * (tr2 / d - tr1 ** 2 / (d * n))
    if a2 <= 0:
        return float("nan")
    return float(d * a1 ** 2 / a2)


# ── round-2: repeats, uncertainty, pre-registered falsifiers ─────────────
def mean_ci(x, alpha: float = 0.05) -> tuple[float, float, float]:
    """(mean, ci_lo, ci_hi) for a sample of per-seed results.

    Uses Student-t rather than a normal quantile because round 2 runs ~5 seeds,
    where the normal approximation is noticeably too tight. For n < 2 the
    interval is undefined and returned as NaN rather than zero-width -- a
    zero-width CI on a single run is exactly the false precision round 2 exists
    to remove.
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = x.size
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    m = float(x.mean())
    if n < 2:
        return m, float("nan"), float("nan")
    from scipy import stats
    se = x.std(ddof=1) / np.sqrt(n)
    h = float(stats.t.ppf(1 - alpha / 2, n - 1) * se)
    return m, m - h, m + h


def geo_mean_ci(x, alpha: float = 0.05) -> tuple[float, float, float]:
    """Geometric mean with a log-space CI, for strictly positive, skewed
    quantities.

    Needed because a plain t-interval on something like the coefficient
    amplification ||m||/||S|| -- which spans orders of magnitude across seeds --
    can put the lower bound BELOW ZERO, which is not a possible value. Working
    in log10 and exponentiating keeps the interval inside the support.
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x) & (x > 0)]
    if x.size == 0:
        return float("nan"), float("nan"), float("nan")
    m, lo, hi = mean_ci(np.log10(x), alpha)
    return float(10 ** m), float(10 ** lo), float(10 ** hi)


def agg_seeds(df, group_cols, value_cols, alpha: float = 0.05, log_cols=()):
    """Collapse a per-seed long table to mean +/- CI, keeping n_seeds.

    Returns a tidy frame with `<col>_mean`, `<col>_ci_lo`, `<col>_ci_hi` and
    `n_seeds`, so `data.csv` can carry both the per-seed rows and the
    aggregate without a second schema.

    Columns named in `log_cols` are aggregated geometrically (see
    `geo_mean_ci`); everything else uses the arithmetic t-interval.
    """
    import pandas as pd
    out = []
    for key, g in df.groupby(group_cols, dropna=False):
        rec = dict(zip(group_cols if isinstance(group_cols, list) else [group_cols],
                       key if isinstance(key, tuple) else (key,)))
        rec["n_seeds"] = int(g["seed"].nunique()) if "seed" in g else len(g)
        for c in value_cols:
            f = geo_mean_ci if c in log_cols else mean_ci
            m, lo, hi = f(g[c].values, alpha)
            rec[f"{c}_mean"], rec[f"{c}_ci_lo"], rec[f"{c}_ci_hi"] = m, lo, hi
        out.append(rec)
    return pd.DataFrame(out)


def ci_overlap(a: tuple, b: tuple) -> bool:
    """Do two (lo, hi) intervals overlap? Used to state comparisons honestly
    rather than ranking point estimates."""
    (alo, ahi), (blo, bhi) = a, b
    if not all(np.isfinite([alo, ahi, blo, bhi])):
        return True          # unknown -> refuse to claim separation
    return not (ahi < blo or bhi < alo)


class Falsifier:
    """Pre-registered falsifier, recorded BEFORE the experiment runs.

    Usage:
        f = Falsifier("optimised stack fails to beat random by >=2x on "
                      "effective rank, OR X3b 8-bit error stays above 0.5")
        ...
        f.evaluate(triggered=<bool>, evidence="...")
        summary["falsifier"] = f.text
        summary["falsifier_triggered"] = f.triggered

    `text` is frozen at construction; `evaluate` refuses to alter it. This is
    deliberate -- the whole value of a pre-registered falsifier is that it
    cannot be softened once the numbers are in.
    """

    def __init__(self, text: str):
        self._text = text
        self._triggered = None
        self._evidence = ""

    @property
    def text(self) -> str:
        return self._text

    @property
    def triggered(self):
        return self._triggered

    @property
    def evidence(self) -> str:
        return self._evidence

    def evaluate(self, triggered: bool, evidence: str) -> None:
        if self._triggered is not None:
            raise RuntimeError("falsifier already evaluated; refusing to re-decide")
        self._triggered = bool(triggered)
        self._evidence = evidence
        print(f"[falsifier] {'TRIGGERED' if triggered else 'not triggered'}: {evidence}")


# ── round 3: bounded-quantity CIs and dictionary throughput ──────────────
def logit_ci(x, alpha: float = 0.05, n_trials: int | None = None) -> tuple[float, float, float]:
    """(mean, lo, hi) for a quantity bounded in (0, 1), via a logit transform.

    A t-interval on a bounded quantity can leave the support -- round 2's tuned
    `full` accuracy printed a 95% upper bound of 1.0135, which is not a possible
    accuracy. Averaging in logit space and mapping back keeps the interval
    inside (0, 1). Values are clipped away from the endpoints by half a count so
    a perfect 1.000 does not send the transform to infinity.
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = x.size
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    # Clip half a TRIAL away from the endpoint, not half a seed. Round 3's
    # R11 evaluated 4096 episodes per run, so the resolution is 1/4096, but the
    # old eps = 1/(2n*100) with n=5 seeds clipped at 1e-3 and printed a true
    # 1.0000 as 0.9990 with a zero-width interval -- which hid the fact that
    # 91% of runs were at ceiling. Pass n_trials to clip at the real resolution.
    eps = 1.0 / (2 * (n_trials if n_trials else max(n, 2) * 100))
    xc = np.clip(x, eps, 1 - eps)
    z = np.log(xc / (1 - xc))
    m, lo, hi = mean_ci(z, alpha)
    inv = lambda t: float(1 / (1 + np.exp(-t)))
    return inv(m), (inv(lo) if np.isfinite(lo) else float("nan")), \
           (inv(hi) if np.isfinite(hi) else float("nan"))


def dict_metrics(D, A=None, B=None, r=None, M_cell=None) -> dict:
    """The throughput/conditioning block round 3 requires on every dictionary.

    `throughput_B = ||B||_F^2 / r` and `throughput_A = ||A||_F^2 / M_cell` are
    the quantities a lossless simulation does not charge for: a mask set can buy
    low coherence by scattering modal energy out of the aperture, and neither
    effective rank nor coherence (both scale-invariant) will show it.
    """
    s = np.linalg.svd(D, compute_uv=False)
    lam = s ** 2
    tol = max(D.shape) * np.finfo(float).eps * s[0]
    k = int((s > tol).sum())
    Dn = D / np.linalg.norm(D, axis=0, keepdims=True)
    G = np.abs(Dn.conj().T @ Dn)
    np.fill_diagonal(G, 0.0)
    out = dict(
        D_frob_sq=float(np.linalg.norm(D) ** 2),
        sigma_min=float(s[k - 1]), sigma_max=float(s[0]),
        cond=float(s[0] / s[k - 1]), rank=k,
        pinv_frob=float(np.sqrt((1.0 / s[:k] ** 2).sum())),
        effective_rank=float(lam.sum() ** 2 / (lam ** 2).sum()),
        coherence=float(G.max()))
    if r:
        out["pinv_frob_over_r"] = out["pinv_frob"] / r
        out["throughput_floor"] = r / np.sqrt(out["D_frob_sq"])
    if A is not None and M_cell:
        out["throughput_A"] = float(np.linalg.norm(A) ** 2 / M_cell)
    if B is not None and r:
        out["throughput_B"] = float(np.linalg.norm(B) ** 2 / r)
    return out
