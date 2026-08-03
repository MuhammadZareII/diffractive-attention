"""Held-out metrics.

Never report raw MSE -- it is not comparable across models with different
output scales. Everything here is scale-free.
"""

from __future__ import annotations

import numpy as np


def evaluate(y_true: np.ndarray, y_pred: np.ndarray, y_train_mean: np.ndarray) -> dict:
    """All held-out metrics for one (teacher, student, rank, seed) cell.

    Parameters
    ----------
    y_true, y_pred : (N, D)
    y_train_mean : (D,)
        Mean of the *training* targets. VNME is normalised against the mean
        predictor, and that predictor must be the one S0 actually fits -- using
        the test mean would give the baseline information it does not have.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    y_train_mean = np.asarray(y_train_mean, dtype=np.float64).reshape(1, -1)

    resid = y_true - y_pred
    sse = float(np.sum(resid**2))

    # NMSE: against the energy of the target itself.
    denom_energy = float(np.sum(y_true**2))
    nmse = sse / denom_energy if denom_energy > 0 else np.nan

    # VNME: against the mean predictor fitted on train. This is the quantity
    # S0 pins to 1.0 by construction.
    denom_var = float(np.sum((y_true - y_train_mean) ** 2))
    vnme = sse / denom_var if denom_var > 0 else np.nan

    r2 = 1.0 - vnme if np.isfinite(vnme) else np.nan

    # Per output coordinate, against that coordinate's train mean.
    sse_c = np.sum(resid**2, axis=0)
    var_c = np.sum((y_true - y_train_mean) ** 2, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        r2_coord = 1.0 - sse_c / var_c
    r2_coord = np.where(var_c > 0, r2_coord, np.nan)

    # Cosine similarity, per sample then averaged.
    nt = np.linalg.norm(y_true, axis=1)
    npd = np.linalg.norm(y_pred, axis=1)
    ok = (nt > 0) & (npd > 0)
    cos = np.full(y_true.shape[0], np.nan)
    cos[ok] = np.sum(y_true[ok] * y_pred[ok], axis=1) / (nt[ok] * npd[ok])

    return {
        "nmse": nmse,
        "vnme": vnme,
        "r2": r2,
        "r2_coord_min": float(np.nanmin(r2_coord)),
        "r2_coord_median": float(np.nanmedian(r2_coord)),
        "r2_coord_max": float(np.nanmax(r2_coord)),
        "cosine": float(np.nanmean(cos)),
        "cosine_median": float(np.nanmedian(cos)),
        "n_eval": int(y_true.shape[0]),
        "_r2_coord": r2_coord,  # not written to CSV; kept for optional detail files
    }


def logit_ci(values: np.ndarray, alpha: float = 0.05) -> tuple[float, float, float]:
    """95% CI on a bounded quantity via the logit transform.

    Project convention: a t-interval on a bounded quantity exceeded 1.0 in an
    earlier pass, so bounded statistics use logit intervals.
    """
    from scipy import stats

    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    n = v.size
    mean = float(np.mean(v)) if n else np.nan
    if n < 2:
        return mean, np.nan, np.nan

    eps = 1e-9
    p = np.clip(v, eps, 1.0 - eps)
    z = np.log(p / (1.0 - p))
    zm, zs = float(np.mean(z)), float(np.std(z, ddof=1))
    half = stats.t.ppf(1.0 - alpha / 2.0, n - 1) * zs / np.sqrt(n)
    lo, hi = 1.0 / (1.0 + np.exp(-(zm - half))), 1.0 / (1.0 + np.exp(-(zm + half)))
    return mean, float(lo), float(hi)


def welch(a: np.ndarray, b: np.ndarray) -> dict:
    """Comparisons use a test, not interval overlap."""
    from scipy import stats

    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if a.size < 2 or b.size < 2:
        return {"t": np.nan, "p": np.nan, "n_a": int(a.size), "n_b": int(b.size)}
    t, p = stats.ttest_ind(a, b, equal_var=False)
    return {"t": float(t), "p": float(p), "n_a": int(a.size), "n_b": int(b.size)}
