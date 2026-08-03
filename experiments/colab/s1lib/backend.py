"""Optional GPU backend for the two operations that actually cost anything.

WHY THIS EXISTS, AND WHAT IT IS NOT

Selecting a GPU runtime does nothing on its own: the fit path is NumPy, so it
runs on the CPU whatever accelerator is attached. This module routes the two
hot operations through torch when asked, and leaves everything else alone.

Profiling says only two things matter at real-data sizes:

  1. the readout Gram        F'F  with F about (7082, 4112)  -- 119 GFLOP
  2. the projection Gram     Z'Z  with Z about (7082, p)

Both are large dense BLAS-3 products followed by a Cholesky solve, which is
what a GPU is for. Everything else -- the einsums over (N, L, R), the feature
assembly -- is small by comparison and stays on the CPU, because moving it
would cost more in transfers than it saves.

DEVICE AND PRECISION

    STAGE1_DEVICE = cpu | cuda        (default cpu)
    STAGE1_DTYPE  = float64 | float32 (default float64)

float32 is a real option ON REAL DATA and not on synthetic. The fp64
requirement comes from the synthetic known-answer checks, which measure VNME at
3.3e-08; real-data VNME is ~0.05, a budget seven orders looser, and fp32 gives
~1e-7 relative accuracy. On a T4 that is 8.1 TFLOPS against your CPU's 0.19
fp64. But fp32 Cholesky on a 4112^2 Gram can be delicate, so it is off by
default and must be validated by `verify()` before it is trusted.

Accelerator choice is not neutral either, because the default is fp64:

    T4    0.25 TFLOPS fp64  -- at parity with a 20-core CPU, pointless
    L4    ~0.5 TFLOPS fp64  -- marginal
    A100  9.7  TFLOPS fp64  -- the one worth using

ORDER OF OPERATIONS

Do not reach for this before the algorithmic waste is fixed. The X'X corner of
the readout Gram is CONSTANT across sweeps and is currently recomputed on every
one of ~800 sweeps per fit. Paying an A100 to do redundant arithmetic quickly is
worse value than not doing it. Cache first, then measure, then decide.
"""

from __future__ import annotations

import os

import numpy as np

_TORCH = None
_WARNED = False


def _device() -> str:
    return os.environ.get("STAGE1_DEVICE", "cpu").lower()


def _dtype_name() -> str:
    return os.environ.get("STAGE1_DTYPE", "float64").lower()


def enabled() -> bool:
    """True if a non-CPU backend is requested AND actually usable."""
    global _TORCH, _WARNED
    if _device() == "cpu":
        return False
    if _TORCH is None:
        try:
            import torch  # noqa: PLC0415
            _TORCH = torch
        except ImportError:
            _TORCH = False
    if _TORCH is False:
        if not _WARNED:
            print("  [backend] STAGE1_DEVICE=cuda but torch is unavailable; "
                  "falling back to NumPy")
            _WARNED = True
        return False
    if not _TORCH.cuda.is_available():
        if not _WARNED:
            print("  [backend] STAGE1_DEVICE=cuda but no CUDA device; "
                  "falling back to NumPy")
            _WARNED = True
        return False
    return True


def describe() -> dict:
    d = {"device": _device(), "dtype": _dtype_name(), "active": enabled()}
    if enabled():
        d["gpu"] = _TORCH.cuda.get_device_name(0)
        d["torch"] = _TORCH.__version__
    return d


def gram_and_rhs(A: np.ndarray, B: np.ndarray):
    """Return (A'A, A'B). The single most expensive product in the fit.

    Computed in the requested precision on the requested device, and always
    returned as float64 NumPy so nothing downstream has to know or care.
    """
    if not enabled():
        return A.T @ A, A.T @ B
    t = _TORCH
    dt = t.float32 if _dtype_name() == "float32" else t.float64
    with t.no_grad():
        ta = t.as_tensor(A, dtype=dt, device="cuda")
        tb = t.as_tensor(B, dtype=dt, device="cuda")
        g = (ta.T @ ta).to(t.float64).cpu().numpy()
        r = (ta.T @ tb).to(t.float64).cpu().numpy()
    return g, r


def solve_spd(M: np.ndarray, rhs: np.ndarray):
    """Cholesky solve, GPU when enabled. Falls back to the CPU path on failure.

    A non-positive-definite Gram is expected here -- the ladder is
    over-parameterised at small sample counts by design -- so the fallback is
    part of the method, not an error path.
    """
    if not enabled():
        return None                      # caller uses its own CPU routine
    t = _TORCH
    dt = t.float32 if _dtype_name() == "float32" else t.float64
    try:
        with t.no_grad():
            tm = t.as_tensor(M, dtype=dt, device="cuda")
            tr = t.as_tensor(rhs, dtype=dt, device="cuda")
            if tr.ndim == 1:
                tr = tr[:, None]
                out = t.cholesky_solve(tr, t.linalg.cholesky(tm))[:, 0]
            else:
                out = t.cholesky_solve(tr, t.linalg.cholesky(tm))
            return out.to(t.float64).cpu().numpy()
    except Exception:
        return None                      # ill-conditioned: let the CPU decide


def verify(verbose: bool = True) -> bool:
    """Check the GPU path against NumPy on the shapes this code actually uses.

    Run this on the machine that has the GPU, before trusting any number from
    it. A backend that has never been compared against the reference is exactly
    the kind of unvalidated change that has already cost this project a silent
    corruption.
    """
    if not enabled():
        if verbose:
            print("  [backend] inactive -- nothing to verify")
        return True
    rng = np.random.default_rng(0)
    ok = True
    for n, p, D in ((7082, 4112, 64), (7082, 2048, 64), (2800, 512, 8)):
        A = rng.standard_normal((n, p))
        B = rng.standard_normal((n, D))
        g_ref, r_ref = A.T @ A, A.T @ B
        g_gpu, r_gpu = gram_and_rhs(A, B)
        eg = np.abs(g_gpu - g_ref).max() / np.abs(g_ref).max()
        er = np.abs(r_gpu - r_ref).max() / np.abs(r_ref).max()

        M = g_ref + np.eye(p) * np.trace(g_ref) / p     # well-conditioned
        x_ref = np.linalg.solve(M, r_ref)
        x_gpu = solve_spd(M, r_ref)
        es = (np.abs(x_gpu - x_ref).max() / np.abs(x_ref).max()
              if x_gpu is not None else np.inf)

        tol = 2e-4 if _dtype_name() == "float32" else 1e-10
        good = max(eg, er, es) <= tol
        ok &= good
        if verbose:
            print(f"  [backend] n={n} p={p}: gram {eg:.2e}  rhs {er:.2e}  "
                  f"solve {es:.2e}  (tol {tol:.0e})  "
                  f"{'OK' if good else 'FAIL'}")
    if verbose and not ok:
        print("  [backend] VERIFICATION FAILED -- do not use these results. "
              "Try STAGE1_DTYPE=float64, or unset STAGE1_DEVICE.")
    return ok
