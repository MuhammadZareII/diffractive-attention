"""Closed-form block solves for the ALS sweeps.

Every student in the ladder is multilinear in its parameter blocks: fix all
blocks but one and the model is linear in the remaining block, so that block
has a closed-form least-squares solution. This module is that solution.

Why it matters more than speed: ALS has no learning rate. There is no knob left
to under-tune the rung we want to fail.

Every projection block reduces to the same form. Writing U for the block being
solved,

    yhat[n, c] = sum_r W[c, r] * b[n, r] * sum_k U[r, k] * Xr[n, r, k]  + c0[c]

where `b` is whatever the other factors contribute at sample n, and `Xr` is the
state this block projects from. `Xr` is supplied as an XrSource rather than an
array because S4's key and value blocks project from a per-rank contraction,
sum_j Bv[n, j, r] H[n, j, k], which is (n, R, d) and reaches 1.8 GB at R = 256.
The source computes it in chunks instead of storing it.

Two solver paths, selected by unknown count alone:

  dense  -- form the normal equations exactly. The Gram factors as
            (J'J)[(r,k),(r',k')] = G[r,r'] * sum_n Z[n,(r,k)] Z[n,(r',k')]
            with G = W'W and Z[n,(r,k)] = b[n,r] * Xr[n,r,k], i.e.
            J'J = (G kron 1_dxd) * (Z'Z), elementwise. Exact, no iteration.

  lsmr   -- never form J; apply it. matvec and rmatvec both cost O(n R d), so
            the iterative path stays cheap at R = 256 where the dense Gram
            would be 8.6 GB.

The switch is a function of the unknown count only, so S3 and S4 at the same
rank always take the same path. That is the property the headline comparison
needs: the two rungs being compared are never solved by different methods.
"""

from __future__ import annotations

import numpy as np
from scipy import linalg as sla
from scipy.sparse.linalg import LinearOperator, lsmr

from . import backend

CHUNK = 4096


# ---------------------------------------------------------------------------
# multi-output ridge -- the (W, c) block, and S1
# ---------------------------------------------------------------------------


def _relative_ridge(lam: float, gram_trace: float, p: int) -> float:
    """Turn a dimensionless ridge into an absolute one.

    The ridge grid is shared by every rung, but the rungs read states of wildly
    different scale -- S2 projects from the flattened X (norm ~ sqrt(L*d))
    while S3 and S4 project from a single d-dimensional state. A fixed absolute
    lambda would therefore regularise S2 far more weakly than S3/S4 at the same
    grid point, and "the same ridge grid for every rung" would be fair in name
    only. Scaling by the mean squared singular value, trace(J'J)/p, makes one
    grid point mean the same amount of regularisation everywhere.
    """
    scale = gram_trace / max(p, 1)
    return lam * scale if np.isfinite(scale) and scale > 0 else lam


def ridge_multioutput(F: np.ndarray, Y: np.ndarray, lam,
                      fit_intercept: bool = True,
                      block_slices: dict | None = None
                      ) -> tuple[np.ndarray, np.ndarray]:
    """Solve  min_{W,c} ||F W' + c - Y||^2 + sum_b lam_b ||W_b||^2.

    `lam` is either a scalar (one penalty for everything) or a {block name ->
    penalty} mapping used with `block_slices`.

    Why per-block matters, and it is not a refinement. The ladder is nested: the
    affine base carries real signal while a higher-order block may have true
    coefficients of exactly zero (every quadratic block under a bias-free
    Gaussian teacher, by parity). One scalar penalty cannot both preserve the
    base and annihilate the useless block -- pushed hard enough to kill the
    zero-coefficient monomials it also crushes the affine terms, so the rung
    decays toward the mean predictor instead of falling back to its sub-model.
    Measured: S2 bottomed out at 0.9977 against S1's 0.9085, and the whole gap
    was the base being shrunk along with the noise.

    Each block's penalty is scaled by that block's OWN mean squared singular
    value, not a global one, so lam_b = 1 means the same strength of shrinkage
    in a block of flattened states as in a block of quadratic monomials.
    """
    F = np.asarray(F, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    p = F.shape[1]

    if fit_intercept:
        fm, ym = F.mean(axis=0), Y.mean(axis=0)
        Fc, Yc = F - fm, Y - ym
    else:
        fm, ym = np.zeros(p), np.zeros(Y.shape[1])
        Fc, Yc = F, Y

    if p == 0:
        return np.zeros((Y.shape[1], 0)), ym

    G, FtY = backend.gram_and_rhs(Fc, Yc)
    diag = np.diag(G)
    pen = np.empty(p)
    if block_slices and isinstance(lam, dict):
        for name, sl in block_slices.items():
            w = diag[sl]
            pen[sl] = _relative_ridge(float(lam[name]), float(w.sum()), max(w.size, 1))
    else:
        scalar = float(lam if not isinstance(lam, dict) else max(lam.values()))
        pen[:] = _relative_ridge(scalar, float(diag.sum()), p)

    G.flat[:: p + 1] += pen
    B = backend.solve_spd(G, FtY)
    if B is None:
        B = _solve_spd(G, FtY)
    W = B.T
    return W, ym - W @ fm


def _solve_spd(M: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """SPD solve that degrades to least squares instead of warning.

    An ill-conditioned normal-equation matrix is expected here -- the ladder is
    over-parameterised at small sample counts by design -- so the fallback is
    part of the method, not an error path.
    """
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", sla.LinAlgWarning)
        try:
            return sla.solve(M, rhs, assume_a="pos")
        except (sla.LinAlgWarning, sla.LinAlgError, np.linalg.LinAlgError):
            return sla.lstsq(M, rhs)[0]


# ---------------------------------------------------------------------------
# where a projection block reads its state from
# ---------------------------------------------------------------------------


class XrSource:
    """Xr[n, r, k], accessed only through contractions."""

    d: int
    n: int

    def contract(self, U: np.ndarray) -> np.ndarray:
        """(R, d) -> (n, R):  a[n,r] = sum_k U[r,k] Xr[n,r,k]."""
        raise NotImplementedError

    def adjoint(self, g: np.ndarray) -> np.ndarray:
        """(n, R) -> (R, d):  sum_n g[n,r] Xr[n,r,k]."""
        raise NotImplementedError

    def dense(self, R: int) -> np.ndarray:
        """(n, R, d), for the dense normal-equation path only."""
        raise NotImplementedError


class BroadcastX(XrSource):
    """Xr[n, r, k] = x[n, k] -- the block projects from one shared state.

    S3's U and V, S4's U_q, and both of S2's blocks are all this case, so the
    (n, R, d) tensor is never formed.
    """

    def __init__(self, x: np.ndarray):
        self.x = np.asarray(x, dtype=np.float64)
        self.n, self.d = self.x.shape

    def contract(self, U):
        return self.x @ U.T

    def adjoint(self, g):
        return g.T @ self.x

    def dense(self, R):
        return np.broadcast_to(self.x[:, None, :], (self.n, R, self.d))


class TokenSumX(XrSource):
    """Xr[n, r, k] = sum_j B[n, j, r] H[n, j, k].

    S4's key and value blocks. Padded tokens are already zeroed in H, so the
    sum over j is masked by construction -- there is no separate mask argument
    to get wrong.
    """

    def __init__(self, H: np.ndarray, B: np.ndarray, chunk: int = CHUNK):
        self.H = np.asarray(H, dtype=np.float64)   # (n, L, d)
        self.B = np.asarray(B, dtype=np.float64)   # (n, L, R)
        self.n, self.L, self.d = self.H.shape
        self.R = self.B.shape[2]
        self.chunk = chunk

    def contract(self, U):
        # a[n,r] = sum_j B[n,j,r] * (H[n,j,:] . U[r,:])
        out = np.empty((self.n, self.R))
        for s in range(0, self.n, self.chunk):
            e = min(s + self.chunk, self.n)
            out[s:e] = np.einsum("njr,njr->nr", self.B[s:e], self.H[s:e] @ U.T)
        return out

    def adjoint(self, g):
        out = np.zeros((self.R, self.d))
        for s in range(0, self.n, self.chunk):
            e = min(s + self.chunk, self.n)
            out += np.einsum("njr,njk->rk", g[s:e, None, :] * self.B[s:e], self.H[s:e])
        return out

    def dense(self, R):
        return np.einsum("njr,njk->nrk", self.B, self.H)


# ---------------------------------------------------------------------------
# the projection block
# ---------------------------------------------------------------------------


class ProjectionBlock:
    """The linear-in-U operator described in the module docstring.

    W : (D, R)          readout, held fixed
    b : (n, R)          the other factors' contribution at each sample
    src : XrSource      the state this block projects from
    """

    def __init__(self, W: np.ndarray, b: np.ndarray, src: XrSource):
        self.W = np.asarray(W, dtype=np.float64)
        self.b = np.asarray(b, dtype=np.float64)
        self.src = src
        self.n, self.R = self.b.shape
        self.D, self.d = self.W.shape[0], src.d
        if self.W.shape[1] != self.R:
            raise ValueError(f"W has {self.W.shape[1]} columns, b has {self.R}")

    @property
    def n_unknowns(self) -> int:
        return self.R * self.d

    def predict(self, U: np.ndarray) -> np.ndarray:
        return (self.b * self.src.contract(U)) @ self.W.T

    def rmatvec_resid(self, Res: np.ndarray) -> np.ndarray:
        return self.src.adjoint((Res @ self.W) * self.b)

    def frob_sq(self, rng: np.random.Generator, n_probe: int = 4) -> float:
        """Estimate ||J||_F^2 without forming J.

        For g ~ N(0, I_p), E||J g||^2 = ||J||_F^2, so a handful of matvecs give
        the operator scale the relative ridge needs -- and it works for every
        XrSource, including the ones whose dense form is never materialised.
        """
        acc = 0.0
        for _ in range(n_probe):
            g = rng.standard_normal((self.R, self.d))
            acc += float(np.sum(self.predict(g) ** 2))
        return acc / n_probe

    def solve(self, Y: np.ndarray, c0: np.ndarray, lam: float,
              dense_max_unknowns: int, lsmr_kw: dict,
              rng: np.random.Generator | None = None) -> tuple[np.ndarray, str]:
        """argmin_U ||predict(U) + c0 - Y||^2 + lam_eff ||U||^2."""
        target = np.asarray(Y, dtype=np.float64) - np.asarray(c0, dtype=np.float64)
        if self.n_unknowns <= dense_max_unknowns:
            return self._solve_dense(target, lam), "dense"
        rng = rng or np.random.default_rng(0)
        return self._solve_lsmr(target, lam, lsmr_kw, rng), "lsmr"

    def _solve_dense(self, target: np.ndarray, lam: float) -> np.ndarray:
        R, d, p = self.R, self.d, self.n_unknowns
        Z = (self.b[:, :, None] * self.src.dense(R)).reshape(self.n, p)

        M, _ = backend.gram_and_rhs(Z, Z[:, :1])
        G = self.W.T @ self.W

        # M[r*d+i, s*d+j] *= G[r, s], i.e. M *= kron(G, ones(d, d)).
        # Written as a broadcast over a reshaped VIEW rather than
        # np.repeat(np.repeat(G, d, 0), d, 1): that built the full p x p
        # expansion plus an intermediate on the CPU on every solve -- 536 MB of
        # temporaries per solve at R=64, thousands of times per fit. It scales
        # as p^2 and was the reason effective throughput FELL from 343 to
        # 135 GFLOPS between R=4 and R=16 while the GPU sat idle behind it.
        # M is C-contiguous from gram_and_rhs, so this reshape is a view and
        # the multiply happens in place.
        M.reshape(R, d, R, d)[...] *= G[:, None, :, None]
        M.flat[:: p + 1] += _relative_ridge(lam, float(np.trace(M)), p)

        rhs = self.rmatvec_resid(target).reshape(p)
        u = backend.solve_spd(M, rhs)
        if u is None:
            u = _solve_spd(M, rhs)
        return u.reshape(R, d)

    def _solve_lsmr(self, target: np.ndarray, lam: float, lsmr_kw: dict,
                    rng: np.random.Generator) -> np.ndarray:
        R, d, p, n, D = self.R, self.d, self.n_unknowns, self.n, self.D
        lam_eff = _relative_ridge(lam, self.frob_sq(rng), p)
        op = LinearOperator(
            shape=(n * D, p),
            matvec=lambda u: self.predict(u.reshape(R, d)).reshape(-1),
            rmatvec=lambda r: self.rmatvec_resid(r.reshape(n, D)).reshape(-1),
            dtype=np.float64,
        )
        out = lsmr(op, target.reshape(-1), damp=np.sqrt(max(lam_eff, 0.0)), **lsmr_kw)
        return out[0].reshape(R, d)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def sse(Y: np.ndarray, Yhat: np.ndarray) -> float:
    return float(np.sum((Y - Yhat) ** 2))


def seeded_init(rng: np.random.Generator, R: int, d: int, scale: float) -> np.ndarray:
    """Gaussian block init, scaled so factor products start at O(1)."""
    return rng.standard_normal((R, d)) * (scale / np.sqrt(d))


def top_right_singular(S: np.ndarray, R: int, rng: np.random.Generator) -> np.ndarray:
    """Leading R right singular vectors of S (n, p), by randomized range finding.

    Used for the deterministic restart-0 initialisation. ALS on a symmetric
    quadratic -- S2, whose two factors read the *same* X -- converges very
    slowly from a random start, because only sym(sum_r W[c,r] u_r v_r') is
    identifiable and the u <-> v swap is a flat direction. Starting the factors
    in the leading principal subspace of the state removes most of that.

    Randomized rather than exact: at p = L*d = 4096 an exact SVD is wasteful
    when only R <= 256 directions are ever used.
    """
    p = S.shape[1]
    k = min(R, p, S.shape[0])
    Om = rng.standard_normal((p, min(k + 10, p)))
    Q, _ = sla.qr(S @ Om, mode="economic")
    _, _, Vt = sla.svd(Q.T @ S, full_matrices=False)
    B = Vt[:k]
    if B.shape[0] < R:  # rank-deficient state; pad rather than fail
        B = np.vstack([B, seeded_init(rng, R - B.shape[0], p, 1.0)])
    return B
