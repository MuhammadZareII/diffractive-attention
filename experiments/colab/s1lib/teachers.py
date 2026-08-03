"""The three teacher read-outs, and the synthetic head used to validate them.

All three come from the *same* trained weights. Nothing here is trained.

    T1  linear attention        y = sum_j s_j v_j
    T2  unnormalised softmax    y = sum_j exp(s_j - max_l s_l) v_j
    T3  full softmax            y = sum_j softmax(s)_j v_j

with s_j = (q . k_j) / sqrt(d_head).

T2 carries the max shift *inside its definition*, not as a numerical trick.
exp(s_j - m) = e^{-m} exp(s_j), so shifting rescales the target by a per-sample
scalar and silently changes the regression problem. It is defined shifted, and
it stays shifted everywhere.

Masking: padding tokens are excluded from every sum over j, here and in the
students alike. If the teacher sums over 11 real tokens and the student sums
over 16, the experiment measures a masking bug.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TEACHER_DEFS = {
    "T1": "y = sum_j s_j v_j   (linear attention; degree <= 3 in H, cubic only if the head has no biases)",
    "T1b": "T1 with b_Q = b_K = b_V = 0   (exactly cubic; diagnostic, not a headline result)",
    "T2": "y = sum_j exp(s_j - max_l s_l) v_j   (unnormalised softmax, max-shifted by definition)",
    "T3": "y = sum_j softmax(s)_j v_j   (full softmax)",
}


@dataclass
class Head:
    """One attention head's projections, read out of a pretrained model."""

    W_Q: np.ndarray   # (d_head, d)
    W_K: np.ndarray
    W_V: np.ndarray
    b_Q: np.ndarray   # (d_head,)
    b_K: np.ndarray
    b_V: np.ndarray
    d_head: int

    @property
    def has_bias(self) -> bool:
        return bool(np.any(self.b_Q) or np.any(self.b_K) or np.any(self.b_V))

    def bias_free(self) -> "Head":
        """The same projections with all biases zeroed.

        Teacher T1b. With biases, expanding s_j = ((W_Q h_t + b_Q).(W_K h_j +
        b_K))/sqrt(d) against v_j = W_V h_j + b_V leaves a full polynomial of
        degree <= 3 -- cubic, quadratic, linear and constant parts all present.
        Zeroing the biases isolates the pure cubic, which is the only version
        for which "S4 has the exact functional form of T1" is literally true.

        Not a headline result: it is no longer a real trained head. It exists to
        confirm that any residual S4-vs-S3 weirdness is about biases and not
        about the implementation.
        """
        return Head(W_Q=self.W_Q, W_K=self.W_K, W_V=self.W_V,
                    b_Q=np.zeros_like(self.b_Q), b_K=np.zeros_like(self.b_K),
                    b_V=np.zeros_like(self.b_V), d_head=self.d_head)

    def rank_A(self) -> int:
        """rank(W_Q' W_K), which with d_head sets the rank S4 needs for T1."""
        return int(np.linalg.matrix_rank(self.W_Q.T @ self.W_K))

    @classmethod
    def synthetic(cls, d: int, d_head: int, rng: np.random.Generator,
                  with_bias: bool = False) -> "Head":
        """A random head, bias-free by default.

        Bias-free makes T1 exactly trilinear in H, which is what makes the
        pre-registered "S4 must reach near machine precision" check a clean
        statement about the function class rather than about leftover affine
        terms. `with_bias=True` gives the realistic case, where T1 is a full
        degree-<=3 polynomial -- the same symmetry-breaking role as a non-zero
        state mean, reached from the head side instead of the data side.
        """
        sc = 1.0 / np.sqrt(d)
        bias = (lambda: rng.standard_normal(d_head) * sc) if with_bias else (
            lambda: np.zeros(d_head))
        return cls(
            W_Q=rng.standard_normal((d_head, d)) * sc,
            W_K=rng.standard_normal((d_head, d)) * sc,
            W_V=rng.standard_normal((d_head, d)) * sc,
            b_Q=bias(), b_K=bias(), b_V=bias(),
            d_head=d_head,
        )


def scores(H: np.ndarray, t_idx: np.ndarray, head: Head):
    """Return (s, V) with s of shape (N, L) and V of shape (N, L, d_head)."""
    H = np.asarray(H, dtype=np.float64)
    N = H.shape[0]
    q = H[np.arange(N), t_idx] @ head.W_Q.T + head.b_Q      # (N, d_head)
    K = H @ head.W_K.T + head.b_K                            # (N, L, d_head)
    V = H @ head.W_V.T + head.b_V
    s = np.einsum("nlh,nh->nl", K, q) / np.sqrt(head.d_head)
    return s, V


def valid_mask(mask: np.ndarray, t_idx: np.ndarray, causal: bool) -> np.ndarray:
    """Which j enter every sum. Padding always excluded; causal heads also
    exclude j > t."""
    valid = np.asarray(mask).astype(bool).copy()
    if causal:
        L = valid.shape[1]
        valid &= np.arange(L)[None, :] <= np.asarray(t_idx)[:, None]
    return valid


def teacher_outputs(H, mask, t_idx, head: Head, causal: bool = False) -> dict:
    """All three teachers from one forward pass of the projections."""
    s, V = scores(H, t_idx, head)
    valid = valid_mask(mask, t_idx, causal)

    if not valid.any(axis=1).all():
        raise ValueError("a sample has no valid context token")

    s_masked = np.where(valid, s, -np.inf)
    w1 = np.where(valid, s, 0.0)

    smax = s_masked.max(axis=1, keepdims=True)
    w2 = np.where(valid, np.exp(s_masked - smax), 0.0)
    w3 = w2 / w2.sum(axis=1, keepdims=True)

    return {
        "T1": np.einsum("nl,nlh->nh", w1, V),
        "T2": np.einsum("nl,nlh->nh", w2, V),
        "T3": np.einsum("nl,nlh->nh", w3, V),
        "_attn_T3": w3,
    }


# ---------------------------------------------------------------------------
# synthetic hidden states
# ---------------------------------------------------------------------------


def synthetic_states(N: int, L: int, d: int, rng: np.random.Generator,
                     manifold_k: int | None = None,
                     n_real: np.ndarray | None = None,
                     mean_shift: float = 0.0,
                     anisotropy: float = 1.0):
    """Hidden states with a controllable amount of structure.

    manifold_k is None  -- i.i.d. N(0, I), deliberately no manifold structure.
    manifold_k = k      -- H = G R with G k-dimensional Gaussian and k << d.
                           Sweeping k calibrates how much manifold structure
                           closes the gap, with known ground truth.

    mean_shift > 0      -- draw h ~ N(mu, Sigma) with ||mu|| = mean_shift
                           instead of centring on zero. This is not cosmetic.
                           With mu = 0 and a bias-free head, teacher T1 is a
                           purely ODD function of H while every quadratic is
                           EVEN, and odd/even polynomials are orthogonal under a
                           symmetric measure -- so "quadratics cannot fit the
                           cubic" is a symmetry identity, true by construction,
                           not a measurement of anything interesting. Shifting
                           the mean breaks the symmetry and lets quadratic terms
                           capture part of the cubic, which is what makes the
                           comparison informative.

                           It is also the realistic case: real BERT hidden
                           states after LayerNorm are strongly anisotropic with
                           a large mean component, which is exactly the
                           structure that would let a quadratic surrogate work.

    anisotropy          -- ratio of largest to smallest per-coordinate standard
                           deviation, geometrically spaced. 1.0 is isotropic.
    """
    if manifold_k is None:
        H = rng.standard_normal((N, L, d))
    else:
        if manifold_k > d:
            raise ValueError(f"manifold_k={manifold_k} exceeds d={d}")
        G = rng.standard_normal((N, L, manifold_k))
        R = rng.standard_normal((manifold_k, d)) / np.sqrt(manifold_k)
        H = G @ R

    if anisotropy != 1.0:
        H = H * np.geomspace(1.0, 1.0 / anisotropy, d)[None, None, :]

    if mean_shift:
        mu = rng.standard_normal(d)
        mu *= mean_shift / np.linalg.norm(mu)
        H = H + mu[None, None, :]

    if n_real is None:
        mask = np.ones((N, L), dtype=bool)
    else:
        mask = np.arange(L)[None, :] < np.asarray(n_real)[:, None]
        H = H * mask[:, :, None]
    return H, mask
