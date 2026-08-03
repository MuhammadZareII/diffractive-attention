"""The student ladder, S0 to S4, and the ALS driver that fits it.

Input is always H, the layer input -- never precomputed q/k/v. If a quadratic
rung ever fits a Gaussian-input cubic teacher well, the first thing to suspect
is that this rule has been broken somewhere.

THE LADDER IS NESTED. Every rung contains all lower rungs, on a shared affine
base AFF = A X + b:

    S0   y = mean(y_train)                                    baseline floor
    S1   y = AFF                                              affine
    S2   y = AFF + quadratic(X)                               affine + general quadratic
    S3   y = AFF + W2[(U h_q) . (V m)]                        affine + structured quadratic
    S4   y = AFF + W2[(U h_q) . (V m)]
             + W3[(U_q h_q) . sum_j((U_k h_j) . (U_v h_j))]   + Hadamard-trilinear

Why nested, and why this is not a fudge. Real heads have biases. Expanding
s_j = ((W_Q h_t + b_Q).(W_K h_j + b_K))/sqrt(d) with v_j = W_V h_j + b_V, the
teacher is a full polynomial of degree <= 3 -- cubic, quadratic, linear and
constant parts all present. A pure-trilinear S4 cannot represent the order-1 or
order-2 terms *at all*, so it could lose to S3 for reasons that have nothing to
do with polynomial order, and the headline gap would measure the wrong thing.

Nesting is also the physically accurate choice. Source document section 1.6:
adding a coherent reference field makes the detector output contain constant,
linear *and* quadratic terms, with Xtilde = [1; X] keeping it a quadratic form.
The affine base is free in hardware. Likewise the chi(3) machine retains its
linear path when the plane is added, so S4 carrying lower-order terms is
correct, not charitable.

DEVIATION NOTE: sections 16 and 17 of the source document give *pure* forms
(no affine base) because they describe a strict machine with no reference
field. The forms here deviate deliberately, per section 1.6. Anywhere this code
cites 16/17, that deviation is meant.

All blocks are fitted JOINTLY -- the affine base is just another block in the
same readout solve. Fitting the base first and the higher orders on the
residual is order-dependent and does not give the same answer.

Note on S3's collapse: since W and U h_q do not depend on j,
    sum_j W[(U h_q) . (V h_j)] = W[(U h_q) . (V sum_j h_j)]
so S3 sees the context only through the masked token sum m = sum_j h_j. That is
a property of the form, not a simplification imposed here.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

from .linalg import (
    BroadcastX,
    ProjectionBlock,
    TokenSumX,
    ridge_multioutput,
    seeded_init,
    sse,
    top_right_singular,
)

PCA_PERTURB = 0.05


# ---------------------------------------------------------------------------
# the views a student is allowed to see
# ---------------------------------------------------------------------------


@dataclass
class Views:
    """Derived arrays for one split. Padded rows of H are already zeroed.

    Zeroing the padded rows is what makes every sum over j masked by
    construction: a padded token contributes 0 to m, to S4's z, and to the
    flattened X alike. There is no separate mask to pass around and get wrong.
    """

    H: np.ndarray        # (N, L, d), padded rows zeroed
    t_idx: np.ndarray    # (N,) query position
    Y: np.ndarray        # (N, D) teacher output
    n_real: np.ndarray   # (N,) real token count, for logging only
    row_index: np.ndarray = None

    h_q: np.ndarray = field(init=False)
    m: np.ndarray = field(init=False)
    X: np.ndarray = field(init=False)

    def __post_init__(self):
        N = self.H.shape[0]
        self.h_q = self.H[np.arange(N), self.t_idx]     # (N, d)
        self.m = self.H.sum(axis=1)                      # (N, d) masked by construction
        self.X = self.H.reshape(N, -1)                   # (N, L*d)

    @property
    def N(self) -> int:
        return self.H.shape[0]

    @property
    def d(self) -> int:
        return self.H.shape[2]

    @property
    def D(self) -> int:
        return self.Y.shape[1]


def make_views(H, t_idx, Y, mask, row_index=None) -> Views:
    H = np.asarray(H, dtype=np.float64).copy()
    mask = np.asarray(mask).astype(bool)
    H[~mask] = 0.0
    n = H.shape[0]
    return Views(H=H, t_idx=np.asarray(t_idx, dtype=np.int64),
                 Y=np.asarray(Y, dtype=np.float64), n_real=mask.sum(axis=1),
                 row_index=np.arange(n) if row_index is None
                 else np.asarray(row_index, dtype=np.int64))


# ---------------------------------------------------------------------------
# base
# ---------------------------------------------------------------------------


class Student:
    """A rung.

    A rung is a set of *feature blocks* -- each an (N, P) design matrix -- read
    out by one shared linear map (W, c) fitted jointly across all blocks, plus
    optionally some *projection blocks* (the low-rank factors) fitted by ALS.
    """

    name: str = "?"
    complexity_axis: str = "rank"   # "rank", "pca_k", or "none"
    uses_als: bool = True
    init_scale: float = 1.0

    def __init__(self, R: int):
        self.R = R
        self.params: dict = {}
        self._slices: dict = {}

    # -- interface implemented per rung ------------------------------------

    def prepare(self, v_train: Views) -> None:
        """Fit any data-dependent, non-ALS state. Training split only."""

    def feature_blocks(self, v: Views) -> dict:
        """Ordered {block name -> (N, P) design matrix}."""
        return {}

    def projection_blocks(self) -> dict:
        """{projection factor name -> the feature block it parameterises}."""
        return {}

    def init(self, rng, v: Views) -> None:
        pass

    def init_pca(self, rng, v: Views) -> None:
        self.init(rng, v)

    def make_block(self, name: str, v: Views, W_fb: np.ndarray) -> ProjectionBlock:
        raise NotImplementedError

    def n_projection_params(self, v: Views) -> int:
        return 0

    # -- shared ------------------------------------------------------------

    def block_names(self) -> tuple:
        return tuple(self.projection_blocks())

    def feature(self, v: Views) -> np.ndarray:
        blocks = self.feature_blocks(v)
        self._slices, off = {}, 0
        for nm, arr in blocks.items():
            self._slices[nm] = slice(off, off + arr.shape[1])
            off += arr.shape[1]
        if not blocks:
            return np.zeros((v.N, 0))
        return np.hstack(list(blocks.values()))

    def predict(self, v: Views) -> np.ndarray:
        return self.feature(v) @ self.params["W"].T + self.params["c"]

    def feature_block_names(self, v: Views) -> tuple:
        return tuple(self.feature_blocks(v))

    @staticmethod
    def expand_lam(lam, names) -> dict:
        """Accept a scalar or a partial dict; return one penalty per block."""
        if isinstance(lam, dict):
            return {n: float(lam.get(n, 1.0)) for n in names}
        return {n: float(lam) for n in names}

    def solve_readout(self, v: Views, lam) -> None:
        F = self.feature(v)                      # also refreshes _slices
        lams = self.expand_lam(lam, self._slices)
        W, c = ridge_multioutput(F, v.Y, lams, block_slices=self._slices)
        self.params["W"], self.params["c"] = W, c

    def readout_for(self, name: str) -> np.ndarray:
        """The columns of W that read the given feature block."""
        return self.params["W"][:, self._slices[name]]

    def offset_excluding(self, v: Views, name: str) -> np.ndarray:
        """Prediction from every feature block *except* `name`, plus intercept.

        This is what makes joint fitting work: when a projection factor is
        solved, everything the other blocks already explain is subtracted
        first, so the factor is fitted against the residual it is actually
        responsible for -- not against the raw target.
        """
        blocks = self.feature_blocks(v)
        out = np.tile(self.params["c"], (v.N, 1)).astype(np.float64)
        for nm, arr in blocks.items():
            if nm != name:
                out += arr @ self.readout_for(nm).T
        return out

    def normalise_factors(self) -> None:
        """Rescale each projection factor's rows to unit norm.

        The ladder's factorisations all carry a scaling degeneracy -- for the
        quadratic term, u_r -> a u_r with v_r -> v_r / a leaves the model
        unchanged. Left alone at negligible ridge the factors drift to wildly
        different scales and the *next* block solve becomes ill-conditioned,
        which is what stalls ALS well short of the achievable fit.
        Renormalising costs nothing because the readout is re-solved
        immediately afterwards and absorbs the scale exactly.
        """
        for name in self.block_names():
            U = self.params[name]
            nrm = np.linalg.norm(U, axis=1, keepdims=True)
            self.params[name] = U / np.where(nrm > 0, nrm, 1.0)

    def n_params(self, v: Views) -> int:
        total = v.D  # intercept
        for arr in self.feature_blocks(v).values():
            total += v.D * arr.shape[1]
        return total + self.n_projection_params(v)


# ---------------------------------------------------------------------------
# S0 / S1 -- closed form, no ALS
# ---------------------------------------------------------------------------


class S0(Student):
    name = "S0"
    complexity_axis = "none"
    uses_als = False


class S1(Student):
    name = "S1"
    complexity_axis = "none"
    uses_als = False

    def feature_blocks(self, v):
        return {"aff": v.X}


# ---------------------------------------------------------------------------
# S2 -- affine + general quadratic, as a closed-form ridge on PCA monomials
# ---------------------------------------------------------------------------


class S2(Student):
    """S2 = AFF + quadratic(X), fitted convexly.

    y_c = X' Q_c X + ... is *linear in Q_c*, so this is a linear regression on
    quadratic monomials -- no low-rank factorisation, no local minima, no
    learning rate. ALS was the wrong parameterisation for this rung, not merely
    a flaky one: imposing a factorisation makes a convex problem nonconvex for
    nothing. (Measured: ALS recovered its own generating form once in five
    known-answer instances, and 8 restarts barely helped.)

    X is first projected onto its top-K principal components, giving K(K+1)/2
    monomials (2080 at K = 64).

    The caveat, which is measured rather than assumed: PCA is unsupervised, so
    it keeps high-variance directions, not high-predictive ones. A rank-R ALS
    fit ranges over the full space and could load onto a low-variance direction
    that predicts well; the top-K projection cannot. The two are not nested and
    neither strictly dominates. Since S2 is the upper bound on the strict
    optical class, an under-estimated S2 understates precisely the class this
    experiment exists to bound -- hence the K sweep, and hence S2_als is kept
    as a recorded comparison.

    The PCA basis is fitted on the training split only and applied to val/test.
    """

    name = "S2"
    complexity_axis = "pca_k"
    uses_als = False

    def prepare(self, v_train):
        K = min(self.R, v_train.X.shape[1], v_train.N)
        mean = v_train.X.mean(axis=0)
        rng = np.random.default_rng(0)  # basis only; deterministic
        self.params["pca_mean"] = mean
        self.params["pca_P"] = top_right_singular(v_train.X - mean, K, rng).T  # (P, K)
        self.params["pca_K"] = K
        iu = np.triu_indices(K)
        self.params["pca_iu"] = iu

    def _monomials(self, v):
        Z = (v.X - self.params["pca_mean"]) @ self.params["pca_P"]   # (N, K)
        a, b = self.params["pca_iu"]
        return Z[:, a] * Z[:, b]

    def feature_blocks(self, v):
        return {"aff": v.X, "quad_pca": self._monomials(v)}


class S2ALS(Student):
    """The superseded low-rank ALS form of S2, kept as a recorded comparison.

    Not the primary S2 fit. It is retained because the PCA-quadratic and the
    rank-R ALS quadratic are not nested -- neither strictly dominates -- so the
    honest upper bound on the strict optical class is the better of the two,
    and that requires both to be on record.
    """

    name = "S2_als"

    def feature_blocks(self, v):
        U, V = self.params["U"], self.params["V"]
        return {"aff": v.X, "quad": (v.X @ U.T) * (v.X @ V.T)}

    def projection_blocks(self):
        return {"U": "quad", "V": "quad"}

    def init(self, rng, v):
        P = v.X.shape[1]
        self.params["U"] = seeded_init(rng, self.R, P, self.init_scale)
        self.params["V"] = seeded_init(rng, self.R, P, self.init_scale)

    def make_block(self, name, v, W_fb):
        other = "V" if name == "U" else "U"
        return ProjectionBlock(W_fb, v.X @ self.params[other].T, BroadcastX(v.X))

    def n_projection_params(self, v):
        return 2 * self.R * v.X.shape[1]


# ---------------------------------------------------------------------------
# S3 -- affine + structured query-context quadratic
# ---------------------------------------------------------------------------


class S3(Student):
    name = "S3"

    def feature_blocks(self, v):
        return {"aff": v.X, "quad": self._quad(v)}

    def _quad(self, v):
        return (v.h_q @ self.params["U"].T) * (v.m @ self.params["V"].T)

    def projection_blocks(self):
        return {"U": "quad", "V": "quad"}

    def init(self, rng, v):
        self.params["U"] = seeded_init(rng, self.R, v.d, self.init_scale)
        self.params["V"] = seeded_init(rng, self.R, v.d, self.init_scale)

    def init_pca(self, rng, v):
        self.params["U"] = top_right_singular(v.h_q, self.R, rng)
        self.params["V"] = top_right_singular(v.m, self.R, rng)

    def make_block(self, name, v, W_fb):
        if name == "U":
            return ProjectionBlock(W_fb, v.m @ self.params["V"].T, BroadcastX(v.h_q))
        return ProjectionBlock(W_fb, v.h_q @ self.params["U"].T, BroadcastX(v.m))

    def n_projection_params(self, v):
        return 2 * self.R * v.d


# ---------------------------------------------------------------------------
# S4 -- S3 plus the Hadamard-trilinear term
# ---------------------------------------------------------------------------


class S4(S3):
    """S4 = S3 + W3[(U_q h_q) . sum_j((U_k h_j) . (U_v h_j))].

    S4 - S3 is the headline. With nesting, that difference is unambiguously
    what the extra Hadamard factor buys -- everything else is shared.

    S4 is not dot-product attention and we do not claim it is. Its top-order
    term is q . sum_j v_j . k_j, the Hadamard-factored operator.
    """

    name = "S4"

    def feature_blocks(self, v):
        return {"aff": v.X, "quad": self._quad(v), "tri": self._tri(v)}

    _zc = None

    def _z(self, v):
        """z[n, r] = sum_j (Uk h_j)[r] * (Uv h_j)[r], masked by construction.

        Memoised on the identity of (views, Uk, Uv). One ALS sweep asks for z
        several times -- once per projection block, directly and again via the
        offset -- but only the Uk and Uv solves can change it. Recomputing each
        time means materialising an (N, L, R) intermediate, which is ~460 MB at
        N=7000, L=32, R=256. Factors are replaced rather than mutated in place,
        so identity comparison is a sound cache key.
        """
        Uk, Uv = self.params["Uk"], self.params["Uv"]
        if self._zc is not None:
            kv, ku, kvv, z = self._zc
            if kv is v and ku is Uk and kvv is Uv:
                return z
        z = np.einsum("njr,njr->nr", v.H @ Uk.T, v.H @ Uv.T)
        self._zc = (v, Uk, Uv, z)
        return z

    def _tri(self, v):
        return (v.h_q @ self.params["Uq"].T) * self._z(v)

    def projection_blocks(self):
        return {"U": "quad", "V": "quad",
                "Uq": "tri", "Uk": "tri", "Uv": "tri"}

    def init(self, rng, v):
        super().init(rng, v)
        for nm in ("Uq", "Uk", "Uv"):
            self.params[nm] = seeded_init(rng, self.R, v.d, self.init_scale)

    def init_pca(self, rng, v):
        super().init_pca(rng, v)
        self.params["Uq"] = top_right_singular(v.h_q, self.R, rng)
        tokens = v.H.reshape(-1, v.d)
        B = top_right_singular(tokens, self.R, rng)
        self.params["Uk"] = B
        self.params["Uv"] = B + PCA_PERTURB * rng.standard_normal(B.shape) / np.sqrt(v.d)

    def make_block(self, name, v, W_fb):
        if name in ("U", "V"):
            return super().make_block(name, v, W_fb)
        if name == "Uq":
            return ProjectionBlock(W_fb, self._z(v), BroadcastX(v.h_q))
        p = v.h_q @ self.params["Uq"].T
        other = "Uv" if name == "Uk" else "Uk"
        B = v.H @ self.params[other].T
        return ProjectionBlock(W_fb, p, TokenSumX(v.H, B))

    def n_projection_params(self, v):
        return 5 * self.R * v.d


REGISTRY = {c.name: c for c in (S0, S1, S2, S2ALS, S3, S4)}


# ---------------------------------------------------------------------------
# how much rank S4 needs to represent linear attention exactly
# ---------------------------------------------------------------------------


def s4_exact_rank(d_head: int, rank_A: int | None = None) -> int:
    """Rank at which S4's trilinear term can represent T1 exactly.

    T1 is y = sum_j (h_q' A h_j) B h_j with A = W_Q' W_K / sqrt(d_head) and
    B = W_V, so rank(A) <= d_head. Writing A = sum_p sigma_p alpha_p beta_p',

        y_c = sum_p sigma_p (alpha_p . h_q) sum_j (beta_p . h_j)(B_c . h_j)

    which is exactly S4's trilinear form with r = (p, c'):
    U_q[r] = alpha_p, U_k[r] = beta_p, U_v[r] = B_{c'}, W3[c, r] = sigma_p
    delta_{c,c'}. That needs R = rank(A) * d_head terms.

    Consequence worth stating plainly: for a real head with d_head = 64 this is
    ~4096, far above the R <= 256 of the rank sweep. So on real data S4 is not
    expected to represent even T1 exactly at any rank we sweep -- the headline
    gap measures what the trilinear term buys *at a given optical mode count*,
    which is the quantity section 10 of the source document calls the measure
    of optical complexity. It is not a claim about the exact function class.
    """
    return int((rank_A if rank_A is not None else d_head) * d_head)


def param_matched_rank(lo: str, hi: str, R: int, v: Views) -> int:
    """Rank R' at which `lo` has about as many projection params as `hi` at R.

    Guard 4. The brief's R' = 1.5R was computed for the *pure* forms, where S4
    had 3Rd projection parameters against S3's 2Rd. Under the nested ladder S4
    carries the quadratic term too -- 5Rd against 2Rd -- so the matched ratio
    is 2.5, not 1.5. Computed here rather than hardcoded so it stays correct if
    the forms change again.
    """
    a = REGISTRY[lo](1).n_projection_params(v)
    b = REGISTRY[hi](1).n_projection_params(v)
    if a <= 0:
        return R
    return max(1, int(round(R * b / a)))


# ---------------------------------------------------------------------------
# the ALS driver
# ---------------------------------------------------------------------------


@dataclass
class FitResult:
    student: str
    rank: int
    seed: int
    ridge: float
    sweeps: int
    converged: bool
    solver: str
    n_params: int
    n_projection_params: int
    train_sse: float
    history: list
    restart: int = 0
    n_restarts: int = 1
    restart_sse: tuple = ()
    final_rel_change: float = 0.0
    hit_cap: bool = False


def fit(student_name: str, R: int, v_train: Views, seed: int, lam: float, fit_cfg,
        v_val: Views | None = None) -> tuple[Student, FitResult]:
    """Fit one rung. Closed form where the rung is convex, ALS where it is not.

    The budget -- sweep cap, tolerance, ridge, restart count -- comes from
    fit_cfg and is the same object for every rung. Guard 1 is enforced by there
    being no per-rung argument to override.
    """
    cls = REGISTRY[student_name]
    lsmr_kw = dict(atol=fit_cfg.lsmr_atol, btol=fit_cfg.lsmr_btol,
                   maxiter=fit_cfg.lsmr_maxiter)

    def _result(model, sweeps, converged, solver, obj, history, restart, nrs,
                rel=0.0, hit_cap=False):
        return FitResult(
            student=student_name, rank=R, seed=seed, ridge=lam, sweeps=sweeps,
            converged=converged, solver=solver,
            n_params=model.n_params(v_train),
            n_projection_params=model.n_projection_params(v_train),
            train_sse=obj, history=history, restart=restart, n_restarts=nrs,
            final_rel_change=rel, hit_cap=hit_cap)

    # Convex rungs: one ridge solve. No sweeps, no restarts, no init sensitivity.
    if not cls.uses_als:
        model = cls(R)
        model.init_scale = fit_cfg.als_init_scale
        model.prepare(v_train)
        model.solve_readout(v_train, lam)
        obj = sse(v_train.Y, model.predict(v_train))
        fr = _result(model, 0, True, "dense", obj, [obj], 0, 1)
        fr.restart_sse = (obj,)
        return model, fr

    # Variance of the target about its mean -- the denominator VNME uses, so
    # the absolute floor is expressed in the same units the results are read in.
    base_sse = float(np.sum((v_train.Y - v_train.Y.mean(axis=0)) ** 2))

    best, all_sse = None, []
    for restart in range(max(1, fit_cfg.als_n_restarts)):
        model = cls(R)
        model.init_scale = fit_cfg.als_init_scale
        rng = np.random.default_rng(seed_of(student_name, R, seed) + 7919 * restart)
        model.prepare(v_train)
        use_pca = restart == 0 and getattr(fit_cfg, "als_pca_restart0", False)
        (model.init_pca if use_pca else model.init)(rng, v_train)

        # W must never be random when a projection block is solved against it,
        # so the readout is solved once from the init before the sweeps start.
        model.solve_readout(v_train, lam)

        solvers = set()
        prev = sse(v_train.Y, model.predict(v_train))
        history = [prev]
        converged, swept, rel = False, 0, np.inf
        pblocks = model.projection_blocks()

        for swept in range(1, fit_cfg.als_max_sweeps + 1):
            for name, fb in pblocks.items():
                model.feature(v_train)                       # refresh column slices
                W_fb = model.readout_for(fb)
                offset = model.offset_excluding(v_train, fb)
                blk = model.make_block(name, v_train, W_fb)
                # A projection factor is penalised at ITS OWN block's strength,
                # so shrinking a zero-coefficient block does not also drag on
                # the factors of a block that carries signal.
                lam_b = model.expand_lam(lam, model._slices)[fb]
                U, how = blk.solve(v_train.Y, offset, lam_b,
                                   fit_cfg.dense_max_unknowns, lsmr_kw, rng)
                model.params[name] = U
                solvers.add(how)
            model.normalise_factors()
            model.solve_readout(v_train, lam)

            obj = sse(v_train.Y, model.predict(v_train))
            history.append(obj)
            rel = (prev - obj) / max(prev, 1e-300)
            prev = obj
            if abs(rel) < fit_cfg.als_tol:
                converged = True
                break
            # Windowed criterion: has the VALUE stopped moving, rather than did
            # THIS sweep change little? (brief revision #14)
            #
            # The per-sweep criterion is the wrong shape for a rung that can
            # represent the teacher. Measured on S4 at the exact rank, the
            # relative change decays like a power law -- 6.3e-5 at sweep 400,
            # 2.3e-5 at sweep 1500 -- so a tight per-sweep tolerance never fires
            # at any affordable cap, and the rung is reported "not converged"
            # forever. Meanwhile the value itself is stable: 4.4x the sweep
            # budget moved it 1.6460e-08 -> 1.5754e-08, i.e. 4%.
            #
            # So convergence is declared when the objective has improved by less
            # than `als_window_tol` across the last `als_window` sweeps. That
            # fires when the answer has settled, which is what "converged"
            # should mean, and it applies identically to every rung -- S3, which
            # genuinely plateaus, satisfies it immediately and is unaffected.
            w = fit_cfg.als_window
            if w and len(history) > w:
                old = history[-1 - w]
                if old > 0 and (old - obj) / old < fit_cfg.als_window_tol:
                    converged = True
                    break
            # Absolute floor: stop once the fit explains the target to within
            # `als_abs_floor` of the baseline variance, where further sweeps buy
            # digits below what any reported metric resolves.
            #
            # MEASURED: at the default 1e-12 this never fires, and that is the
            # correct behaviour rather than a dead branch. It was added on the
            # theory that S4's `cap` flags meant the relative criterion could
            # not fire for a rung able to represent the teacher. Checking the
            # actual traces refuted that: S4 at the exact rank sits at train
            # VNME 1.6e-8 -- four orders ABOVE this floor -- and is still
            # improving by 6.3e-5 per sweep at sweep 400. It is genuinely
            # mid-descent, not stalled, so the sweeps are real work and the cap
            # is honest. The floor stays as a safety net for a fit that does
            # bottom out; it is not a speed-up and must not be described as one.
            if obj <= fit_cfg.als_abs_floor * base_sse:
                converged = True
                break

        # Stopping is by convergence; the cap is a backstop, not the schedule.
        # A fixed sweep count systematically under-converges the higher-capacity
        # configurations, which is the under-trained-baseline trap pointing at
        # the high-capacity end instead of the low one. `hit_cap` marks any fit
        # that stopped because it ran out of sweeps rather than because it
        # converged -- those are the rows whose non-monotonicity is an artefact.
        fr = _result(model, swept, converged, "+".join(sorted(solvers)) or "dense",
                     prev, history, restart, max(1, fit_cfg.als_n_restarts),
                     rel=float(abs(rel)), hit_cap=not converged)
        all_sse.append(prev)
        if best is None or fr.train_sse < best[1].train_sse:
            best = (model, fr)

    model, fr = best
    fr.restart_sse = tuple(all_sse)
    return model, fr


def seed_of(student_name: str, R: int, seed: int) -> int:
    """Deterministic per-cell seed, stable across reruns and resumes.

    Not `hash()` -- Python randomises string hashing per process, so a resumed
    run would re-init a different point than the run it is resuming.
    """
    key = f"{student_name}|{R}|{seed}".encode()
    return int(hashlib.sha256(key).hexdigest()[:8], 16)
