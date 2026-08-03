"""Profiles, grids, budgets and paths.

The profile changes the *grid*, never the *method*. Local and Colab numbers
must be comparable, so anything that would alter a fitted value (ridge grid,
ALS tolerance, sweep cap, solver switch point) lives in FitConfig and is
identical across profiles.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# paths
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[3]
RESULTS_ROOT = REPO_ROOT / "results" / "stage_minus1"
CACHE_ROOT = RESULTS_ROOT / "_cache"

# ---------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------

MODELS = {
    "bert-tiny": {
        "hf_id": "google/bert_uncased_L-2_H-128_A-2",
        "family": "bert",
        "d_model": 128,
        "n_heads": 2,
        "n_layers": 2,
        "d_head": 64,
        "causal": False,
        "query_position": "cls",  # index 0
        "local_ok": True,
    },
    "gpt2": {
        "hf_id": "gpt2",
        "family": "gpt2",
        "d_model": 768,
        "n_heads": 12,
        "n_layers": 12,
        "d_head": 64,
        "causal": True,
        "query_position": "last",  # last real token
        # d=768 makes X 12288-dimensional and CPU extraction alone is ~30 min,
        # which breaches the local budget before any fitting starts.
        "local_ok": False,
    },
}

TEACHERS = ("T1", "T2", "T3")
# T1b is the bias-free diagnostic: exactly cubic, but no longer a real trained
# head, so it is never a headline result. Run alongside T1 to separate
# "S4 cannot express the lower-order bias terms" from "S4 is mis-implemented".
DIAGNOSTIC_TEACHERS = ("T1b",)
ALL_TEACHERS = TEACHERS + DIAGNOSTIC_TEACHERS

STUDENTS = ("S0", "S1", "S2", "S3", "S4")
# The superseded low-rank ALS form of S2, kept as a recorded comparison because
# it and the PCA-quadratic are not nested and neither strictly dominates.
COMPARISON_STUDENTS = ("S2_als",)

# Rungs with no complexity axis at all; fitted once and replicated across the
# complexity column for plotting.
RANK_FREE_STUDENTS = ("S0", "S1")

# Revision #10: S0 has no parameters to regularise, so whichever lambda it
# "selects" is arbitrary and would trip the at-edge flag on every single run.
RIDGE_EDGE_EXEMPT = ("S0",)

# S2's complexity axis is the PCA dimension K, not an ALS rank. K(K+1)/2
# monomials, so 2080 features at K=64 on top of the affine block.
PCA_K_GRID_LOCAL = (8, 16, 32, 64)
PCA_K_GRID_COLAB = (8, 16, 32, 64, 128)


# ---------------------------------------------------------------------------
# fitting method -- IDENTICAL in every profile, for every rung
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FitConfig:
    """Guard 1: identical fitting budget per rung.

    Every field here applies to every student. There is no per-rung override,
    by construction -- the under-trained-baseline trap that cost this project a
    published claim was a tuning-budget artefact, and ALS plus a shared budget
    removes the tuning budget from the comparison entirely.
    """

    # --- ALS ---
    # A BACKSTOP, not the schedule. Stopping is by `als_tol`; this only bounds
    # a pathological fit. A fixed sweep count is not neutral -- higher-capacity
    # configurations need more sweeps, so a fixed budget under-converges them
    # systematically and manufactures non-monotone error-vs-rank curves. That is
    # the under-trained-baseline trap aimed at the high-capacity end. Any fit
    # that stops here rather than at tolerance is flagged `als_hit_cap`.
    als_max_sweeps: int = 400
    als_tol: float = 1e-9  # relative improvement in train objective
    # Stop once train VNME falls this low -- a safety net for a fit that
    # genuinely bottoms out. At 1e-12 it never fires in practice, which is
    # correct: measurement showed S4 at the exact rank sits at train VNME 1.6e-8
    # and is still improving 6.3e-5 per sweep at sweep 400, so its `cap` flag
    # reflects real work rather than a stalled criterion. Kept deliberately
    # inert; raising it would be a speed/precision trade, not a bug fix.
    als_abs_floor: float = 1e-12
    # Windowed convergence: stop when the objective has improved by less than
    # `als_window_tol` over the last `als_window` sweeps. This is the criterion
    # that actually fires (see students.fit) -- the per-sweep `als_tol` cannot,
    # because the relative change decays as a power law for any rung able to
    # represent the teacher. 0.1% over 50 sweeps is well inside the noise of the
    # reported quantity: 4.4x the budget moves the value 4%.
    # A block whose validation criterion varies by less than this across the
    # whole ridge grid is FLAT: the selection is a tie, not a pin (rev #16).
    ridge_flat_tol: float = 1e-6
    als_window: int = 50
    als_window_tol: float = 1e-3
    # 2, down from 3. The restart budget existed for S2, whose two factors read
    # the same X and whose landscape is far worse than S3's or S4's. S2 no
    # longer uses ALS at all -- it is a closed-form ridge now -- so the only
    # ALS rungs left are S3, S4 and the S2_als comparison arm, and those
    # recover their own generating forms reliably.
    als_n_restarts: int = 2
    als_init_scale: float = 1.0

    # Ridge selection refits a rung once per grid point per complexity, so it
    # dominates cost once selection is per-complexity. Selection only has to
    # *rank* lambdas, so it runs a cheaper protocol than the fit that gets
    # reported. Both protocols are identical across rungs, so this changes cost,
    # not fairness -- and the number that lands in the CSV is always a
    # fully-converged fit.
    #
    # VALIDATED, with a caveat. Measured against full-budget selection on three
    # cells: the two S3 cells chose identical lambdas, S4@4 chose two decades
    # HIGHER on `aff` and `quad` (the flat-objective blocks) while agreeing on
    # `tri`. So the predicted tilt toward over-regularisation is real. Its
    # effect on the converged fit was -0.7% -- i.e. the cheap choice was
    # marginally BETTER on test, because selection scores validation and the
    # full-budget choice overfits it slightly. Inside selection noise. Cost
    # saving 29.9x.
    #
    # The caveat: the tilt is asymmetric across rungs (a rail-pinned rung cannot
    # tilt, an interior-optimum rung can), so it perturbs the S4-S3 gap
    # specifically. Standing rule: re-select at full budget for the headline
    # cells in L5 and confirm the gap is unchanged.
    select_max_sweeps: int = 25
    select_n_restarts: int = 1
    # Coordinate-descent passes over the per-block ridge values.
    # One pass. The blocks are close to orthogonal in what they explain, and
    # selection cost is the binding constraint once it is per-complexity AND
    # per-block: a second pass doubles it for a refinement the coarse grid
    # cannot express anyway.
    ridge_coord_passes: int = 1

    # When a block's selected penalty lands on an end of the grid, the GRID
    # chose it, not validation, and the true optimum is probably outside. The
    # grid was narrowed for real data on the assumption this would not happen;
    # on L5 it fired on 2 of 2 S3 cells, so the assumption was wrong.
    #
    # Widening the fixed grid blindly would cost every cell ~60% more selection
    # time to buy range that most cells do not need. Instead, extend on demand:
    # only a railed block pays, and it pays only in the direction it railed.
    # 0 restores the old fixed-grid behaviour.
    # 3 rounds. A low rail resolves in ONE round now (it probes the zero
    # limit directly rather than crawling toward it); the rounds are for a
    # high rail, which has no limit to jump to and must step outward.
    ridge_extend_rounds: int = 3
    # Deterministic principal-subspace init for restart 0. Off: on the
    # known-answer test it was consistently the *worst* start for S2 (6.5e-2
    # against a random restart's 1.2e-16), so it is kept available but not
    # enabled by default. Reproducibility comes from seeding, not from this.
    als_pca_restart0: bool = False

    # --- ridge ---
    # Guard 2: chosen on validation, per (rung, teacher), at one reference
    # rank, then frozen for the sweep.
    # Must reach far enough UP that total shrinkage is selectable. Where a
    # rung's extra terms have zero true coefficients -- every quadratic rung
    # under a bias-free Gaussian teacher -- the right lambda is effectively
    # infinite, and a grid stopping at 1.0 cannot express that: S3 pinned itself
    # to the top rail and then drifted above the mean predictor. `ridge_at_grid_edge`
    # flags any selection landing on either end, which is the signal to extend.
    # Coarse spacing (~3 decades) keeps the refit cost down; the ridge is
    # relative (scaled by trace(J'J)/p) so fine spacing buys little.
    # 1e-4 .. 1e2 at 2 points per decade. Both the span and the spacing were
    # set by measurement, not taste.
    #
    # The previous 5-point grid spanning 14 decades was wrong, and guard 3
    # caught it: S1's closed-form fit scored test VNME 0.0852 while plain SGD
    # scored 0.0689. The exact solver was not losing to the approximate one --
    # it was being handed a bad lambda. Sweeping finely showed the optimum at
    # lambda = 0.1 (test 0.0672), with the coarse grid's nearest points at 1e-4
    # (0.0858) and 1.0 (0.0852). A 21% penalty, purely from spacing, on an
    # objective that is sharply curved through the optimum.
    #
    # Every rung shares this grid and S3/S4 select per block, so that error was
    # landing on all of them with no reason to be symmetric across rungs -- i.e.
    # it could move the S4-S3 gap either way. Not a grid to quote a headline
    # from.
    #
    # The span stops at 1e2 because real data never wanted more: the useful
    # region is 1e-2..1. Total shrinkage (lambda -> inf) is only needed by the
    # synthetic parity rungs, whose true coefficients are exactly zero, so
    # L2_FIT keeps the wide rails. `ridge_at_grid_edge` fires if real data ever
    # asks for the boundary.
    ridge_grid: tuple[float, ...] = (
        1e-4, 3.16e-4, 1e-3, 3.16e-3, 1e-2, 3.16e-2, 1e-1,
        3.16e-1, 1.0, 3.16, 10.0, 31.6, 1e2,
    )
    # Retained only for reporting: selection is now per complexity, so no single
    # reference rank governs the sweep.
    ridge_reference_rank: int = 16

    # --- block solver switch ---
    # Dense normal equations when the block has few enough unknowns, else LSMR
    # with damping. The rule is a function of the unknown count only, so S3 and
    # S4 at the same rank always take the same path -- which is the property
    # the headline comparison needs.
    dense_max_unknowns: int = 8192
    lsmr_atol: float = 1e-10
    lsmr_btol: float = 1e-10
    lsmr_maxiter: int = 400

    def digest(self) -> dict:
        return dataclasses.asdict(self)

    def for_selection(self) -> "FitConfig":
        """The cheaper protocol used while ranking ridge values."""
        return dataclasses.replace(
            self, als_max_sweeps=self.select_max_sweeps,
            als_n_restarts=self.select_n_restarts)


DEFAULT_FIT = FitConfig()

# The smoke test is a plumbing check, not a result. It uses a cut-down budget
# so L1 fits in 2 minutes; every row it produces is stamped status="smoke" and
# must never be quoted. `local` and `colab` both use DEFAULT_FIT unchanged,
# which is what keeps their numbers comparable.
# L2 asks a different question from the real-data stages, and needs a different
# budget to answer it. The comparative stages only need each rung fitted as well
# as every other rung; L2 must show S4 actually converging to the exact solution
# at R = rank(A)*d_head, and that takes sweeps: measured on the synthetic target,
# S4 at the exact rank sits at 1.5e-4 after 30 sweeps and 1.1e-9 after 200.
# Guard 1 is unharmed -- what it requires is that the budget be identical across
# *rungs within a comparison*, which it is. The value is recorded in the L2
# summary.json alongside every number it produced.
L2_FIT = FitConfig(
    als_max_sweeps=400,
    als_n_restarts=2,
    als_tol=1e-11,
    # Keeps the wide rails the real-data grid drops. Under parity the synthetic
    # quadratic blocks have exactly-zero true coefficients, so their ideal
    # lambda is infinite and they legitimately pin at 1e6 -- that is what makes
    # S2 and S3 land exactly on the affine base. Real data has no such block.
    ridge_grid=(1e-8, 1e-4, 1e-2, 1.0, 1e2, 1e6),
)

SMOKE_FIT = FitConfig(
    als_max_sweeps=12,
    als_n_restarts=2,
    ridge_grid=(1e-6, 1e-3, 1.0),
    ridge_reference_rank=4,
    lsmr_maxiter=100,
)


# ---------------------------------------------------------------------------
# profiles
# ---------------------------------------------------------------------------


@dataclass
class Profile:
    name: str
    # grid
    models: tuple[str, ...]
    layers: tuple[int, ...]
    heads: tuple[int, ...]
    teachers: tuple[str, ...]
    students: tuple[str, ...]
    ranks: tuple[int, ...]
    seeds: tuple[int, ...]
    n_sentences: int
    max_len: int
    # extras
    param_matched_s3: bool = False   # guard 4: S3 param-matched to S4
    controls: bool = False           # guard 6: shuffled / query-only / position-only
    manifold_sweep: bool = False
    pca_k_grid: tuple = PCA_K_GRID_LOCAL
    comparison_students: tuple = ()
    # budget
    total_budget_s: float | None = None
    stage_budgets_s: dict = field(default_factory=dict)
    cache_dtype: str = "float32"


SMOKE = Profile(
    name="smoke",
    models=("bert-tiny",),
    layers=(1,),
    heads=(0,),
    teachers=("T1",),
    students=("S0", "S1", "S2", "S3", "S4"),
    ranks=(4, 16),
    seeds=(0,),
    n_sentences=200,
    max_len=32,
    # Tiny: at 200 sentences there are ~128 training rows, and K=64 would put
    # 2080 monomials on top of 4096 affine features. Smoke is plumbing only.
    pca_k_grid=(4, 8),
    total_budget_s=120.0,
    stage_budgets_s={"L1": 120.0},
)

LOCAL = Profile(
    name="local",
    models=("bert-tiny",),
    layers=(0, 1),
    heads=(0,),
    teachers=("T1",),
    students=("S0", "S1", "S2", "S3", "S4"),
    ranks=(64,),
    seeds=(0,),
    n_sentences=10_000,
    max_len=32,
    # 30 min was the laptop rule. L5 broke it honestly rather than secretly:
    # its ascending rank sweep on an A100 is a ~20-40 min stage, and a total cap
    # of 30 min would REFUSE it at startup (the refusal compares the sum of
    # stage budgets, not measured time). 75 min keeps a real ceiling while
    # letting the one stage that needs an accelerator actually run.
    total_budget_s=75 * 60.0,
    stage_budgets_s={
        "L1": 2 * 60.0,
        # 25 min, not the brief's 8. The local profile runs L2's centered arm
        # only, measured at 976-1204s depending on machine load. Still inside
        # the 30-minute laptop rule, which is why local keeps the single arm and
        # the mean-shifted regime is a colab-profile addition.
        "L2": 25 * 60.0,
        "L3": 3 * 60.0,          # measured 88.6s
        # 300s, measured 218.5s. Guard 3 adds an SGD cross-check over a
        # learning-rate grid on 262k parameters, and the refined 13-point
        # ridge grid adds closed-form solves on top.
        "L4": 5 * 60.0,
        # 40 min. The old 6 min assumed a single R=64 point; L5 now sweeps
        # ranks 4/16/64 over two teachers. Cost is hardware-bound to a degree
        # no single number covers -- one S4 cell at R=64 is ~6 min on an A100
        # and ~5 h on a CPU -- so this budget is set for the A100 path. On CPU
        # the 2x guard will fire, which is the correct outcome: it means the
        # GPU backend did not engage and you should stop rather than wait.
        "L5": 40 * 60.0,
    },
)

COLAB = Profile(
    name="colab",
    models=("bert-tiny", "gpt2"),
    layers=(0, 1),
    heads=(0,),
    teachers=("T1", "T2", "T3", "T1b"),
    students=("S0", "S1", "S2", "S3", "S4"),
    comparison_students=("S2_als",),
    # Stops at 64, not 256. Two reasons, and the second is the real one.
    #   Cost: with d = 128, R = 256 puts S4's blocks at R*d = 32768 unknowns --
    #   four times past the dense threshold, so every solve takes the LSMR path,
    #   measured ~3x slower than dense at these sizes, five blocks per sweep.
    #   Science: at a real head's d_head = 64 the exact rank is ~4096, so EVERY
    #   swept rank is far below the exact-representation regime. R = 256 is not
    #   qualitatively nearer it than R = 64 -- it is the same regime at ~16x the
    #   cost. The claim is gap-at-R either way, and 64 samples the reachable
    #   range adequately.
    ranks=(1, 2, 4, 8, 16, 32, 64),
    seeds=(0, 1, 2, 3, 4),
    n_sentences=10_000,
    max_len=32,
    param_matched_s3=True,
    controls=True,
    manifold_sweep=True,
    pca_k_grid=PCA_K_GRID_COLAB,
    total_budget_s=None,
    cache_dtype="float16",
)

PROFILES = {"smoke": SMOKE, "local": LOCAL, "colab": COLAB}

# The retained ALS comparison arm for S2 projects from the flattened X (L*d)
# while S3/S4 project from the d-dim state, so it is roughly 16x the cost at
# equal rank. Cap it before cutting seeds if time is tight.
S2_MAX_RANK = 64


# ---------------------------------------------------------------------------
# L2 -- synthetic known-answer validation
# ---------------------------------------------------------------------------

# d_head is 8, not 64, and that choice is load-bearing. S4's trilinear term
# represents T1 exactly at R = rank(A) * d_head (verified by explicit
# construction, see students.s4_exact_rank). At d_head = 8 that is R = 64,
# inside the swept range, so the pre-registered "S4 must reach near machine
# precision" is actually testable. At a real head's d_head = 64 it would be
# ~4096, far above any rank we sweep.
SYNTHETIC = {
    "d": 32,
    # d_head = 4 locally, giving exact rank rank(A)*d_head = 16. Measured
    # reason, not taste: ALS block cost grows as (R*d)^2 in the dense path, and
    # at d_head = 8 (exact rank 64) a single S4 cell at R=96 took 40 s for six
    # sweeps -- the whole L2 stage cannot fit 8 minutes. At d_head = 4 every
    # swept rank stays at or below R*d = 1536 and the same threshold story is
    # testable in minutes. SYNTHETIC_COLAB keeps d_head = 8.
    "d_head": 4,
    "L": 8,
    "N": 4000,
    # Placed around the exact rank (16), not spread evenly: 2/4/8/12 below it
    # to show the plateau and that the approach is not gradual, 16 at it, 24
    # and 32 above to show it stays down once overparameterised.
    "ranks": (4, 8, 16, 24),
    "pca_k_grid": (8, 16, 32, 64),
    "min_real_tokens": 3,
    "seed": 20260801,
}

# Colab runs the SAME dimensions as local, and spends its extra budget on the
# second data regime (the `shifted` arm) rather than on a bigger head.
#
# The tempting alternative was d_head = 8, exact rank 64, ranks to 128 -- and it
# was measured to cost 8-12 hours, because ALS block cost grows as (R*d)^2 and
# S4 solves five projection blocks per sweep. What that buys is a *second*
# demonstration that S4 collapses at R = rank(A)*d_head. But that formula is
# already verified at d_head = 8 analytically, by explicit construction, in
# test_algebra check 6 (R = 64 reproduces T1 to 1.5e-15). Re-proving it by
# fitting adds no information.
#
# The `shifted` arm does add information: it breaks the parity symmetry that
# makes the centered result an identity, and it is the only thing local cannot
# afford. So Colab's job is the second regime, not the bigger head.
SYNTHETIC_COLAB = {
    **SYNTHETIC,
    "manifold_k_grid": (2, 4, 8, 16, 32),
}

# ---------------------------------------------------------------------------
# The STARVATION sweep -- the synthetic run that actually predicts the real one
# ---------------------------------------------------------------------------
#
# The L2 headline (S4 34x better than S3 in the shifted regime) was measured
# with S4 at R = 16 = rank(A)*d_head, i.e. FULL capacity: enough rank to
# represent the teacher exactly. Real data is nothing like that. On BERT-tiny
# rank(A) = d_head = 64, so the exact rank is 4096 while the sweep tops out at
# 64 -- S4 runs at 1/64 of the capacity it would need.
#
# So 34x answers "how much does the trilinear term buy when it has everything",
# and the question actually being asked is "how much does it buy when starved".
# Those are different numbers, and the L2 table already hints the difference is
# large: in the shifted arm S4 goes 0.0034 (100% capacity) -> 0.0157 (50%) ->
# 0.0439 (25%), so a quarter of the needed rank already costs an order of
# magnitude.
#
# d_head = 8 gives exact rank 64, and R = 1 is then 1/64 of it -- EXACTLY the
# capacity fraction real BERT-tiny operates at (64/4096). So the starved end of
# this sweep is a like-for-like proxy for the real run, at synthetic cost, and
# it can be run BEFORE the real number exists.
SYNTHETIC_STARVED = {
    **SYNTHETIC,
    "d_head": 8,                       # exact rank = rank(A)*d_head = 64
    # capacity fractions: 1.6% (matches real BERT), 3%, 5%, 9%, 25%, 50%.
    # Stops at 50%, not 100%: at d=32 an S4 block at R=64 is 2048 unknowns
    # solved five times per sweep, and one such cell costs more than the rest
    # of the sweep combined. The curve from 1.6% to 50% is what extrapolates to
    # the real operating point; the 100% anchor is already known from L2.
    "ranks": (1, 2, 3, 6, 16, 32),
    "pca_k_grid": (8, 16, 32, 64),
}


def capacity_fraction(R: int, exact_R: int) -> float:
    """How much of the rank S4 would need to represent T1 exactly."""
    return R / float(exact_R) if exact_R else float("nan")


# ---------------------------------------------------------------------------
# data split
# ---------------------------------------------------------------------------

SPLIT_FRACTIONS = (0.70, 0.15, 0.15)  # train / val / test, by sentence
DATASET = {"repo_id": "Salesforce/wikitext", "config": "wikitext-2-raw-v1", "split": "train"}
MIN_SENTENCE_CHARS = 80


def profile_for(name: str) -> Profile:
    if name not in PROFILES:
        raise SystemExit(f"unknown profile {name!r}; choose from {sorted(PROFILES)}")
    return PROFILES[name]


def check_local_allows(profile: Profile, model: str) -> None:
    """Refuse to start rather than silently running for hours."""
    if profile.name in ("local", "smoke") and not MODELS[model]["local_ok"]:
        raise SystemExit(
            f"\n  REFUSED: model {model!r} may not run under --profile {profile.name}.\n"
            f"  d_model={MODELS[model]['d_model']} makes the flattened X "
            f"{MODELS[model]['d_model'] * profile.max_len}-dimensional and CPU\n"
            f"  extraction alone breaches the 30 min local budget before any "
            f"fitting starts.\n\n"
            f"  Run it on Colab instead:\n\n"
            f"      python run_pilot.py --profile colab --model {model}\n"
        )


def config_digest(profile: Profile, fit: FitConfig) -> dict:
    return {
        "profile": dataclasses.asdict(profile),
        "fit": fit.digest(),
        "split_fractions": list(SPLIT_FRACTIONS),
        "dataset": dict(DATASET),
        "s2_max_rank": S2_MAX_RANK,
    }


def dumps(obj) -> str:
    return json.dumps(obj, indent=1, default=str)
