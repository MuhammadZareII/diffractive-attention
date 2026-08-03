"""Pre-registered interpretation, written before the results exist.

Project convention: each experiment records what would count against it
*before* running, then whether it triggered. This module is that record, and it
is copied verbatim into every summary.json so the reading of a number cannot
drift after the number is known.

Cases A-F are from section 24 of `d2nn_attention_math_and_experiment.md`.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# what each outcome would mean (source document section 24)
# ---------------------------------------------------------------------------

CASES = {
    "A": {
        "condition": "Even a flexible high-capacity quadratic rung (S2) has large test error.",
        "meaning": ("The strict diffractive-plus-detector architecture cannot approximate "
                    "that attention mapping well. No phase-mask optimisation can rescue it, "
                    "because the digital quadratic fit is already an upper bound on the "
                    "function class."),
        "decision": "Stop. The exotic chi(3) element is not optional, it is the whole design.",
    },
    "B": {
        "condition": "Quadratic works, but only at very high rank / high K.",
        "meaning": ("Attention is approximately quadratic on this data distribution, but the "
                    "required optical mode or detector count may be impractical."),
        "decision": "The result becomes a scaling study: error vs quadratic rank vs optical DoF.",
    },
    "C": {
        "condition": "Low-rank quadratic works well.",
        "meaning": ("The trained head has a compact pairwise contextual surrogate. A "
                    "diffractive network could approximate the transfer function without "
                    "implementing attention internally."),
        "decision": "Most interesting outcome. Proceed to hardware-constrained surrogates.",
    },
    "D": {
        "condition": "Works only for final logits or final decisions.",
        "meaning": ("The optical processor is not an attention-layer replacement, but may "
                    "still serve as a terminal contextual readout or classification "
                    "accelerator."),
        "decision": "Re-scope to the terminal-readout application.",
    },
    "E": {
        "condition": "Works for the early layer but not the later layer.",
        "meaning": ("Suitable for front-end contextual processing and near-discrete token "
                    "representations, not for replacing deep attention blocks."),
        "decision": "Re-scope to early-layer acceleration. Note layer 0 is a positive control.",
    },
    "F": {
        "condition": "Training error low but test error high.",
        "meaning": ("The surrogate is memorising the finite dataset and does not represent a "
                    "general attention-like mechanism."),
        "decision": "Invalid result. Fix the split or reduce capacity before reporting anything.",
    },
}

# ---------------------------------------------------------------------------
# Part 4 -- pre-registered expectations for the synthetic known-answer run
# ---------------------------------------------------------------------------
#
# "If these fail, the harness is broken, not the science."

SYNTHETIC_EXPECTATIONS = {
    "E1_S4_near_machine_precision": {
        "claim": ("S4 reaches near machine precision on a bias-free synthetic T1, "
                  "once its rank reaches R = rank(A) * d_head."),
        "why": ("T1 is y = sum_j (h_q' A h_j) B h_j. Writing A = sum_p sigma_p alpha_p "
                "beta_p', this is exactly S4's trilinear form with r = (p, c'): "
                "U_q[r]=alpha_p, U_k[r]=beta_p, U_v[r]=B_c', W3[c,r]=sigma_p delta_cc'. "
                "Verified by explicit construction, not only by fitting."),
        # 1e-3, not machine epsilon. The representation is exact -- that is
        # settled by construction in test_algebra check 6, to 1.5e-15. What this
        # threshold tests is whether ALS *finds* it, which is an optimisation
        # question with a sweep budget attached: measured, S4 at the exact rank
        # reaches 1.5e-4 by sweep 30, 1.1e-9 by sweep 200. The quadratic rungs
        # plateau at ~1.0 (see E2), so 1e-3 is still three orders of separation
        # and the qualitative claim -- the trilinear rung can express this
        # teacher and the quadratic ones provably cannot -- is unambiguous.
        "threshold_vnme": 1e-3,
        "note_on_budget": ("With 200 sweeps instead of 60 the same fit reaches ~1e-9. "
                           "The threshold is set by the sweep budget, not by the "
                           "function class."),
        "if_it_fails": ("The trilinear implementation or the masking is wrong. This is a "
                        "harness bug, not a finding."),
    },
    "E2_quadratic_rungs_equal_affine": {
        "claim": ("In the CENTERED arm the quadratic rungs equal the affine rung: "
                  "S2 = S3 = S1 to within noise."),
        "why": ("This is an exact known answer, not a plateau. With i.i.d. Gaussian "
                "H and a bias-free head, T1 is a purely ODD function of H. Linear "
                "is odd like the teacher, so S1 captures what there is to capture; "
                "quadratics are EVEN and therefore orthogonal to the teacher under "
                "a symmetric measure, so they can add exactly nothing. The correct "
                "result is equality with S1, and testing for a loose 'plateau' band "
                "would pass a rung that is merely in the right neighbourhood."),
        "rel_tol": 1e-3,
        "if_it_fails": ("ABOVE S1: the higher rung is doing worse than a rung it "
                        "contains, which is impossible for a nested model that is "
                        "honestly regularised -- suspect the ridge. BELOW S1: a "
                        "leak, most likely the students seeing q/k/v instead of H."),
        "caveat": ("Under parity this now passes by REGULARISATION -- both quadratic "
                   "blocks pinned at the rail -- rather than by fitting. Correct "
                   "under a symmetric measure, but weaker evidence than the "
                   "seven-figure agreement suggests. The shifted arm is where E2 "
                   "becomes a real test."),
    },
    "E3_pca_quadratic_recovers_representable": {
        "claim": ("On a quadratic target over MANIFOLD states (H = G R, so vec(H) has a "
                  "k*L-dimensional support), the PCA-quadratic recovers it once "
                  "K >= k*L, and does not before."),
        "why": ("S2 is a closed-form ridge on quadratic monomials of a top-K PCA "
                "projection. This is the known-answer check that the projection, not the "
                "solver, is what limits it. Manifold states are required for the check to "
                "be well posed at all: on the isotropic states the rest of L2 uses, X's "
                "covariance is nearly flat (top six singular values within 2%), so the "
                "'top-K principal subspace' is not identifiable -- two randomized SVDs of "
                "the same matrix return subspaces overlapping by 0.02. With H = G R the "
                "unused directions have exactly zero variance, so the support is "
                "unambiguous and 'K >= the true dimension' means something."),
        "threshold_vnme": 1e-10,
        "two_sided": ("Recovery below the true dimension would mean the target was not "
                      "actually rank-limited, so the check requires failure there too."),
        "if_it_fails": "The PCA projection or the monomial construction is wrong.",
    },
    "E4_rank_threshold_is_sharp": {
        "claim": ("S4's error falls sharply at R = rank(A) * d_head and not before, so the "
                  "rank requirement is a real property of the function class."),
        "why": ("This is the quantity section 10 calls the measure of optical complexity: "
                "the number of separable optical feature interactions required."),
        "if_it_fails": "The rank accounting in students.s4_exact_rank is wrong.",
    },
}

# ---------------------------------------------------------------------------
# standing caveats that must travel with every number
# ---------------------------------------------------------------------------

CAVEATS = {
    "s4_exact_rank_on_real_heads": (
        "S4 represents T1 exactly only at R = rank(A) * d_head, which is ~4096 for a real "
        "d_head = 64 head -- far above the R <= 256 of the sweep. On real data the S4-S3 "
        "gap therefore measures what the trilinear term buys AT A GIVEN OPTICAL MODE "
        "COUNT, not what the trilinear function class can ultimately do."),
    "nested_ladder_deviates_from_sections_16_17": (
        "Sections 16 and 17 give pure forms with no affine base, because they describe a "
        "strict machine with no reference field. The ladder here is nested on a shared "
        "affine base, justified by section 1.6 (a coherent reference field puts constant "
        "and linear terms into the detector output for free)."),
    "s2_pca_not_nested_with_s2_als": (
        "The PCA-quadratic and the rank-R ALS quadratic are not nested and neither "
        "strictly dominates: PCA keeps high-variance directions, not high-predictive "
        "ones. Both are recorded; the honest upper bound is the better of the two."),
    "layer_0_is_a_positive_control": (
        "At layer 0 the hidden state is embedding+position(+segment) then LayerNorm, so at "
        "a fixed position h_j lives on a finite set of size |V| and h.h is exactly linear "
        "in a one-hot code. Success there is guaranteed by construction and says nothing "
        "about the manifold hypothesis."),
    "t1b_is_a_diagnostic": (
        "T1b zeroes the head's biases to isolate the pure cubic. It is no longer a real "
        "trained head and is never a headline result."),
}


def block() -> dict:
    """The whole pre-registration, for embedding in summary.json."""
    return {
        "cases_A_to_F": CASES,
        "synthetic_expectations": SYNTHETIC_EXPECTATIONS,
        "standing_caveats": CAVEATS,
        "source": "d2nn_attention_math_and_experiment.md sections 10, 16, 17, 22, 24; "
                  "STAGE_MINUS1_BRIEF.md Parts 2-5",
    }
