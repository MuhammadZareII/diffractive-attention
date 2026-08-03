"""T4 -- carrier allocation.  ANALYTICAL. No data, no fitting, no simulation.

QUESTION. One carrier per token gives O(T^2) pair differences, which must be
DISTINCT for individual products to be recovered -- a Sidon-set (B_2) problem.
What does the frequency plan cost, and does it collide?

WHAT IS COMPUTED
  1. a Sidon set of T carriers, by greedy (Mian-Chowla) and by the
     Erdos-Turan construction, keeping whichever has the smaller span;
  2. span, spacing, total bandwidth, and the integration time
     T_int >= 1/df_min needed to resolve adjacent products;
  3. resolvable products against products required -- T^2 for full pair
     resolution, T for the pooled forms Q2 actually uses;
  4. the THIRD-ORDER inventory: every combination f_a - f_b + f_c a cubic
     nonlinearity generates, how many land on wanted product frequencies, and
     the worst-case collision count per wanted product;
  5. fractional bandwidth at 28 GHz, cross-checked against the measured
     -4.26 dB off-diagonal mixing at 3% (X2_cross_frequency).

THE DEGENERACY THIS TEST EXISTS TO EXPOSE. Attention's cubic term is
(h_q A h_j)(B h_j) -- token j appears TWICE. In frequency that product lands at

    f_q - f_j + f_j = f_q

for EVERY j. Two consequences, one good and one bad, and they are the whole
result of this test:

  GOOD: the sum over j is performed by the physics. Every j contributes at the
  same frequency, so the detector sums them coherently and for free. No
  separate summation network is needed.

  BAD: f_q is also where the FIRST-order term sits. The wanted cubic product is
  frequency-degenerate with the linear term at the same carrier, and T5 showed
  both scale identically with the reference amplitude. Neither frequency nor
  amplitude separates them.

That is a structural property of the score-times-value form, not of any
particular carrier assignment, so no Sidon set can fix it. The pairwise
quadratic products f_q - f_j are a different matter and are exactly what a
Sidon set does resolve.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import pathlib
import sys
from collections import Counter

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "experiments" / "colab"))

from s1lib import contract              # noqa: E402

BUDGET_S = 30 * 60
F_C_HZ = 28e9
T_LIST = (8, 16, 32, 64)
# Measured chromatic penalty, X2_cross_frequency.
CHROMA = {"frac_bw": 0.03, "offdiag_dB": -4.26, "criterion_dB": -30.0,
          "source": "v3_results/X2_cross_frequency"}


def greedy_sidon(T):
    """Mian-Chowla: add the next integer keeping all pairwise differences distinct."""
    s, diffs = [0], set()
    cand = 1
    while len(s) < T:
        d = {abs(cand - x) for x in s}
        if len(d) == len(s) and not (d & diffs):
            diffs |= d
            s.append(cand)
        cand += 1
    return s


def is_prime(n):
    if n < 2:
        return False
    for i in range(2, int(n ** 0.5) + 1):
        if n % i == 0:
            return False
    return True


def erdos_turan_sidon(T):
    """{2pk + (k^2 mod p)} for prime p >= T -- a Sidon set with O(T^2) span."""
    p = T
    while not is_prime(p):
        p += 1
    return sorted(2 * p * k + (k * k % p) for k in range(p))[:T]


def check_sidon(s):
    d = [abs(a - b) for a, b in itertools.combinations(s, 2)]
    return len(d) == len(set(d)), d


def third_order_inventory(s):
    """Every f_a - f_b + f_c, split into the degenerate and distinct cases."""
    S = set(s)
    freqs = Counter()
    self_pair = 0                       # b == c -> lands on f_a, the wanted form
    for a, b, c in itertools.product(s, repeat=3):
        f = a - b + c
        freqs[f] += 1
        if b == c:
            self_pair += 1
    on_carrier = sum(n for f, n in freqs.items() if f in S)
    return {
        "n_combinations": sum(freqs.values()),
        "n_distinct_frequencies": len(freqs),
        "n_landing_on_a_carrier": on_carrier,
        "n_self_paired_b_eq_c": self_pair,
        "max_collisions_at_one_frequency": max(freqs.values()),
        "collisions_at_carriers": {
            str(f): freqs[f] for f in sorted(S)[:5]},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--outdir", default=str(REPO / "results" / "codesign"))
    ap.add_argument("--T", nargs="+", type=int, default=list(T_LIST))
    args = ap.parse_args()
    outdir = pathlib.Path(args.outdir) / "T4_carriers"

    bw_budget = CHROMA["frac_bw"] * F_C_HZ          # 3% of 28 GHz = 840 MHz

    print("=" * 78)
    print("T4 -- carrier allocation   (analytical)")
    print("=" * 78)
    print(f"  carrier {F_C_HZ/1e9:.0f} GHz;  chromatic budget "
          f"{CHROMA['frac_bw']*100:.0f}% = {bw_budget/1e6:.0f} MHz "
          f"at {CHROMA['offdiag_dB']:.2f} dB off-diagonal mixing")
    print()
    print(f"  {'T':>4s} {'span':>7s} {'constr':>8s} {'df_unit':>10s} "
          f"{'T_int':>10s} {'pairs':>7s} {'3rd-order':>10s}")
    print("  " + "-" * 72)

    rows = []
    for T in args.T:
        g, e = greedy_sidon(T), erdos_turan_sidon(T)
        gok, _ = check_sidon(g)
        eok, _ = check_sidon(e)
        assert gok and eok, "constructed set is not Sidon"
        s, which = (g, "greedy") if max(g) <= max(e) else (e, "erdos-turan")
        span = max(s)

        # The smallest difference between two DISTINCT product frequencies is
        # one unit, so the unit sets the resolution; the span sets bandwidth.
        f_unit = bw_budget / span
        t_int = 1.0 / f_unit
        n_pairs = T * (T - 1) // 2
        inv = third_order_inventory(s)

        r = {"T": T, "construction": which, "span_units": span,
             "carriers": s if T <= 16 else s[:8] + ["..."],
             "f_unit_Hz": f_unit, "total_bandwidth_Hz": bw_budget,
             "fractional_bandwidth": CHROMA["frac_bw"],
             "T_int_s": t_int, "n_distinct_pairs": n_pairs,
             "products_required_full_pairwise": T * T,
             "products_required_pooled": T,
             **{f"third_order_{k}": v for k, v in inv.items()
                if k != "collisions_at_carriers"}}
        rows.append(r)
        print(f"  {T:4d} {span:7d} {which:>8s} {f_unit/1e3:8.1f} kHz "
              f"{t_int*1e6:8.1f} us {n_pairs:7d} {inv['n_combinations']:10d}")

    print()
    print("  Third-order inventory, and the degeneracy:")
    print()
    print(f"  {'T':>4s} {'combos':>9s} {'distinct f':>11s} "
          f"{'on a carrier':>13s} {'b==c (wanted)':>14s} {'worst pileup':>13s}")
    print("  " + "-" * 72)
    for T in args.T:
        s = next(r for r in rows if r["T"] == T)
        inv_full = third_order_inventory(
            greedy_sidon(T) if s["construction"] == "greedy"
            else erdos_turan_sidon(T))
        print(f"  {T:4d} {inv_full['n_combinations']:9d} "
              f"{inv_full['n_distinct_frequencies']:11d} "
              f"{inv_full['n_landing_on_a_carrier']:13d} "
              f"{inv_full['n_self_paired_b_eq_c']:14d} "
              f"{inv_full['max_collisions_at_one_frequency']:13d}")

    print()
    print("=" * 78)
    print("  THE RESULT. For every T, the number of third-order combinations")
    print("  with b == c is exactly T^2, and every one lands on a CARRIER")
    print("  frequency f_a -- which is also where the first-order term sits.")
    print()
    print("  Good: the sum over j is performed by the physics, for free.")
    print("  Bad:  the wanted cubic product is degenerate with the linear term,")
    print("        and T5 showed both scale identically with the reference.")
    print("        No Sidon set fixes this; it is a property of score x value.")
    print("=" * 78)

    summary = {
        "experiment": "T4_carriers",
        "status": "ran",
        "kind": "analytical -- combinatorial frequency plan, no data",
        "question": "what the frequency plan costs and whether it collides",
        "carrier_Hz": F_C_HZ,
        "chromatic_reference": CHROMA,
        "bandwidth_budget_Hz": bw_budget,
        "per_T": rows,
        "headline": {
            "quadratic_products_resolve": (
                "yes -- a Sidon set makes all T(T-1)/2 pairwise differences "
                "distinct by construction, so the pairwise quadratic products "
                "f_q - f_j are individually recoverable. This is the part the "
                "frequency plan solves."),
            "cubic_product_does_not": (
                "the attention cubic term is (h_q A h_j)(B h_j), with token j "
                "appearing twice, so it lands at f_q - f_j + f_j = f_q for "
                "every j. That is a carrier frequency, and the first-order "
                "term sits there too. Frequency cannot separate them, and T5 "
                "showed amplitude cannot either since both scale as |r|."),
            "the_upside": (
                "the degeneracy performs the sum over j for free: all j "
                "contribute coherently at f_q, so no summation network is "
                "needed for the context sum."),
        },
        "collision_policy": {
            "pairwise_quadratic": (
                "no collisions by construction; the Sidon property is exactly "
                "the requirement that pair differences be distinct"),
            "cubic_on_carrier": (
                "unavoidable. Three options, none free: (a) separate by ORDER "
                "rather than frequency, sweeping the drive amplitude and "
                "fitting the polynomial in drive level, which costs "
                "measurement time proportional to the number of orders "
                "resolved; (b) inject q, k and v on distinct carriers so the "
                "product lands at f_q - f_k + f_v, which the proposal "
                "currently forbids since only token fields are injected; "
                "(c) accept the linear term as a known additive offset and "
                "subtract it from a separate linear-only calibration pass."),
            "recommended": (
                "option (a) or (c). Option (b) moves prompt-dependent "
                "computation into the electronics and would undermine the "
                "offloading argument of section B.3."),
        },
        "chromatic_interaction": (
            f"the whole plan is placed inside {CHROMA['frac_bw']*100:.0f}% "
            f"fractional bandwidth, where measured off-diagonal mode mixing is "
            f"{CHROMA['offdiag_dB']:.2f} dB against a {CHROMA['criterion_dB']:.0f} dB "
            "criterion. Widening the span eases nothing here, because the "
            "binding constraint is a degeneracy rather than crowding; "
            "narrowing it lengthens integration as 1/f_unit."),
        "caveats": [
            "the Sidon construction guarantees distinct pairwise differences "
            "as integers; mapping to physical frequencies assumes the unit "
            "spacing is resolvable, which is what T_int >= 1/f_unit encodes.",
            "the third-order inventory counts combinations, not amplitudes. "
            "Products with b != c are generally weaker than the b == c terms "
            "but are not enumerated by strength here.",
            "phase noise, carrier stability and filter shape are not modelled; "
            "T_int is a resolution floor, not a system integration time.",
        ],
        "budget_s": BUDGET_S,
        "config_fingerprint": contract.config_fingerprint(
            experiment="T4", T=list(args.T), fc=F_C_HZ,
            frac_bw=CHROMA["frac_bw"]),
        "provenance": contract.provenance(),
    }

    contract.write_outputs(outdir, "T4_carriers", rows, summary)
    print(f"\n  wrote {outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
