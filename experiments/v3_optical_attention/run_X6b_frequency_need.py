"""X6b -- Is frequency multiplexing still needed?

A short analysis section, not a simulation (the brief says so explicitly), so
this script emits data.csv + summary.json + a readable markdown verdict and
records no raw.mat / figures, with the reason stated rather than left blank.

v3 inherited the frequency comb from v2, where it existed to address N^2 token
PAIRS. In v3 tokens do not interfere and the configurable plane supplies the
multiplication, so the comb has to re-justify itself from scratch.

THE GOVERNING PHYSICAL FACT, which decides almost every row below:
the programmable plane is ONE physical object. m(x,y) modulates every optical
frequency present in the aperture at the same instant (up to the dispersion
measured in X2). Frequency multiplexing can therefore only ever parallelise
operations that SHARE THE SAME PLANE STATE m. Any two computations needing
different m must be separated in TIME, no matter how many carriers exist.
"""
from __future__ import annotations

import json
import time

import pandas as pd

import v3_py as V

REGIMES = [
    dict(
        regime="decode (one token at a time)",
        frequency_still_needed="no",
        carriers_required=1,
        reasoning=(
            "Exactly one token is in the aperture. Tokens never interfere, so there "
            "is nothing to separate. The r modes of that single token are already "
            "separated SPATIALLY by the aperture, which is what X1 counts. A comb "
            "would carry redundant copies of the same computation."),
    ),
    dict(
        regime="simultaneous prompt loading (many tokens at once)",
        frequency_still_needed="no",
        carriers_required=1,
        reasoning=(
            "The write path m_t = sum_j g(z_j) is computed ELECTRONICALLY by the "
            "shared writer g and then written once to the plane. Loading is a DAC "
            "operation, not an optical one, so no optical multiplexing applies."),
    ),
    dict(
        regime="multi-token parallel processing during prefill",
        frequency_still_needed="no",
        carriers_required=1,
        reasoning=(
            "This is the case that looks like it needs a comb and does not. Causal "
            "prefill requires a DIFFERENT plane state m_t for every token t (m_t is "
            "the running sum up to t). Because one physical plane holds one m at a "
            "time, the T per-token passes must be serialised regardless of how many "
            "carriers are available. A comb cannot parallelise prefill. The only "
            "things that could are chunked/non-causal approximations or physically "
            "replicating the plane -- neither is a frequency question."),
    ),
    dict(
        regime="token identity where tokens must coexist in the aperture",
        frequency_still_needed="no",
        carriers_required=1,
        reasoning=(
            "In v3 tokens never coexist: the architecture's defining property is "
            "that Delta z_t depends on z_t and m_t only, with no token-token "
            "interference. The premise of this regime does not arise."),
    ),
    dict(
        regime="multiplexed model channels / head groups",
        frequency_still_needed="only under a condition that does not hold",
        carriers_required=1,
        reasoning=(
            "Distinct head groups carry distinct context states, hence distinct m. "
            "By the governing fact they cannot share the plane at the same instant, "
            "so frequency does not separate them either. Running head groups in "
            "parallel needs separate aperture REGIONS (space multiplexing) or "
            "separate planes -- not separate carriers."),
    ),
    dict(
        regime="experimental convenience / calibration",
        frequency_still_needed="yes",
        carriers_required="2+ (characterisation only, not in the datapath)",
        reasoning=(
            "Measuring A(f) to build the X2 predistortion, and tracking drift over "
            "temperature, genuinely needs more than one frequency. This is bench "
            "instrumentation, not a datapath requirement, and it does not put a comb "
            "in the deployed system."),
    ),
]


def main(seed: int = V.SEED_DEFAULT):
    t0 = time.time()
    df = pd.DataFrame(REGIMES)

    out_dir = V.RESULTS_ROOT / "X6b_frequency_need"
    out_dir.mkdir(parents=True, exist_ok=True)

    md = ["# X6b — Is frequency multiplexing still needed?\n",
          "**Verdict: no, not in the datapath. Decode needs 1 carrier; prefill needs "
          "1 carrier.**\n",
          "## Governing physical fact\n",
          "The programmable plane is one physical object. `m(x,y)` modulates every "
          "optical frequency present at that instant. Frequency multiplexing can only "
          "parallelise operations that share the same `m`; anything needing a "
          "different `m` must be separated in time, however many carriers exist.\n",
          "## Per-regime verdict\n",
          "| regime | frequency needed? | carriers | reasoning |",
          "|---|---|---|---|"]
    for r in REGIMES:
        md.append(f"| {r['regime']} | **{r['frequency_still_needed']}** | "
                  f"{r['carriers_required']} | {r['reasoning']} |")
    md += [
        "\n## Consequence\n",
        "A single carrier suffices in decode. That removes the entire "
        "cross-frequency problem of **X2** from the decode datapath — no comb, no "
        "per-line operator drift, no per-line predistortion, and none of the "
        "`r² = 1024` complex calibration coefficients per line that X2 costs out.\n",
        "This is a result in v3's favour and it should be stated positively rather "
        "than as the absence of a feature. It also means X2's measured drift binds "
        "only on the *characterisation* bench and on any future variant that "
        "reintroduces multiple carriers — not on the deployed decode path.\n",
        "**Do not retain the comb merely because v2 had one.** v2 needed it to "
        "address `N²` token pairs; v3 has no token pairs.\n",
    ]
    (out_dir / "verdict.md").write_text("\n".join(md), encoding="utf-8")

    summary = dict(
        experiment="X6b_frequency_need",
        status="ran_analysis_only",
        config=dict(seed=seed,
                    note="analysis section, no simulation -- per the experiment brief"),
        results=dict(carriers_required_decode=1,
                     carriers_required_prefill=1,
                     comb_required_in_datapath=False,
                     comb_required_for_calibration=True),
        units=dict(carriers_required_decode="count",
                   carriers_required_prefill="count"),
        runtime_s=time.time() - t0,
        notes=(
            "No raw.mat and no figures are written for this experiment: it is an "
            "analysis section with no simulated arrays, and emitting an empty .mat "
            "would be worse than saying so. The full argument is in verdict.md and "
            "the per-regime table is in data.csv. "
            "Headline: a single carrier suffices in decode, which removes X2's "
            "cross-frequency drift from the decode datapath entirely."),
    )
    V.write_outputs("X6b_frequency_need", summary, df, None)
    print("\n".join(md))
    return df


if __name__ == "__main__":
    main()
