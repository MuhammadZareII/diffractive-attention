# X6b — Is frequency multiplexing still needed?

**Verdict: no, not in the datapath. Decode needs 1 carrier; prefill needs 1 carrier.**

## Governing physical fact

The programmable plane is one physical object. `m(x,y)` modulates every optical frequency present at that instant. Frequency multiplexing can only parallelise operations that share the same `m`; anything needing a different `m` must be separated in time, however many carriers exist.

## Per-regime verdict

| regime | frequency needed? | carriers | reasoning |
|---|---|---|---|
| decode (one token at a time) | **no** | 1 | Exactly one token is in the aperture. Tokens never interfere, so there is nothing to separate. The r modes of that single token are already separated SPATIALLY by the aperture, which is what X1 counts. A comb would carry redundant copies of the same computation. |
| simultaneous prompt loading (many tokens at once) | **no** | 1 | The write path m_t = sum_j g(z_j) is computed ELECTRONICALLY by the shared writer g and then written once to the plane. Loading is a DAC operation, not an optical one, so no optical multiplexing applies. |
| multi-token parallel processing during prefill | **no** | 1 | This is the case that looks like it needs a comb and does not. Causal prefill requires a DIFFERENT plane state m_t for every token t (m_t is the running sum up to t). Because one physical plane holds one m at a time, the T per-token passes must be serialised regardless of how many carriers are available. A comb cannot parallelise prefill. The only things that could are chunked/non-causal approximations or physically replicating the plane -- neither is a frequency question. |
| token identity where tokens must coexist in the aperture | **no** | 1 | In v3 tokens never coexist: the architecture's defining property is that Delta z_t depends on z_t and m_t only, with no token-token interference. The premise of this regime does not arise. |
| multiplexed model channels / head groups | **only under a condition that does not hold** | 1 | Distinct head groups carry distinct context states, hence distinct m. By the governing fact they cannot share the plane at the same instant, so frequency does not separate them either. Running head groups in parallel needs separate aperture REGIONS (space multiplexing) or separate planes -- not separate carriers. |
| experimental convenience / calibration | **yes** | 2+ (characterisation only, not in the datapath) | Measuring A(f) to build the X2 predistortion, and tracking drift over temperature, genuinely needs more than one frequency. This is bench instrumentation, not a datapath requirement, and it does not put a comb in the deployed system. |

## Consequence

A single carrier suffices in decode. That removes the entire cross-frequency problem of **X2** from the decode datapath — no comb, no per-line operator drift, no per-line predistortion, and none of the `r² = 1024` complex calibration coefficients per line that X2 costs out.

This is a result in v3's favour and it should be stated positively rather than as the absence of a feature. It also means X2's measured drift binds only on the *characterisation* bench and on any future variant that reintroduces multiple carriers — not on the deployed decode path.

**Do not retain the comb merely because v2 had one.** v2 needed it to address `N²` token pairs; v3 has no token pairs.
