"""R3 -- Real transformer activations. The only route to a model-level claim.

PRE-REGISTERED FALSIFIER (verbatim from the round-2 brief, not revised):
    If real-activation M_99/r^2 sits above ~50% across layers, the compression
    premise fails on real data and v3 must drop all language-model-scale claims
    and stand purely on the PoC.

NOTE ON THE FALSIFIER'S METRIC, recorded before running. The brief motivates
this threshold by citing round 1 as giving "36% -> 24% -> 15% of r^2 as r goes
16 -> 32 -> 64" for the correlated ensemble. Those numbers are round 1's
**M_90/r^2 under the IDENTITY feature map** (0.355 / 0.240 / 0.152), not M_99.
Round 1's actual M_99/r^2 for that ensemble is 0.656 / 0.530 / 0.406, and no
synthetic ensemble in round 1 had M_99/r^2 below 0.40. Taken literally, then,
the falsifier is close to guaranteed to trigger regardless of what real data
does -- it is compared against a quantity ~2-4x larger than the one that
motivated it.

We therefore do BOTH, without revising the pre-registration:
  * evaluate the falsifier exactly as written, on M_99/r^2;
  * additionally report M_90/r^2, which is the quantity the brief's own trend
    line refers to, so the reader can judge the premise on a like-for-like
    basis against round 1.

Everything is reported PER LAYER and PER HEAD GROUP -- never averaged away.

Run:  python run_R3_real_activations.py
"""
from __future__ import annotations

import math
import time
import warnings

import numpy as np
import pandas as pd
import torch

import v3_py as V

warnings.filterwarnings("ignore")

FALSIFIER = ("If real-activation M_99/r^2 sits above ~50% across layers, the "
             "compression premise fails on real data and v3 must drop all "
             "language-model-scale claims and stand purely on the PoC.")

MODEL = "gpt2"
N_PROMPTS = 3000
T_REF = 128
BATCH = 16
R_LIST = [16, 32]


def elu1(x):
    return np.where(x > 0, x + 1.0, np.exp(np.clip(x, -30, 0)))


def load_model():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    mdl = AutoModelForCausalLM.from_pretrained(MODEL).eval()
    c = mdl.config
    return tok, mdl, c.n_layer, c.n_head, c.n_embd // c.n_head


def real_prompts(tok, n, T):
    """n token sequences of exactly length T from a real corpus."""
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
    it = iter(ds)
    out, buf = [], []
    while len(out) < n:
        txt = next(it)["text"]
        if not txt.strip():
            continue
        buf.extend(tok(txt)["input_ids"])
        while len(buf) >= T and len(out) < n:
            out.append(buf[:T]); buf = buf[T:]
    return torch.tensor(out)


@torch.no_grad()
def kv_all_layers(mdl, ids):
    """(K, V) for EVERY layer from ONE forward pass, each (n, T, n_head, d_head).

    transformers v5 returns a DynamicCache whose per-layer entries expose
    .keys/.values as (batch, n_head, T, d_head). Extracting all layers per
    forward rather than re-running the model per layer is a 12x saving on
    GPT-2 small and changes nothing numerically.
    """
    out = mdl(ids.to(next(mdl.parameters()).device), use_cache=True)
    Ks, Vs = [], []
    for L in out.past_key_values.layers:
        Ks.append(L.keys.permute(0, 2, 1, 3).float().cpu().numpy())
        Vs.append(L.values.permute(0, 2, 1, 3).float().cpu().numpy())
    return Ks, Vs


def proj(r, d, g):
    """Fixed random orthonormal d -> r projection. r is the OPTICAL mode count
    set by X1/X3 hardware, not the model's head dimension, so the real head must
    be projected down to it -- that is the quantity v3 has to pay for."""
    Q, _ = np.linalg.qr(g.standard_normal((d, r)))
    return Q


def main(seed: int = V.SEED_DEFAULT):
    t0 = time.time()
    fal = V.Falsifier(FALSIFIER)
    tok, mdl, n_layer, n_head, d_head = load_model()
    mdl = mdl.to(V.DEVICE)
    print(f"[R3] {MODEL}: {n_layer} layers x {n_head} heads, d_head={d_head}")

    ids = real_prompts(tok, N_PROMPTS, T_REF)
    print(f"[R3] {len(ids)} real prompts of length {T_REF} from wikitext-103")

    # One accumulator per (layer, head), for ONE r at a time. All layers are
    # still extracted from a single forward pass, but holding both r values
    # simultaneously needs 12x12x(1024^2 + 256^2) float64 ~ 1.2 GB and fell over
    # when another experiment was resident. Looping the corpus once per r costs
    # a second set of GPT-2 forwards (~4 min) and halves peak memory.
    rows = []
    n_batch = math.ceil(len(ids) / BATCH)
    for r in R_LIST:
        g = np.random.default_rng(seed + r)
        Pk, Pv = proj(r, d_head, g), proj(r, d_head, g)
        accs = {(l, h): V.CovAccumulator(r * r)
                for l in range(n_layer) for h in range(n_head)}
        accp = {(l, h): V.CovAccumulator(r)
                for l in range(n_layer) for h in range(n_head)}
        accv = {(l, h): V.CovAccumulator(r)
                for l in range(n_layer) for h in range(n_head)}

        for bi, i in enumerate(range(0, len(ids), BATCH)):
            Ks, Vs = kv_all_layers(mdl, ids[i:i + BATCH])
            for l in range(n_layer):
                for h in range(n_head):
                    ph = elu1(Ks[l][:, :, h, :] @ Pk)
                    vv = Vs[l][:, :, h, :] @ Pv
                    S = np.matmul(ph.transpose(0, 2, 1), vv)
                    accs[(l, h)].add(
                        np.transpose(S, (0, 2, 1)).reshape(S.shape[0], r * r))
                    accp[(l, h)].add(ph.reshape(-1, r))
                    accv[(l, h)].add(vv.reshape(-1, r))
            if bi % 40 == 0 or bi == n_batch - 1:
                print(f"  r={r} batch {bi+1}/{n_batch}  ({time.time()-t0:.0f}s)")

        for layer in range(n_layer):
            for h in range(n_head):
                a = accs[(layer, h)]
                lam, _ = a.eigh()
                rp = V.debiased_participation_ratio(accp[(layer, h)].cov(),
                                                    accp[(layer, h)].n)
                rv = V.debiased_participation_ratio(accv[(layer, h)].cov(),
                                                    accv[(layer, h)].n)
                m90 = V.components_for_variance(lam, .90)
                m95 = V.components_for_variance(lam, .95)
                m99 = V.components_for_variance(lam, .99)
                rows.append(dict(
                    experiment="R3", source="real", model=MODEL, layer=layer,
                    head_group=h, r=r, r_squared=r * r, context_length=T_REF,
                    n_prompts=a.n, n_over_d=a.n / (r * r),
                    effective_rank=V.participation_ratio(lam),
                    effective_rank_debiased=V.debiased_participation_ratio(a.cov(), a.n),
                    rho_phi=rp, rho_v=rv, rho_product_predicted=rp * rv,
                    M_90=m90, M_95=m95, M_99=m99,
                    M_90_over_r_squared=m90 / (r * r),
                    M_95_over_r_squared=m95 / (r * r),
                    M_99_over_r_squared=m99 / (r * r)))
        del accs, accp, accv

    df = pd.DataFrame(rows)
    for r in R_LIST:
        for layer in range(n_layer):
            d = df[(df.r == r) & (df.layer == layer)]
            print(f"  r={r} layer={layer:2d}  M90/r2={d.M_90_over_r_squared.mean():.3f}  "
                  f"M99/r2={d.M_99_over_r_squared.mean():.3f}")
    out_dir = V.RESULTS_ROOT / "R3_real_activations"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── falsifier, exactly as written: M_99/r^2 above ~50% across layers ─
    per_layer99 = df.groupby(["r", "layer"]).M_99_over_r_squared.mean()
    frac_above = float((per_layer99 > 0.50).mean())
    fal.evaluate(
        triggered=frac_above > 0.5,
        evidence=(f"M_99/r^2 per (r,layer): mean={per_layer99.mean():.3f}, "
                  f"min={per_layer99.min():.3f}, max={per_layer99.max():.3f}; "
                  f"{frac_above:.0%} of layer/r cells exceed 0.50. "
                  f"For reference on the brief's own trend line, M_90/r^2 "
                  f"mean={df.M_90_over_r_squared.mean():.3f}"))

    res = {"falsifier_frac_layers_M99_over_50pct": frac_above,
           "M99_over_r2_all_mean": float(df.M_99_over_r_squared.mean()),
           "M90_over_r2_all_mean": float(df.M_90_over_r_squared.mean())}
    for r in R_LIST:
        s = df[df.r == r]
        for q, col in (("90", "M_90_over_r_squared"), ("95", "M_95_over_r_squared"),
                       ("99", "M_99_over_r_squared")):
            m, lo, hi = V.mean_ci(s[col].values)
            res[f"M{q}_over_r2_r{r}_mean"] = m
            res[f"M{q}_over_r2_r{r}_ci_lo"] = lo
            res[f"M{q}_over_r2_r{r}_ci_hi"] = hi
        res[f"eff_rank_debiased_r{r}_mean"] = float(s.effective_rank_debiased.mean())

    # ── does compressibility keep improving with r? ─────────────────────
    # Round 1's correlated ensemble improved monotonically with r; any scaling
    # claim rests on that continuing. Two points (16, 32) is a direction, not a
    # trend -- reported as such.
    for q, col in (("90", "M_90_over_r_squared"), ("99", "M_99_over_r_squared")):
        v16 = float(df[df.r == 16][col].mean())
        v32 = float(df[df.r == 32][col].mean())
        res[f"M{q}_over_r2_trend_16_to_32"] = v32 - v16
        res[f"M{q}_over_r2_improves_with_r"] = bool(v32 < v16)

    # ── figures ─────────────────────────────────────────────────────────
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(R_LIST), figsize=(6.4 * len(R_LIST), 4.6),
                             squeeze=False, sharey=True)
    for ax, r in zip(axes[0], R_LIST):
        s = df[df.r == r]
        for h in sorted(s.head_group.unique()):
            ss = s[s.head_group == h].sort_values("layer")
            ax.plot(ss.layer, ss.M_99_over_r_squared, "-", alpha=.35, lw=1, color="C0")
            ax.plot(ss.layer, ss.M_90_over_r_squared, "-", alpha=.35, lw=1, color="C1")
        for col, c, lab in ((("M_99_over_r_squared"), "C0", "$M_{99}/r^2$"),
                            (("M_90_over_r_squared"), "C1", "$M_{90}/r^2$")):
            m = s.groupby("layer")[col].mean()
            ax.plot(m.index, m.values, "-o", color=c, lw=2.2, label=f"{lab} (mean)")
        ax.axhline(0.50, color="r", ls="--", label="falsifier 0.50")
        ax.set_xlabel("layer"); ax.set_title(f"r = {r}")
        ax.grid(alpha=.3); ax.legend(fontsize=8)
    axes[0][0].set_ylabel("components / $r^2$")
    fig.suptitle(f"R3 (real, {MODEL}): context-state compressibility, "
                 f"per layer and per head (thin lines = individual heads)")
    V.savefig(fig, out_dir, "real_compressibility_per_layer")

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for q, col, c in (("90", "M_90_over_r_squared", "C1"),
                      ("99", "M_99_over_r_squared", "C0")):
        mu = [df[df.r == r][col].mean() for r in R_LIST]
        ax.plot(R_LIST, mu, "-o", color=c, label=f"real $M_{{{q}}}/r^2$")
    # round-1 synthetic reference, correlated + elu1
    ax.plot([16, 32, 64], [0.656, 0.530, 0.406], "--s", color="C2",
            label="round-1 synthetic correlated $M_{99}/r^2$")
    ax.plot([16, 32, 64], [0.160, 0.089, 0.047], "--^", color="C3",
            label="round-1 synthetic correlated $M_{90}/r^2$")
    ax.set_xscale("log"); ax.set_xticks([16, 32, 64])
    ax.set_xticklabels(["16", "32", "64"])
    ax.set_xlabel("r"); ax.set_ylabel("components / $r^2$")
    ax.set_title("R3: real activations vs round-1 synthetic ensembles")
    ax.grid(alpha=.3); ax.legend(fontsize=8)
    V.savefig(fig, out_dir, "real_vs_synthetic")

    summary = dict(
        experiment="R3_real_activations", status="ran",
        falsifier=fal.text, falsifier_triggered=fal.triggered,
        falsifier_evidence=fal.evidence,
        config=dict(model=MODEL, n_layer=n_layer, n_head=n_head, d_head=d_head,
                    r_list=R_LIST, context_length=T_REF, n_prompts=N_PROMPTS,
                    device=V.DEVICE, dataset="Salesforce/wikitext:wikitext-103-raw-v1", seed=seed,
                    head_group_definition="one attention head",
                    feature_map="elu+1"),
        results=res,
        units={"M_90": "count", "M_99": "count",
               "M99_over_r2": "fraction of r^2",
               "effective_rank_debiased": "participation ratio"},
        runtime_s=time.time() - t0,
        notes=(
            "Real GPT-2 key/value activations over wikitext-103, NOT random tokens. "
            "Every row is one (r, layer, head); nothing is averaged away -- the "
            "means in `results` are a reading aid and data.csv carries the per-head "
            "detail. Head dimension (64) is projected to the optical r with a fixed "
            "random orthonormal map because r is set by X1/X3 hardware, not by the "
            "model. "
            "The falsifier is evaluated on M_99/r^2 exactly as pre-registered; "
            "M_90/r^2 is reported alongside because the brief's motivating trend "
            "line (36%/24%/15%) is round 1's M_90 under the identity feature map, "
            "not M_99. Both are in data.csv so the premise can be judged on a "
            "like-for-like basis. "
            "r is swept over {16, 32} only: two points give a direction, not a "
            "trend, and that limitation is stated rather than extrapolated past."),
    )
    V.write_outputs("R3_real_activations", summary, df, None)
    print(f"[R3] done in {time.time()-t0:.1f} s")
    return df


if __name__ == "__main__":
    main()
