"""R7 -- The regularised writer. Run first; decisive for r = 32.

HYPOTHESIS. The r = 32 writability failure is a property of the UNREGULARISED
pseudo-inverse, not of the architecture. Total realisation error under a finite
plane behaves as max(truncation residual, quantisation error), so there is an
interior optimum in the pseudo-inverse tolerance that the programme never
evaluated -- R6 sat at machine precision, which minimises residual and maximises
amplification.

PRE-REGISTERED FALSIFIER (fixed before running, not revised afterwards):
    If the minimum-over-tolerance 8-bit realisation error at r = 32 stays above
    0.5 for EVERY mask family, then no choice of regularisation rescues r = 32
    and the paper's current negative verdict stands as written.

No engine. Pure NumPy/SciPy on X3_memory_block/AB_export.mat.

BIT-DEPTH CONVENTION -- pinned here, because HANDOFF.md item 3 records that it
never was. Primary convention follows run_R6.py exactly so the numbers are
comparable: I and Q are quantised SEPARATELY, uniformly, to n bits signed over
[-max|m|, +max|m|] with the scale taken per prompt. An amplitude/phase variant
(the convention X3b/R1 used) is reported alongside, because the two are NOT the
same and the paper currently calls both "8-bit".

VEC CONVENTION: row-major, matching run_R6.py (`np.outer(a,b).ravel()` and
`S.ravel()`). Internally consistent; ||D^+||_F is invariant to the choice.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy.io import loadmat

import v3_py as V

FALSIFIER = ("If the minimum-over-tolerance 8-bit realisation error at r = 32 "
             "stays above 0.5 for EVERY mask family, then no choice of "
             "regularisation rescues r = 32 and the paper's current negative "
             "verdict stands as written.")

TOLS = [2e-13, 1e-6, 1.22e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
MUS = [1e-16, 1e-12, 1e-9, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
N_SEEDS = 5
N_PROMPTS = 30
T_GRID = [4, 16, 64, 256]
FAMS = {"trained_AoA": ("A_r{r}", "B_r{r}"),
        "random": ("A_r{r}_random", "B_r{r}_random"),
        "optimised": ("A_r{r}_optimised", "B_r{r}_optimised")}


def dictionary(A, B):
    r, Mc = A.shape
    D = np.empty((r * r, Mc), dtype=complex)
    for p in range(Mc):
        D[:, p] = np.outer(A[:, p], B[p, :]).ravel()      # row-major, = R6
    return D


def elu1(x):
    return np.where(x.real > 0, x, np.exp(np.clip(x.real, -30, 0)) - 1 + 0j)


def synth_prompts(rng, r, T, n):
    dm = 4 * r
    Wk = rng.normal(size=(dm, r)) / np.sqrt(dm)
    Wv = rng.normal(size=(dm, r)) / np.sqrt(dm)
    out = []
    for _ in range(n):
        Z = rng.normal(size=(T, dm))
        K, Vv = elu1(Z @ Wk), Z @ Wv
        terms = [np.outer(K[j], Vv[j]) for j in range(T)]
        out.append((terms, sum(terms)))
    return out


def real_prompts(r, T, n, layer, head, seed):
    """Real GPT-2 context states. Cheap: we need the states, not covariances."""
    import warnings, torch
    warnings.filterwarnings("ignore")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from datasets import load_dataset
    tok = AutoTokenizer.from_pretrained("gpt2")
    mdl = AutoModelForCausalLM.from_pretrained("gpt2").eval()
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1",
                      split="train", streaming=True)
    it = iter(ds); ids, buf = [], []
    while len(ids) < n:
        t = next(it)["text"]
        if not t.strip():
            continue
        buf.extend(tok(t)["input_ids"])
        while len(buf) >= T and len(ids) < n:
            ids.append(buf[:T]); buf = buf[T:]
    g = np.random.default_rng(seed)
    Pk, _ = np.linalg.qr(g.standard_normal((64, r)))
    Pv, _ = np.linalg.qr(g.standard_normal((64, r)))
    out = []
    with torch.no_grad():
        for i in range(0, len(ids), 8):
            o = mdl(torch.tensor(ids[i:i + 8]), use_cache=True)
            L = o.past_key_values.layers[layer]
            K = L.keys.permute(0, 2, 1, 3)[:, :, head, :].float().numpy() @ Pk
            Vv = L.values.permute(0, 2, 1, 3)[:, :, head, :].float().numpy() @ Pv
            K = elu1(K.astype(complex))
            for b in range(K.shape[0]):
                terms = [np.outer(K[b, j], Vv[b, j]) for j in range(T)]
                out.append((terms, sum(terms)))
    return out[:n]


def quant_iq(m, bits):
    """R6's convention: I and Q separately, uniform, scaled by max|m|."""
    lv = 2 ** (bits - 1) - 1
    sc = np.abs(m).max()
    return (np.round(m.real / sc * lv) + 1j * np.round(m.imag / sc * lv)) * sc / lv


def quant_ap(m, bits):
    """X3b/R1's convention: amplitude and phase separately."""
    lv = 2 ** bits - 1
    a, ph = np.abs(m), np.angle(m)
    amax = max(a.max(), 1e-300)
    aq = np.round(a / amax * lv) / lv * amax
    pq = np.round((ph + np.pi) / (2 * np.pi) * lv) / lv * 2 * np.pi - np.pi
    return aq * np.exp(1j * pq)


def evaluate(Dp, A, B, prompts, rng, r, check_additive=False):
    """Metrics for one regularised inverse over one prompt set.

    ADDITIVITY: D^+_tol is linear, so sum_j D^+ vec(s_j) == D^+ vec(S) exactly.
    Building it term by term costs T matrix-vector products per prompt and is
    the dominant expense at T = 256, so it is computed only when
    check_additive is set -- once per configuration, which is what verifying a
    linearity identity requires. Elsewhere the direct path is used, and the
    max discrepancy from the check is reported so the substitution is auditable.
    """
    rec, add, amp, q8i, q6i, q8a, w1, w5 = ([] for _ in range(8))
    for terms, S in prompts:
        nS = np.linalg.norm(S)
        m = Dp @ S.ravel()
        msum = sum(Dp @ t.ravel() for t in terms) if check_additive else m
        rec.append(np.linalg.norm((A * m) @ B - S) / nS)
        add.append(np.linalg.norm((A * msum) @ B - S) / nS)
        amp.append(np.linalg.norm(msum) / nS)
        q8i.append(np.linalg.norm((A * quant_iq(msum, 8)) @ B - S) / nS)
        q6i.append(np.linalg.norm((A * quant_iq(msum, 6)) @ B - S) / nS)
        q8a.append(np.linalg.norm((A * quant_ap(msum, 8)) @ B - S) / nS)
        for lst, we in ((w1, 0.01), (w5, 0.05)):
            mw = msum * (1 + we * (rng.normal(size=msum.shape)
                                   + 1j * rng.normal(size=msum.shape)))
            lst.append(np.linalg.norm((A * mw) @ B - S) / nS)
    f = lambda a: float(np.mean(a))
    return dict(recon_rel_err=f(rec), additive_rel_err=f(add),
                coef_amplification=f(amp), q8_iq=f(q8i), q6_iq=f(q6i),
                q8_ampphase=f(q8a), write1pct=f(w1), write5pct=f(w5),
                additive_matches_direct=float(np.max(np.abs(
                    np.array(add) - np.array(rec)))))


def main(seed: int = V.SEED_DEFAULT):
    t0 = time.time()
    fal = V.Falsifier(FALSIFIER)
    ab = loadmat(str(V.RESULTS_ROOT / "X3_memory_block" / "AB_export.mat"))
    rows, dictrows = [], []

    for r in (16, 32):
        for fam, (ak, bk) in FAMS.items():
            ka, kb = ak.format(r=r), bk.format(r=r)
            if ka not in ab:
                print(f"  [skip] {fam} r={r}: {ka} absent")
                continue
            A, B = ab[ka], ab[kb]
            D = dictionary(A, B)
            U, s, Vh = np.linalg.svd(D, full_matrices=False)
            dm = V.dict_metrics(D, A=A, B=B, r=r, M_cell=A.shape[1])
            dictrows.append(dict(r=r, family=fam, **dm))
            print(f"\n[R7] r={r} {fam}: cond={dm['cond']:.4g} "
                  f"|D|_F^2={dm['D_frob_sq']:.4g} "
                  f"pinvF/r={dm['pinv_frob_over_r']:.4g} "
                  f"thrB={dm.get('throughput_B',np.nan):.4g}")

            for sd in range(N_SEEDS):
                rng = np.random.default_rng(seed + 101 * sd + r)
                for T in T_GRID:
                    P = synth_prompts(rng, r, T, N_PROMPTS)
                    for tol in TOLS:
                        k = int((s > tol * s[0]).sum())
                        Dp = (Vh[:k].conj().T * (1 / s[:k])) @ U[:, :k].conj().T
                        # additivity verified at the two tolerances that matter
                        chk = tol in (2e-13, 3e-3)
                        m = evaluate(Dp, A, B, P, rng, r, check_additive=chk)
                        rows.append(dict(experiment="R7", source="synthetic",
                                         r=r, family=fam, reg="truncate",
                                         param=tol, retained_rank=k, seed=sd,
                                         context_length=T,
                                         pinv_frob_over_r=np.linalg.norm(Dp)/r,
                                         **m))
                    if T == 64:            # Tikhonov arm on the reference T only
                        for mu in MUS:
                            f = s / (s ** 2 + mu)
                            Dp = (Vh.conj().T * f) @ U.conj().T
                            m = evaluate(Dp, A, B, P, rng, r)
                            rows.append(dict(experiment="R7", source="synthetic",
                                             r=r, family=fam, reg="tikhonov",
                                             param=mu, retained_rank=int((s>0).sum()),
                                             seed=sd, context_length=T,
                                             pinv_frob_over_r=np.linalg.norm(Dp)/r,
                                             **m))
    df = pd.DataFrame(rows)
    ddf = pd.DataFrame(dictrows)
    out = V.RESULTS_ROOT / "R7_regularised_writer"
    out.mkdir(parents=True, exist_ok=True)
    ddf.to_csv(out / "data_dictionaries.csv", index=False)
    df.to_csv(out / "data.csv", index=False)
    print(f"\n[R7] synthetic arm done in {time.time()-t0:.0f}s, {len(df)} rows")
    return df, ddf, fal, out, ab


if __name__ == "__main__":
    main()
