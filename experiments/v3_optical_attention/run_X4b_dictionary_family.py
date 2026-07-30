"""X4b addendum -- is the writer failure fundamental, or just ill-conditioning?

X4b finds a shared additive writer leaves 60-93% held-out error, and that the
error does NOT grow with context length (log-log slope ~0). So the failure is
not error accumulation; it is a floor. Two explanations remain:

  (a) a per-token additive rule genuinely cannot produce the state, or
  (b) the specific A/B stack used is too ill-conditioned to hit it.

X3a gives strong reason to suspect (b): the TRAINED AoA stack yields a
dictionary with effective rank 74 and coherence 0.94 at r = 32, while a RANDOM
stack yields effective rank 331 and coherence 0.63 on the same aperture. This
script runs the identical X4b fit against both dictionaries and reports the
difference. It is deliberately narrow -- one head, one prompt type, the same
context-length sweep -- because it only has to separate (a) from (b).

Run:  python run_X4b_dictionary_family.py
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

import v3_py as V
from run_X4b_writer import PromptGen, fit_writer, load_dictionary, vec_f


def main(seed: int = V.SEED_DEFAULT):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    rows = []

    for r in (16, 32):
        for family in ("trained", "random"):
            Dm = load_dictionary(r, family=family)
            sv = np.linalg.svd(Dm, compute_uv=False)
            # Participation ratio of the EIGENVALUES (sv^2) of the dictionary
            # Gram -- identical to run_X3_memory_block.m's effective_rank.
            # Using the singular values directly instead gives a different,
            # larger number for the same object; keeping the two definitions
            # aligned matters because both are reported as "dictionary
            # effective rank" in the same results tree.
            eff = float((sv ** 2).sum() ** 2 / (sv ** 4).sum())
            pg = PromptGen(r, 4 * r, rng, head=0)
            for T in (4, 16, 64, 256):
                Ztr = pg.tokens(1500, T, "gaussian", rng)
                Zte = pg.tokens(750, T, "gaussian", rng)
                Str, Ste = vec_f(pg.state(Ztr)[0], r), vec_f(pg.state(Zte)[0], r)
                for name, hid in (("linear", 0), ("mlp", 256)):
                    tr, te = fit_writer(Dm, Ztr, Str, Zte, Ste, hidden=hid,
                                        epochs=25, lr=3e-3, seed=seed)
                    rows.append(dict(experiment="X4b_dictfam", r=r,
                                     dictionary_family=family,
                                     dictionary_eff_rank=eff, writer=name,
                                     context_length=T, prompt_type="gaussian",
                                     train_rel_err=tr, heldout_rel_err=te))
                    print(f"[X4b-dict] r={r:2d} {family:8s} T={T:4d} {name:6s} "
                          f"heldout={te:.4f}   (dict eff_rank={eff:.1f})")

    df = pd.DataFrame(rows)
    out_dir = V.RESULTS_ROOT / "X4b_writer"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "data_dictionary_family.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
    for ax, r in zip(axes, (16, 32)):
        for family in ("trained", "random"):
            for w, ls in (("mlp", "-o"), ("linear", "--s")):
                s = df[(df.r == r) & (df.dictionary_family == family) &
                       (df.writer == w)].sort_values("context_length")
                ax.plot(s.context_length, s.heldout_rel_err, ls,
                        label=f"{family} / {w}")
        ax.set_xscale("log"); ax.set_xlabel("context length T")
        ax.set_title(f"r = {r}"); ax.grid(alpha=.3)
    axes[0].set_ylabel("held-out $||S-\\hat S||_F/||S||_F$")
    axes[1].legend(fontsize=8)
    fig.suptitle("X4b addendum: additive-writer error, trained vs random A/B dictionary")
    V.savefig(fig, out_dir, "dictionary_family")

    res = {}
    for r in (16, 32):
        for family in ("trained", "random"):
            s = df[(df.r == r) & (df.dictionary_family == family) & (df.writer == "mlp")]
            res[f"heldout_mlp_r{r}_{family}_mean"] = float(s.heldout_rel_err.mean())
            res[f"dict_eff_rank_r{r}_{family}"] = float(s.dictionary_eff_rank.iloc[0])

    summary = dict(
        experiment="X4b_dictionary_family", status="ran_synthetic_only",
        config=dict(r_list=[16, 32], families=["trained", "random"],
                    context_lengths=[4, 16, 64, 256], prompt_type="gaussian",
                    n_train=1500, n_test=750, epochs=25, seed=seed),
        results=res,
        units={"heldout_rel_err": "relative Frobenius",
               "dict_eff_rank": "dimensionless (participation ratio)"},
        runtime_s=time.time() - t0,
        notes=("Addendum to X4b, written to the X4b directory as "
               "data_dictionary_family.csv. Separates 'the additive rule cannot "
               "produce the state' from 'this particular A/B stack is too "
               "ill-conditioned to hit it'. If the random dictionary is much "
               "better, the trained AoA stack is simply the wrong choice for A "
               "and B and the fabrication section should specify a stack "
               "optimised for dictionary conditioning instead -- which no "
               "experiment in the brief asks for, and which would be the single "
               "highest-value follow-up."),
    )
    V.write_outputs("X4b_dictionary_family", summary, df, None)
    print(f"[X4b-dict] done in {time.time()-t0:.1f} s")
    return df


if __name__ == "__main__":
    main()
