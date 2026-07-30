"""X4b -- Is the context state *writable* by a shared additive rule?  DECISIVE.

X4 asks whether context states are low-dimensional. That is necessary but NOT
sufficient. The architecture also requires

        m_t = sum_j g(z_j)

a single shared, additive, per-token writer. A subspace can be perfectly
low-rank and still not reachable this way.

STRUCTURAL POINT THIS EXPERIMENT MAKES FIRST (and it is not a subtlety).
With a per-token writer summed over tokens, BOTH sides of the requirement are
sums of per-token terms:

    target    vec(S_t) = sum_j vec(phi(k_j) v_j^T)      (per-token, bilinear in z_j)
    realised  D m_t    = sum_j D g(z_j)                 (per-token)

so a *linear* g can only ever produce a linear function of sum_j z_j, while the
target is QUADRATIC in each token (phi(k_j) and v_j are both projections of the
same z_j). A linear writer is therefore structurally incapable of the task, and
its held-out error is a floor, not a tuning failure. The MLP writer is the real
test. Both are reported, because the gap between them is the informative number.

Everything is measured through the PHYSICAL dictionary D from X3
(columns vec(S_p), S_p = A e_p e_p^T B), so "writable" here means writable by
the actual optics, not by an abstract modal gate.

Run:  python run_X4b_writer.py        (requires X3 to have written AB_export.mat)
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import v3_py as V


# ── token / state generator (mirrors X4's kv_coupled ensemble) ───────────
class PromptGen:
    """Head group = one fixed (W_k, W_v) pair. Prompt types differ in the token
    distribution, which is what actually changes across real prompt types."""

    def __init__(self, r: int, d_model: int, rng, head: int = 0):
        g = np.random.default_rng([rng.integers(1 << 30), head])
        self.r, self.d_model = r, d_model
        self.Wk = g.standard_normal((d_model, r)) / np.sqrt(d_model)
        self.Wv = g.standard_normal((d_model, r)) / np.sqrt(d_model)
        # a small token "vocabulary" so prompt_type='repeated' can reuse tokens
        self.vocab = g.standard_normal((512, d_model))

    def tokens(self, n: int, T: int, kind: str, rng) -> np.ndarray:
        if kind == "gaussian":
            return rng.standard_normal((n, T, self.d_model))
        if kind == "heavy_tail":                       # t-distributed, df=3
            z = rng.standard_normal((n, T, self.d_model))
            w = rng.chisquare(3, size=(n, T, 1)) / 3
            return z / np.sqrt(w)
        if kind == "repeated":                         # tokens drawn from a vocab
            idx = rng.integers(0, self.vocab.shape[0], size=(n, T))
            return self.vocab[idx]
        raise ValueError(kind)

    def state(self, Z: np.ndarray):
        K = Z @ self.Wk
        Vv = Z @ self.Wv
        Phi = np.where(K > 0, K + 1.0, np.exp(np.clip(K, -30, 0)))   # elu+1
        S = np.matmul(np.transpose(Phi, (0, 2, 1)), Vv)              # (n, r, r)
        return S, Phi, Vv


def vec_f(S: np.ndarray, r: int) -> np.ndarray:
    """Column-major vec(S), matching MATLAB's S(:) and X3's dictionary D."""
    return np.transpose(S, (0, 2, 1)).reshape(S.shape[0], r * r)


# ── dictionary from X3 ───────────────────────────────────────────────────
def load_dictionary(r: int, group_blk: int = 1, family: str = "trained"):
    """D (r^2 x M) with columns vec(S_p), optionally superpixel-grouped.

    `family` selects the A/B mask stack. 'trained' is the default and the
    deployable one. 'random' exists because X3a found it gives a far better
    conditioned dictionary (effective rank 331 vs 74 at r=32, coherence 0.63
    vs 0.94) -- if X4b's error is conditioning-limited rather than a genuine
    failure of the additive rule, switching family will show it.
    """
    from scipy.io import loadmat
    f = V.RESULTS_ROOT / "X3_memory_block" / "AB_export.mat"
    if not f.exists():
        raise FileNotFoundError(
            f"{f} not found -- run run_X3_memory_block.m first (it exports A and B "
            "in '-v7' format precisely so this script can read them).")
    d = loadmat(str(f))
    sfx = "" if family == "trained" else f"_{family}"
    if f"A_r{r}{sfx}" not in d:
        raise KeyError(f"A_r{r}{sfx} not in AB_export.mat -- re-run "
                       "run_X3_memory_block.m to export the '{family}' family")
    A = d[f"A_r{r}{sfx}"]                 # (r, M_cell)
    B = d[f"B_r{r}{sfx}"]                 # (M_cell, r)
    M_cell = A.shape[1]
    Dm = np.empty((r * r, M_cell), dtype=np.complex128)
    for p in range(M_cell):
        Sp = np.outer(A[:, p], B[p, :])   # rank one
        Dm[:, p] = Sp.T.reshape(-1)       # column-major vec
    if group_blk > 1:
        N = int(np.sqrt(M_cell))
        nb = N // group_blk
        G = np.zeros((M_cell, nb * nb))
        for by in range(nb):
            for bx in range(nb):
                col = bx * nb + by
                for dy in range(group_blk):
                    for dx in range(group_blk):
                        # MATLAB column-major cell index
                        G[((bx * group_blk + dx) * N) + (by * group_blk + dy), col] = 1
        Dm = Dm @ G
    return Dm


# ── writers ──────────────────────────────────────────────────────────────
class MLPWriter(nn.Module):
    """Shared per-token writer g: R^d_model -> C^M, applied to every token and
    summed. Complex m is carried as 2M real outputs (I and Q).

    EXACT COST OPTIMISATION. The naive implementation applies the wide final
    projection (hidden -> 2M, with M = 1024) to all T tokens and then sums,
    which costs n*T*hidden*2M and dominates everything else -- at T = 256 that
    is ~1.7e10 flops per step and a single fit takes tens of minutes.
    Because the last layer is AFFINE and the token combination is a plain sum,

        sum_j  (W h(z_j) + b)  =  W (sum_j h(z_j)) + T b

    so we may sum the hidden activations over tokens FIRST and project once.
    This is algebraically identical, not an approximation -- it changes the
    flop count by a factor ~T, nothing else. The additivity that makes it valid
    is exactly the architectural property X4b exists to test, so the
    optimisation cannot accidentally flatter the result: a writer that was not
    additive could not be evaluated this way at all.
    """

    def __init__(self, d_model: int, M: int, hidden: int = 0):
        super().__init__()
        self.M = M
        if hidden == 0:
            self.body = nn.Identity()
            self.head = nn.Linear(d_model, 2 * M)
        else:
            self.body = nn.Sequential(
                nn.Linear(d_model, hidden), nn.GELU(),
                nn.Linear(hidden, hidden), nn.GELU())
            self.head = nn.Linear(hidden, 2 * M)

    def forward(self, Z):                 # Z: (n, T, d_model)
        h = self.body(Z).sum(dim=1)       # additive over tokens, BEFORE the head
        T = Z.shape[1]
        m = self.head(h) + (T - 1) * self.head.bias
        return torch.complex(m[:, :self.M], m[:, self.M:])


def fit_writer(Dm, Ztr, Str, Zte, Ste, hidden, epochs, lr, device="cpu", seed=0):
    torch.manual_seed(seed)
    d_model = Ztr.shape[-1]
    M = Dm.shape[1]
    Dt = torch.tensor(Dm, dtype=torch.complex64, device=device)

    model = MLPWriter(d_model, M, hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    Ztr_t = torch.tensor(Ztr, dtype=torch.float32, device=device)
    Str_t = torch.tensor(Str, dtype=torch.complex64, device=device)
    Zte_t = torch.tensor(Zte, dtype=torch.float32, device=device)
    Ste_t = torch.tensor(Ste, dtype=torch.complex64, device=device)

    # scale-free objective: relative Frobenius error per prompt
    def rel_err(Z, S):
        m = model(Z)
        Sh = m @ Dt.T
        return (torch.linalg.norm(Sh - S, dim=1) / torch.linalg.norm(S, dim=1)).mean()

    n = Ztr_t.shape[0]
    bs = min(128, n)   # caps the (bs, T, 2M) writer activation at T=256
    for ep in range(epochs):
        perm = torch.randperm(n, device=device)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss = rel_err(Ztr_t[idx], Str_t[idx])
            loss.backward()
            opt.step()

    with torch.no_grad():
        return float(rel_err(Ztr_t, Str_t)), float(rel_err(Zte_t, Ste_t))


def main(seed: int = V.SEED_DEFAULT):
    t0 = time.time()
    rng = np.random.default_rng(seed)

    # Sweep sized to finish on CPU in minutes. The dominant cost is the
    # (r^2 x M) complex matmul per step with M = 1024, so breadth is spent on
    # the axes the question actually turns on (context length, writer class)
    # rather than on replicates.
    r_list = [16, 32]
    T_list = [4, 16, 64, 256]
    heads = [0]                          # stand-in for layer / head group
    prompt_types = ["gaussian", "heavy_tail", "repeated"]
    n_train, n_test = 1500, 750
    d_model_mult = 4
    EPOCHS = 25

    rows = []
    for r in r_list:
        Dm = load_dictionary(r)
        d_model = d_model_mult * r
        for head in heads:
            pg = PromptGen(r, d_model, rng, head=head)
            for ptype in prompt_types:
                for T in T_list:
                    Ztr = pg.tokens(n_train, T, ptype, rng)
                    Zte = pg.tokens(n_test, T, ptype, rng)
                    Str = vec_f(pg.state(Ztr)[0], r)
                    Ste = vec_f(pg.state(Zte)[0], r)

                    for name, hidden in [("linear", 0), ("mlp", 256)]:
                        tr, te = fit_writer(Dm, Ztr, Str, Zte, Ste,
                                            hidden=hidden, epochs=EPOCHS, lr=3e-3,
                                            seed=seed + head)
                        rows.append(dict(
                            experiment="X4b", r=r, M=Dm.shape[1], writer=name,
                            head_group=head, prompt_type=ptype, context_length=T,
                            n_train=n_train, n_test=n_test,
                            train_rel_err=tr, heldout_rel_err=te, source="synthetic"))
                        print(f"[X4b] r={r:2d} head={head} {ptype:11s} T={T:4d} "
                              f"{name:6s}  train={tr:.4f}  heldout={te:.4f}")

    df = pd.DataFrame(rows)
    out_dir = V.RESULTS_ROOT / "X4b_writer"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── figures ──────────────────────────────────────────────────────────
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, w in zip(axes, ["linear", "mlp"]):
        for r in r_list:
            for head in heads:
                sub = df[(df.writer == w) & (df.r == r) & (df.head_group == head) &
                         (df.prompt_type == "gaussian")].sort_values("context_length")
                ax.plot(sub.context_length, sub.heldout_rel_err, "-o",
                        label=f"r={r} head={head}")
        ax.set_xscale("log"); ax.set_xlabel("context length T")
        ax.set_title(f"{w} writer"); ax.grid(alpha=.3)
    axes[0].set_ylabel("held-out  $||S-\\hat S||_F/||S||_F$")
    axes[1].legend(fontsize=7, ncol=2)
    fig.suptitle("X4b: reconstruction error of a shared additive writer vs context length")
    V.savefig(fig, out_dir, "error_vs_context_length")

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    piv = df[df.context_length == 64].pivot_table(
        index="prompt_type", columns=["r", "writer"], values="heldout_rel_err")
    piv.plot(kind="bar", ax=ax, rot=0)
    ax.set_ylabel("held-out relative Frobenius error")
    ax.set_title("X4b: held-out error by prompt type (T = 64)")
    ax.grid(alpha=.3, axis="y"); ax.legend(fontsize=7)
    V.savefig(fig, out_dir, "error_by_prompt_type")

    # ── does the error grow with context length? ─────────────────────────
    slopes = {}
    for r in r_list:
        for w in ["linear", "mlp"]:
            sub = df[(df.writer == w) & (df.r == r) &
                     (df.prompt_type == "gaussian")].groupby("context_length"
                                                             ).heldout_rel_err.mean()
            lg = np.polyfit(np.log(sub.index.values), np.log(sub.values), 1)[0]
            slopes[f"loglog_slope_err_vs_T_{w}_r{r}"] = float(lg)

    res = dict(slopes)
    for r in r_list:
        for w in ["linear", "mlp"]:
            s = df[(df.writer == w) & (df.r == r) & (df.context_length == 64)]
            res[f"heldout_err_T64_{w}_r{r}_mean"] = float(s.heldout_rel_err.mean())
            res[f"heldout_err_T64_{w}_r{r}_worst"] = float(s.heldout_rel_err.max())

    summary = dict(
        experiment="X4b_writer",
        status="ran_synthetic_only",
        config=dict(r_list=r_list, context_lengths=T_list, head_groups=heads,
                    prompt_types=prompt_types, n_train=n_train, n_test=n_test,
                    d_model=f"{d_model_mult} * r", writers=["linear", "mlp(2x256,GELU)"],
                    epochs=EPOCHS, lr=3e-3, seed=seed),
        results=res,
        units={"heldout_rel_err": "dimensionless (relative Frobenius)",
               "loglog_slope_err_vs_T": "dimensionless (d log err / d log T)"},
        runtime_s=time.time() - t0,
        notes=(
            "All reconstruction goes through the PHYSICAL dictionary D from X3 "
            "(AB_export.mat), so 'writable' means writable by the actual optics. "
            "The linear writer is structurally incapable of the task -- a sum of "
            "linear per-token terms cannot represent a target that is quadratic in "
            "each token -- so its error is a floor and the linear/MLP gap is the "
            "informative quantity, not the linear number itself. "
            "loglog_slope_err_vs_T > 0 would mean the additive rule accumulates "
            "error with context length and the architecture needs a decay or "
            "gating term. head_group here is a stand-in (independent W_k/W_v "
            "draws); real per-layer and per-head-group results come from "
            "colab_X4_X4b_real_activations.ipynb."),
    )

    V.write_outputs("X4b_writer", summary, df, {"slopes": np.array(list(slopes.values()))})
    print(f"[X4b] done in {time.time()-t0:.1f} s")
    return df


if __name__ == "__main__":
    main()
