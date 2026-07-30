"""X5 -- Proof-of-concept training: optical associative recall.

Task. Present K = 8 key-value pairs, then a query; output the matching value.
8 keys and 8 values, so a fixed classifier is capped at 12.5% and there are
8^8 = 16 777 216 distinct prompt assignments -- memorisation is impossible. A
fresh random assignment is drawn every episode.

Model.  tokens -> r spatial modes;  m_prompt = sum_j g(k_j, v_j) written to the
configurable plane;  query passes A[m .* (B q)];  a readout maps the retrieved
latent to 8 classes.

PHYSICS IN THE LOOP -- and why it is a matrix multiply.
B and A are FIXED mask stacks (that is the architecture: only m is
prompt-dependent). A fixed linear optical system is exactly characterised by
its operator, so we evaluate the stacks ONCE with train/physics.py's ASM --
the same differentiable kernel the rest of the project trains against -- and
apply the resulting constant matrices during training. This is exact, not a
surrogate: re-propagating identical frozen masks every step would compute the
same numbers more slowly. `verify_against_matlab()` checks the torch-built A
and B against the MATLAB AB_export.mat written by run_X3_memory_block.m, and
the parity error is recorded in summary.json.

Hardware constraints from X3b (bit depth, write error, phase-only, superpixel
grouping) are applied to m DURING training, not in the ideal limit.

Baselines, all four:
  1. `none`      fixed classifier, no context state          (expect ~12.5%)
  2. `full`      unconstrained linear attention, full r x r state, same r
  3. `optical`   the factored A diag(m) B model, swept over M
  4. `digital`   low-rank digital model with the SAME number of context
                 coefficients as (3) -- isolates what the OPTICS costs from
                 what the FACTORISATION costs.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ── constants (STANDARDS.md) ─────────────────────────────────────────────
LAMBDA_MM = 3e8 / 28e9 * 1e3          # 10.714285... mm
DX_MM = LAMBDA_MM / 2                 # 5.357142... mm
N_AP = 32
M_CELL = N_AP * N_AP
L_MM = 40.0
K_SIDE = 3
GRID = 128


# ── optical operator construction (physics.py ASM) ───────────────────────
def _get_asm():
    """train/physics.py::ASM, with the wavelength pinned to the exact
    STANDARDS value.

    physics.py hardcodes ASM.LAMBDA_MM = 10.714 while deriving its module-level
    LAMBDA_MM as 3e8/28e9*1e3 = 10.714285... -- a 27 ppm internal inconsistency
    in the engine. We pin the exact value so the torch path and the MATLAB path
    (which is passed cfg.lambda_mm explicitly) describe the same physics;
    otherwise the parity check would report a spurious mismatch.
    """
    import physics
    physics.ASM.LAMBDA_MM = LAMBDA_MM
    return physics.ASM(dx_mm=DX_MM, pad_factor=2)


def stack_operator(thetas: np.ndarray, in_fields: torch.Tensor,
                   asm, L_mm: float = L_MM, grid: int = GRID) -> torch.Tensor:
    """Push a batch of 32x32 input fields through a fixed K-layer stack.

    Mirrors v3_stack_forward.m exactly: embed in `grid`, mask the central
    32x32, propagate the FULL grid between planes, crop 32x32 only at the end
    (the F11 'unhoused device' convention -- v3's programmable plane sits in an
    open relay, so last-hop energy diffracting outside the aperture really does
    return).
    """
    B = in_fields.shape[0]
    K = thetas.shape[2]
    r0 = (grid - N_AP) // 2
    r1 = r0 + N_AP

    f = torch.zeros(B, grid, grid, dtype=torch.complex64, device=in_fields.device)
    f[:, r0:r1, r0:r1] = in_fields
    for k in range(K):
        t = torch.tensor(np.exp(1j * thetas[:, :, k]), dtype=torch.complex64,
                         device=in_fields.device)
        f = f.clone()
        f[:, r0:r1, r0:r1] = f[:, r0:r1, r0:r1] * t.unsqueeze(0)
        f = asm(f, L_mm)
    return f[:, r0:r1, r0:r1]


def build_AB(r: int, mode_basis: np.ndarray, thetas_B: np.ndarray,
             thetas_A: np.ndarray, device="cpu"):
    """A (r x M_cell) and B (M_cell x r), matching run_X3_memory_block.m."""
    asm = _get_asm()

    # B: r input modes -> field at the programmable plane.
    # ORDERING. MATLAB's reshape(V(:,j), 32, 32) and Eo(:) are COLUMN-major;
    # numpy/torch reshape is row-major. Both directions must be converted
    # explicitly or A and B silently describe different operators -- the
    # parity check against AB_export.mat catches exactly this.
    Vin = torch.tensor(
        np.ascontiguousarray(
            mode_basis.reshape(N_AP, N_AP, r, order="F").transpose(2, 0, 1)),
        dtype=torch.complex64, device=device)
    outB = stack_operator(thetas_B, Vin, asm)                  # (r, 32, 32)
    Bm = outB.permute(0, 2, 1).reshape(r, M_CELL).transpose(0, 1).contiguous()

    # A: unit excitation of each cell -> r output modes
    eye = torch.zeros(M_CELL, N_AP, N_AP, dtype=torch.complex64, device=device)
    for p in range(M_CELL):
        # MATLAB column-major cell index p -> (row, col)
        eye[p, p % N_AP, p // N_AP] = 1.0
    outA = stack_operator(thetas_A, eye, asm)                # (M_cell, 32, 32)
    Vt = torch.tensor(mode_basis, dtype=torch.complex64, device=device)   # (1024, r)
    # project onto the readout modes: A[:, p] = V^H vec(outA_p), column-major vec
    flatA = outA.permute(0, 2, 1).reshape(M_CELL, M_CELL)    # (M_cell, 1024)
    Am = (Vt.conj().T @ flatA.T)                             # (r, M_cell)
    return Am, Bm


def verify_against_matlab(Am, Bm, r: int, ab_path) -> dict:
    """Parity of the torch-built operators against MATLAB's AB_export.mat."""
    from scipy.io import loadmat
    d = loadmat(str(ab_path))
    A_ref = torch.tensor(d[f"A_r{r}"], dtype=torch.complex64)
    B_ref = torch.tensor(d[f"B_r{r}"], dtype=torch.complex64)
    ea = (torch.linalg.norm(Am.cpu() - A_ref) / torch.linalg.norm(A_ref)).item()
    eb = (torch.linalg.norm(Bm.cpu() - B_ref) / torch.linalg.norm(B_ref)).item()
    return {"A_rel_err": ea, "B_rel_err": eb}


# ── task ─────────────────────────────────────────────────────────────────
class AssocRecall:
    """K keys, V values, fresh random assignment per episode."""

    def __init__(self, n_keys=8, n_vals=8, device="cpu"):
        self.n_keys, self.n_vals, self.device = n_keys, n_vals, device

    def batch(self, n: int, gen: torch.Generator):
        # assignment[i, j] = value class assigned to key j in episode i
        assign = torch.randint(0, self.n_vals, (n, self.n_keys),
                               generator=gen, device=self.device)
        query = torch.randint(0, self.n_keys, (n,), generator=gen, device=self.device)
        label = assign.gather(1, query.unsqueeze(1)).squeeze(1)
        return assign, query, label


# ── constrained programmable plane ───────────────────────────────────────
def apply_plane_constraints(m: torch.Tensor, bits=None, write_err=0.0,
                            phase_only=False, training=True):
    """Hardware limits from X3b, applied to m during the forward pass.
    Quantisation uses a straight-through estimator, matching the convention
    already used by physics.py::DiffractiveLayer."""
    if phase_only:
        m = m / (m.abs() + 1e-8)
    if bits is not None:
        lv = 2 ** bits
        a, ph = m.abs(), torch.angle(m)
        a_max = a.amax(dim=-1, keepdim=True).clamp_min(1e-8)
        aq = torch.round(a / a_max * (lv - 1)) / (lv - 1) * a_max
        phq = torch.round((ph + math.pi) / (2 * math.pi) * (lv - 1)) / (lv - 1) \
            * 2 * math.pi - math.pi
        mq = torch.polar(aq, phq)
        m = m + (mq - m).detach()                     # STE
    if write_err > 0 and training:
        n = torch.randn_like(m.real), torch.randn_like(m.real)
        m = m * (1 + write_err * torch.complex(n[0], n[1]) / math.sqrt(2))
    return m


def grouping_matrix(blk: int, device="cpu") -> torch.Tensor:
    """0/1 map from (N/blk)^2 superpixel drives onto the 1024 physical cells,
    column-major, identical to run_X3_memory_block.m::grouping_matrix."""
    nb = N_AP // blk
    G = torch.zeros(M_CELL, nb * nb, device=device)
    for by in range(nb):
        for bx in range(nb):
            col = bx * nb + by
            for dy in range(blk):
                for dx in range(blk):
                    G[(bx * blk + dx) * N_AP + (by * blk + dy), col] = 1.0
    return G


# ── models ───────────────────────────────────────────────────────────────
class Recaller(nn.Module):
    def __init__(self, mode: str, r: int, M: int, n_keys=8, n_vals=8,
                 Am=None, Bm=None, G=None, hidden=128,
                 bits=None, write_err=0.0, phase_only=False):
        super().__init__()
        self.mode, self.r, self.M = mode, r, M
        self.bits, self.write_err, self.phase_only = bits, write_err, phase_only
        self.ek = nn.Embedding(n_keys, r)
        self.ev = nn.Embedding(n_vals, r)

        if mode in ("optical", "digital"):
            self.writer = nn.Sequential(
                nn.Linear(2 * r, hidden), nn.GELU(),
                nn.Linear(hidden, 2 * M))
        if mode == "optical":
            self.register_buffer("A", Am)
            self.register_buffer("B", Bm)
            self.register_buffer("G", G if G is not None
                                 else torch.eye(M_CELL, dtype=torch.float32))
        if mode == "digital":
            # SAME coefficient count as `optical`, but the dictionary is
            # learnable rather than fixed by the optics.
            self.Dre = nn.Parameter(torch.randn(r * r, M) / math.sqrt(M))
            self.Dim = nn.Parameter(torch.randn(r * r, M) / math.sqrt(M))
        if mode == "full":
            self.q_proj = nn.Linear(r, r)
        self.head = nn.Linear(r, n_vals)

    def _m(self, assign):
        n, K = assign.shape
        keys = torch.arange(K, device=assign.device).expand(n, K)
        z = torch.cat([self.ek(keys), self.ev(assign)], dim=-1)     # (n,K,2r)
        g = self.writer(z).sum(dim=1)                               # additive
        m = torch.complex(g[:, :self.M], g[:, self.M:])
        return apply_plane_constraints(m, self.bits, self.write_err,
                                       self.phase_only, self.training)

    def forward(self, assign, query):
        q = self.ek(query)                                          # (n, r)
        if self.mode == "none":
            return self.head(q)

        if self.mode == "full":
            n, K = assign.shape
            keys = torch.arange(K, device=assign.device).expand(n, K)
            phi = F.elu(self.ek(keys)) + 1.0                        # (n,K,r)
            v = self.ev(assign)                                     # (n,K,r)
            S = torch.matmul(phi.transpose(1, 2), v)                # (n,r,r)
            out = torch.matmul((F.elu(self.q_proj(q)) + 1.0).unsqueeze(1), S).squeeze(1)
            return self.head(out)

        m = self._m(assign)                                         # (n, M)
        if self.mode == "optical":
            m_cell = (self.G.to(m.real.dtype) @ m.real.T).T.to(torch.complex64) \
                + 1j * (self.G.to(m.real.dtype) @ m.imag.T).T
            qc = torch.complex(q, torch.zeros_like(q))
            plane = (self.B @ qc.unsqueeze(-1)).squeeze(-1)         # (n, M_cell)
            out = (self.A @ (m_cell * plane).unsqueeze(-1)).squeeze(-1)   # (n, r)
        else:                                                       # digital
            D = torch.complex(self.Dre, self.Dim)                   # (r^2, M)
            vecS = (D @ m.unsqueeze(-1)).squeeze(-1)                # (n, r^2)
            S = vecS.reshape(-1, self.r, self.r).transpose(1, 2)    # column-major
            qc = torch.complex(q, torch.zeros_like(q))
            out = torch.matmul(qc.unsqueeze(1), S).squeeze(1)

        return self.head(out.abs())        # intensity readout, then linear head


# ── training / evaluation ────────────────────────────────────────────────
def train_eval(mode, r, M, Am=None, Bm=None, G=None, steps=1500, bs=256,
               lr=3e-3, seed=0, device="cpu", **kw):
    torch.manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    task = AssocRecall(device=device)
    model = Recaller(mode, r, M, Am=Am, Bm=Bm, G=G, **kw).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    model.train()
    for _ in range(steps):
        a, q, y = task.batch(bs, gen)
        opt.zero_grad()
        loss = F.cross_entropy(model(a, q), y)
        loss.backward()
        opt.step()

    # ── held-out evaluation: fresh assignments never seen in training ────
    model.eval()
    gen_te = torch.Generator(device=device).manual_seed(seed + 10_000)
    with torch.no_grad():
        a, q, y = task.batch(4096, gen_te)
        pred = model(a, q).argmax(1)
        acc = (pred == y).float().mean().item()

        # confusion over the 8 VALUE classes (not over prompt assignments)
        cm = np.zeros((8, 8), dtype=int)
        for t, p in zip(y.cpu().numpy(), pred.cpu().numpy()):
            cm[t, p] += 1

        # ── paired test: same query, two different prompts ───────────────
        a1, qq, _ = task.batch(4096, gen_te)
        a2, _, _ = task.batch(4096, gen_te)
        y1 = a1.gather(1, qq.unsqueeze(1)).squeeze(1)
        y2 = a2.gather(1, qq.unsqueeze(1)).squeeze(1)
        diff = y1 != y2                       # only pairs whose answers differ
        p1 = model(a1, qq).argmax(1)
        p2 = model(a2, qq).argmax(1)
        joint = ((p1 == y1) & (p2 == y2))[diff].float().mean().item()

    return dict(accuracy=acc, paired_joint_accuracy=joint,
                n_paired=int(diff.sum().item()), confusion=cm)
