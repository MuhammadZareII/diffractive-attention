"""R1 support module: build the physical dictionary in torch, and optimise the
A/B phase masks for dictionary CONDITIONING.

The dictionary is
    D = [vec(S_1) ... vec(S_M)],   S_p = A e_p e_p^T B = a_p b_p^T
with a_p = A e_p (column p of A) and b_p^T = row p of B. Both are fixed by the
optics; m only chooses the mixture. So D is fully determined by the two phase
mask stacks, and we can differentiate a conditioning objective through
train/physics.py's ASM straight back to the mask phases.

CONVENTIONS. Column-major vec throughout, matching MATLAB's S(:) and
run_X3_memory_block.m. Effective rank is the participation ratio of the
EIGENvalues of D^H D (i.e. of sv^2), matching run_X3_memory_block.m after its
round-1 correction -- not the singular-value PR.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

import v3_py as V

LAMBDA_MM = V.LAMBDA_MM
DX_MM = V.DX_MM
N_AP = V.N_AP
M_CELL = V.M_CELL
L_MM = 40.0
K_SIDE = 3
GRID = 128


def get_asm():
    """train/physics.py::ASM with the wavelength pinned to the exact STANDARDS
    value (physics.py hardcodes 10.714 while deriving 10.714285... elsewhere --
    a 27 ppm internal inconsistency; pinning keeps torch and MATLAB describing
    the same physics)."""
    import sys
    sys.path.insert(0, str(V.REPO_ROOT / "train"))
    import physics
    physics.ASM.LAMBDA_MM = LAMBDA_MM
    return physics.ASM(dx_mm=DX_MM, pad_factor=2)


def stack_forward(theta: torch.Tensor, fields: torch.Tensor, asm,
                  L_mm: float = L_MM, grid: int = GRID) -> torch.Tensor:
    """Differentiable K-layer stack. `theta` is (K, 32, 32) and REQUIRES GRAD.

    Mirrors v3_stack_forward.m: embed in `grid`, mask the central 32x32,
    propagate the full grid between planes, crop 32x32 only at the end (the
    F11 'unhoused device' convention -- v3's programmable plane sits in an open
    relay).
    """
    B = fields.shape[0]
    K = theta.shape[0]
    r0 = (grid - N_AP) // 2
    r1 = r0 + N_AP

    f = torch.zeros(B, grid, grid, dtype=torch.complex64, device=fields.device)
    f[:, r0:r1, r0:r1] = fields
    for k in range(K):
        t = torch.exp(1j * theta[k].to(torch.complex64))
        inner = f[:, r0:r1, r0:r1] * t.unsqueeze(0)
        f = torch.cat([
            f[:, :r0],
            torch.cat([f[:, r0:r1, :r0], inner, f[:, r0:r1, r1:]], dim=2),
            f[:, r1:]], dim=1)
        f = asm(f, L_mm)
    return f[:, r0:r1, r0:r1]


def build_D(theta_B: torch.Tensor, theta_A: torch.Tensor, Vmodes: torch.Tensor,
            asm, grid: int = GRID) -> torch.Tensor:
    """Physical dictionary D (r^2 x M_cell), differentiable in theta_A/theta_B.

    Vmodes: (1024, r) complex, the X1 mode basis (launch = readout).
    """
    r = Vmodes.shape[1]

    # B: r input modes -> field at the programmable plane. Column-major
    # unflatten of each mode into 32x32.
    Vin = Vmodes.T.reshape(r, N_AP, N_AP).permute(0, 2, 1)      # col-major
    outB = stack_forward(theta_B, Vin, asm, grid=grid)          # (r,32,32)
    Bm = outB.permute(0, 2, 1).reshape(r, M_CELL).transpose(0, 1)   # (M_cell, r)

    # A: unit excitation of each cell -> r output modes
    eye = torch.zeros(M_CELL, N_AP, N_AP, dtype=torch.complex64,
                      device=Vmodes.device)
    idx = torch.arange(M_CELL, device=Vmodes.device)
    eye[idx, idx % N_AP, idx // N_AP] = 1.0                     # col-major cell p
    outA = stack_forward(theta_A, eye, asm, grid=grid)          # (M_cell,32,32)
    flatA = outA.permute(0, 2, 1).reshape(M_CELL, M_CELL)       # (M_cell, 1024)
    Am = Vmodes.conj().T @ flatA.T                              # (r, M_cell)

    # vec(S_p) column-major, S_p = a_p b_p^T  ->  vec = b_p kron a_p
    # (a_p is Am[:,p], b_p is Bm[p,:])
    D = (Bm.transpose(0, 1).unsqueeze(1) * Am.unsqueeze(0))     # (r, r, M_cell)
    return D.reshape(r * r, M_CELL)


# ── conditioning metrics ─────────────────────────────────────────────────
def eff_rank_from_sv(sv: torch.Tensor) -> torch.Tensor:
    """Participation ratio of the EIGENvalues (sv^2) of D^H D.
    Matches run_X3_memory_block.m's effective_rank."""
    lam = sv ** 2
    return lam.sum() ** 2 / (lam ** 2).sum()


def coherence_from_D(D: torch.Tensor) -> torch.Tensor:
    """max_{p != q} |<S_p, S_q>| / (||S_p|| ||S_q||)."""
    Dn = D / D.norm(dim=0, keepdim=True).clamp_min(1e-12)
    G = (Dn.conj().T @ Dn).abs()
    G = G - torch.diag(torch.diagonal(G))
    return G.max()


def metrics(D: torch.Tensor) -> dict:
    sv = torch.linalg.svdvals(D)
    lam = sv ** 2
    eff = float(lam.sum() ** 2 / (lam ** 2).sum())
    tol = max(D.shape) * torch.finfo(sv.dtype).eps * sv[0]
    rk = int((sv > tol).sum())
    return dict(effective_rank=eff,
                coherence=float(coherence_from_D(D)),
                rank=rk,
                cond=float(sv[0] / sv[max(rk - 1, 0)].clamp_min(1e-30)),
                sv_max=float(sv[0]))


def lstsq_minnorm(D: torch.Tensor, T: torch.Tensor,
                  rcond: float | None = None) -> torch.Tensor:
    """Minimum-norm least-squares solution of D m = T, device-independent.

    DO NOT replace this with torch.linalg.lstsq. That function dispatches to a
    different LAPACK driver per device: on CPU it uses a rank-revealing SVD
    driver and returns the minimum-norm solution, while on CUDA it uses `gels`,
    which ASSUMES FULL RANK. For the rank-deficient dictionaries in this study
    the two disagree wildly -- the flat family reported ||m||/||S|| = 2.93 on
    CPU and 4.60e7 on GPU for the same matrix. Since coefficient amplification
    is one of R1's headline quantities, the solve has to be defined by the maths
    rather than by the backend.

    Here the solution is pinned explicitly: truncate singular values below
    `rcond * sigma_max` and apply the pseudo-inverse. That is well defined for
    any rank, identical on CPU and GPU, and is the minimum-norm solution.

    CHOICE OF rcond. Default is the standard LAPACK/numpy convention
    `max(D.shape) * eps`, which for complex64 is ~1.2e-4. This is not a free
    knob: for a dictionary that genuinely cannot represent the target -- the
    flat family, whose residual is ~0.94 no matter what -- a looser cutoff
    (1e-10) keeps numerically meaningless singular directions and "buys" a
    residual of 0.939 instead of 1.03 at a coefficient cost of ||m||/||S|| =
    4.9e7. That is not a physical solution, it is fitting round-off. Reporting
    an amplification figure for a rank-deficient dictionary is only meaningful
    once the rank cutoff is stated, so it is stated here and recorded in
    summary.json. Well-conditioned families are unaffected: trained-AoA and
    random give identical results either way (160.3 and 142.7).

    NOTE ON COMPARABILITY WITH ROUND 1. run_X3_memory_block.m used MATLAB's
    `D \\ T`, which for an underdetermined system returns a BASIC solution (at
    most rank(D) nonzeros), not the minimum-norm one. Round-1 and round-2
    amplification figures for rank-deficient families are therefore not
    strictly like-for-like; the well-conditioned families, where the solution is
    unique, are unaffected.
    """
    U, S, Vh = torch.linalg.svd(D, full_matrices=False)
    if rcond is None:
        rcond = max(D.shape) * torch.finfo(S.dtype).eps
    keep = S > rcond * S[0]
    S_inv = torch.zeros_like(S)
    S_inv[keep] = 1.0 / S[keep]
    return (Vh.conj().T * S_inv) @ (U.conj().T @ T)


def eff_rank_svd_free(D: torch.Tensor) -> torch.Tensor:
    """Effective rank without an SVD -- same quantity, differentiable, fast.

    With lam_i the eigenvalues of the Gram G = D^H D (= sigma_i^2):
        sum lam  = tr(G) = ||D||_F^2
        sum lam^2 = ||G||_F^2                (G Hermitian PSD)
    so   PR = (sum lam)^2 / sum lam^2 = ||D||_F^4 / ||G||_F^2 .

    This matters a lot in practice. The SVD form needs a full complex SVD and
    its backward pass; at r = 32 the dictionary is 1024 x 1024 and that made one
    optimisation run take hours. The identity above costs one matmul and two
    Frobenius norms. We form whichever Gram is smaller (D D^H or D^H D) -- they
    share the nonzero spectrum.
    """
    if D.shape[0] <= D.shape[1]:
        G = D @ D.conj().T
    else:
        G = D.conj().T @ D
    fro2 = (D.abs() ** 2).sum()
    return fro2 ** 2 / (G.abs() ** 2).sum()


def soft_objective(D: torch.Tensor, w_coh: float) -> torch.Tensor:
    """Loss = -(normalised effective rank) + w_coh * (soft coherence).

    Both terms are differentiable and SVD-free. Coherence uses a log-sum-exp
    softmax over off-diagonal Gram entries rather than a hard max, because a
    hard max gives gradient to exactly one pair per step and optimises extremely
    slowly.
    """
    eff = eff_rank_svd_free(D) / D.shape[0]        # normalise by r^2

    Dn = D / D.norm(dim=0, keepdim=True).clamp_min(1e-12)
    G = (Dn.conj().T @ Dn).abs()
    M = G.shape[0]
    off = G - torch.eye(M, device=G.device, dtype=G.dtype)
    soft_coh = torch.logsumexp(off.reshape(-1) * 30.0, dim=0) / 30.0

    return -eff + w_coh * soft_coh


def optimise_masks(Vmodes_np: np.ndarray, w_coh: float, seed: int,
                   steps: int = 300, lr: float = 0.05, grid: int = GRID,
                   device: str | None = None, verbose: bool = True):
    """Gradient-descent the A and B phase masks for dictionary conditioning."""
    device = device or V.DEVICE
    torch.manual_seed(seed)
    asm = get_asm()
    Vm = torch.tensor(Vmodes_np, dtype=torch.complex64, device=device)

    theta_B = torch.nn.Parameter(
        (torch.rand(K_SIDE, N_AP, N_AP, generator=torch.Generator().manual_seed(seed))
         * 2 * math.pi - math.pi).to(device))
    theta_A = torch.nn.Parameter(
        (torch.rand(K_SIDE, N_AP, N_AP, generator=torch.Generator().manual_seed(seed + 1))
         * 2 * math.pi - math.pi).to(device))
    opt = torch.optim.Adam([theta_B, theta_A], lr=lr)

    hist = []
    for it in range(steps):
        opt.zero_grad()
        D = build_D(theta_B, theta_A, Vm, asm, grid=grid)
        loss = soft_objective(D, w_coh)
        loss.backward()
        opt.step()
        if verbose and (it % 25 == 0 or it == steps - 1):
            with torch.no_grad():
                m = metrics(build_D(theta_B, theta_A, Vm, asm, grid=grid))
            hist.append(dict(step=it, loss=float(loss.detach()), **m))
            print(f"    [opt w={w_coh:.2f} seed={seed}] step {it:4d} "
                  f"loss={float(loss):+.4f}  eff_rank={m['effective_rank']:7.1f}  "
                  f"coh={m['coherence']:.4f}")
    with torch.no_grad():
        D = build_D(theta_B, theta_A, Vm, asm, grid=grid)
    return theta_B.detach(), theta_A.detach(), D.detach(), hist
