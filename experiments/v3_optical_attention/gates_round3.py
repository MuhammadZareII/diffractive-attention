"""Round-3 reproduction gates A, B, C. Pass these before trusting R7-R11.

Gate A  independent NumPy propagate-and-truncate vs X1_mode_basis/mode_basis.mat
Gate B  dictionary construction convention vs the stored fingerprints
Gate C  the grid/precision confound: R1-optimised rebuilt at grid 64 AND 128

Also EXPORTS the R1-optimised operators into X3_memory_block/AB_export.mat as
A_r{16,32}_optimised / B_r{16,32}_optimised, which is the blocking item in
HANDOFF.md section 2 and what R9 consumes.

Run:  python gates_round3.py
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.io import loadmat, savemat

import r1_dictionary as R1
import v3_py as V

RES = V.RESULTS_ROOT
LAM = V.LAMBDA_MM          # 10.714285... mm
DX = V.DX_MM               # 5.357142... mm
N = 32

# The mode basis X3/R1 used is NOT one of mode_basis.mat's six distances.
# run_X3_memory_block.m sets z_side = K_side * L_mm = 3 * 40 = 120 mm and calls
# v3_mode_basis(120, r), which caches to _cache/modebasis_z120.0000_g256.mat.
# So there is nothing to infer: the code fixes it.
Z_X3 = 120.0
GRID_BASIS = 256


# ── Gate A: independent NumPy propagator ─────────────────────────────────
def asm_np(field, z_mm, dx_mm=DX, lam_mm=LAM, pad_factor=2):
    """Angular-spectrum propagation, written from scratch in NumPy.
    Mirrors room_editor/asm_propagate.m: pad by 2, zero evanescent components."""
    if z_mm == 0:
        return field
    H, W = field.shape[-2:]
    py, px = H * (pad_factor - 1) // 2, W * (pad_factor - 1) // 2
    fp = np.pad(field, ((py, py), (px, px)))
    Hp, Wp = fp.shape
    fx = np.fft.fftfreq(Wp, d=dx_mm)
    fy = np.fft.fftfreq(Hp, d=dx_mm)
    FY, FX = np.meshgrid(fy, fx, indexing="ij")
    kz_sq = (1.0 / lam_mm) ** 2 - FX ** 2 - FY ** 2
    prop = kz_sq >= 0
    kz = np.sqrt(np.clip(kz_sq, 0, None))
    Htf = np.exp(1j * 2 * np.pi * z_mm * kz) * prop
    out = np.fft.ifft2(np.fft.fft2(fp) * Htf)
    return out[py:py + H, px:px + W]


def build_T(z_mm, grid=GRID_BASIS):
    """Propagate-and-truncate operator: embed 32x32, propagate z, crop 32x32."""
    r0 = (grid - N) // 2
    T = np.empty((N * N, N * N), dtype=np.complex128)
    buf = np.zeros((grid, grid), dtype=np.complex128)
    for p in range(N * N):
        buf[:] = 0
        buf[r0 + p % N, r0 + p // N] = 1.0          # column-major cell p
        T[:, p] = asm_np(buf, z_mm)[r0:r0 + N, r0:r0 + N].reshape(-1, order="F")
    return T


def gate_A():
    import h5py
    print("=" * 78)
    print("GATE A -- independent NumPy propagator vs X1_mode_basis/mode_basis.mat")
    print("=" * 78)
    with h5py.File(RES / "X1_mode_basis" / "mode_basis.mat", "r") as f:
        z_list = np.array(f["z_list"]).ravel()
        lam_stored = np.array(f["lambda"])           # (6, 1024)

    want = {50: 400, 100: 239, 171.4: 123, 250: 63, 400: 25, 800: 4}
    ok = True
    print(f"{'z [mm]':>8} {'usable(eps=.05)':>16} {'expected':>9} {'PR':>9} "
          f"{'top-32 max|dlam|':>17}")
    for i, z in enumerate(z_list):
        T = build_T(float(z))
        G = T.conj().T @ T
        G = (G + G.conj().T) / 2
        lam = np.clip(np.linalg.eigvalsh(G)[::-1], 0, None)
        n_use = int((lam > 0.95).sum())
        pr = lam.sum() ** 2 / (lam ** 2).sum()
        ls = np.sort(np.array(lam_stored[i]).ravel())[::-1]
        d32 = float(np.abs(lam[:32] - ls[:32]).max())
        exp = want[round(float(z), 1)] if round(float(z), 1) in want else want[int(z)]
        good = (n_use == exp) and (d32 < 1e-12)
        ok &= good
        print(f"{z:8.1f} {n_use:16d} {exp:9d} {pr:9.1f} {d32:17.2e}"
              f"{'' if good else '   <-- MISMATCH'}")
        if abs(z - 100) < 1e-9:
            print(f"{'':8} participation ratio at z=100: {pr:.1f} (expected 313.4)")
    print(f"\n  GATE A: {'PASS' if ok else 'FAIL'}")
    return ok


# ── Gate B: dictionary construction convention ───────────────────────────
def fingerprint(A, B):
    D = np.empty((A.shape[0] ** 2, A.shape[1]), dtype=np.complex128)
    for p in range(A.shape[1]):
        D[:, p] = np.outer(A[:, p], B[p, :]).T.reshape(-1)
    s = np.linalg.svd(D, compute_uv=False)
    Dn = D / np.linalg.norm(D, axis=0, keepdims=True)
    Gm = np.abs(Dn.conj().T @ Dn)
    np.fill_diagonal(Gm, 0.0)
    lam = s ** 2
    return dict(B_frob_sq=float(np.linalg.norm(B) ** 2),
                A_frob_sq=float(np.linalg.norm(A) ** 2),
                D_frob_sq=float(np.linalg.norm(D) ** 2),
                coherence=float(Gm.max()),
                effective_rank=float(lam.sum() ** 2 / (lam ** 2).sum()),
                sigma_max=float(s[0]), sigma_min=float(s[-1]),
                cond=float(s[0] / s[-1]),
                pinv_frob=float(np.linalg.norm(
                    np.linalg.pinv(D, rcond=max(D.shape) * np.finfo(float).eps), "fro")))


def gate_B():
    print()
    print("=" * 78)
    print("GATE B -- construction convention vs stored fingerprints")
    print("=" * 78)
    print(f"  mode basis: z = {Z_X3} mm (= K_side x L_mm), embedding grid {GRID_BASIS}")
    print("  -- fixed by run_X3_memory_block.m, not inferred\n")
    ab = loadmat(str(RES / "X3_memory_block" / "AB_export.mat"))
    want = {16: dict(B_frob_sq=3.467, A_frob_sq=6.063, D_frob_sq=0.0249,
                     coherence=0.687, effective_rank=155.2, sigma_max=0.0192),
            32: dict(B_frob_sq=6.781, A_frob_sq=11.488, D_frob_sq=0.0900,
                     coherence=0.626, effective_rank=330.7, sigma_max=0.0270)}
    ok = True
    for r in (16, 32):
        fp = fingerprint(ab[f"A_r{r}_random"], ab[f"B_r{r}_random"])
        print(f"  r = {r}, random family")
        for k, w in want[r].items():
            got = fp[k]
            rel = abs(got - w) / max(abs(w), 1e-30)
            good = rel < 0.01
            ok &= good
            print(f"    {k:16s} {got:12.5g}  expected {w:10.5g}  "
                  f"rel {rel:7.2e} {'ok' if good else '<-- MISMATCH'}")
    # trained family cross-check against R1's recorded sv_max / cond
    fp = fingerprint(ab["A_r16"], ab["B_r16"])
    print(f"\n  r = 16, trained-AoA: sigma_max {fp['sigma_max']:.6f} "
          f"(R1 recorded 0.15769954), cond {fp['cond']:.3f} (R1 82.954)")
    ok &= abs(fp["sigma_max"] - 0.15769954) / 0.15769954 < 0.01
    print(f"\n  GATE B: {'PASS' if ok else 'FAIL'}")
    return ok


# ── Gate C: grid/precision confound + export optimised operators ─────────
def build_AB_torch(theta_B, theta_A, Vm, grid):
    asm = R1.get_asm()
    tb = torch.tensor(theta_B, dtype=torch.float32)
    ta = torch.tensor(theta_A, dtype=torch.float32)
    vm = torch.tensor(Vm, dtype=torch.complex64)
    r = Vm.shape[1]
    with torch.no_grad():
        Vin = torch.tensor(
            np.ascontiguousarray(Vm.reshape(N, N, r, order="F").transpose(2, 0, 1)),
            dtype=torch.complex64)
        outB = R1.stack_forward(tb, Vin, asm, grid=grid)
        Bm = outB.permute(0, 2, 1).reshape(r, R1.M_CELL).transpose(0, 1)
        eye = torch.zeros(R1.M_CELL, N, N, dtype=torch.complex64)
        idx = torch.arange(R1.M_CELL)
        eye[idx, idx % N, idx // N] = 1.0
        outA = R1.stack_forward(ta, eye, asm, grid=grid)
        flatA = outA.permute(0, 2, 1).reshape(R1.M_CELL, R1.M_CELL)
        Am = vm.conj().T @ flatA.T
    return Am.numpy().astype(np.complex128), Bm.numpy().astype(np.complex128)


def gate_C():
    print()
    print("=" * 78)
    print("GATE C -- grid/precision confound, and export of optimised operators")
    print("=" * 78)
    opt = loadmat(str(RES / "R1_dictionary_design" / "optimised_masks.mat"))
    ab_path = RES / "X3_memory_block" / "AB_export.mat"
    ab = loadmat(str(ab_path))
    new = {}
    rows = []
    for r in (16, 32):
        Vm = np.load(V.HERE / f"mode_basis_r{r}.npy")          # z=120, grid 256
        tB = np.transpose(opt[f"theta_B_r{r}"], (1, 2, 0))     # (K,32,32)->(32,32,K)
        tA = np.transpose(opt[f"theta_A_r{r}"], (1, 2, 0))
        tB = np.transpose(tB, (2, 0, 1)); tA = np.transpose(tA, (2, 0, 1))
        for grid in (64, 128):
            A, B = build_AB_torch(tB, tA, Vm, grid)
            fp = fingerprint(A, B)
            fp.update(r=r, grid=grid, family="optimised")
            rows.append(fp)
            print(f"  r={r:2d} grid={grid:3d}: D_frob_sq={fp['D_frob_sq']:.5g} "
                  f"cond={fp['cond']:.4g} sigma_max={fp['sigma_max']:.5g} "
                  f"pinv_frob/r={fp['pinv_frob']/r:.5g}")
            if grid == 128:                                     # X3's convention
                new[f"A_r{r}_optimised"] = A
                new[f"B_r{r}_optimised"] = B
    for k, v in ab.items():
        if not k.startswith("__") and k not in new:
            new[k] = v
    savemat(str(ab_path), new)
    print(f"\n  exported A/B_r{{16,32}}_optimised (grid 128) -> {ab_path.name}")
    print("  (closes the blocking item in HANDOFF.md section 2)")
    import pandas as pd
    df = pd.DataFrame(rows)
    out = RES / "round3_verification"; out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "gateC_grid_confound.csv", index=False)
    for r in (16, 32):
        a = df[(df.r == r) & (df.grid == 64)].iloc[0]
        b = df[(df.r == r) & (df.grid == 128)].iloc[0]
        print(f"  r={r}: pinv_frob/r  grid64 {a.pinv_frob/r:.4g} vs "
              f"grid128 {b.pinv_frob/r:.4g}  "
              f"({abs(a.pinv_frob-b.pinv_frob)/b.pinv_frob:.1%} apart)")
    return df


if __name__ == "__main__":
    a = gate_A()
    b = gate_B()
    c = gate_C()
    print("\n" + "=" * 78)
    print(f"GATES: A={'PASS' if a else 'FAIL'}  B={'PASS' if b else 'FAIL'}  "
          f"C=reported")
