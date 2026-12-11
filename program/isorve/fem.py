"""Voxel finite-element homogenization of a two-phase periodic RVE.

Every voxel is an 8-node hexahedron (trilinear, 2x2x2 Gauss points) with its own
isotropic bulk modulus K and shear modulus G. Periodic boundary conditions:
    u(x) = eps_bar . x + u_tilde(x),   u_tilde periodic.
Six unit macro strains (Voigt order 11, 22, 33, 23, 13, 12, engineering shear)
give the six columns of the effective stiffness C_eff = <sigma> / eps_bar.

The global matrix is assembled directly in a 27-point stencil, which is far
lighter in memory than element-by-element triplets.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import os
try:                                   # AMG preconditioner (compiled); optional
    if os.environ.get('ISORVE_NO_PYAMG'):
        raise ImportError('disabled by ISORVE_NO_PYAMG')
    import pyamg
    PYAMG_ERROR = None
except Exception as _e:                # missing, or blocked (e.g. by Windows App Control)
    pyamg = None
    PYAMG_ERROR = str(_e)


def _preconditioner(K, B):
    """AMG V-cycle if pyamg loads; otherwise 3x3 nodal block-Jacobi (numpy/scipy only, slower)."""
    if pyamg is not None:
        return pyamg.smoothed_aggregation_solver(K, B=B, max_coarse=400).aspreconditioner(cycle='V'), 3000
    K = K.tocsr(); nb = K.shape[0] // 3
    D = np.zeros((nb, 3, 3)); base = 3 * np.arange(nb)
    for a in range(3):
        for b in range(3):
            D[:, a, b] = np.asarray(K[base + a, base + b]).ravel()
    Dinv = np.linalg.inv(D)
    def apply(r):
        return np.einsum('nij,nj->ni', Dinv, r.reshape(nb, 3)).ravel()
    return spla.LinearOperator(K.shape, matvec=apply, dtype=float), 50000

CORNERS = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                    [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]])
# isotropic stiffness C = K * CK + G * CG   (Voigt, engineering shear)
CK = np.zeros((6, 6)); CK[:3, :3] = 1.0
CG = np.diag([2.0, 2, 2, 1, 1, 1]); CG[:3, :3] -= 2.0 / 3.0


def iso_voigt(K, G):
    return K * CK + G * CG


def _hex8():
    g = np.array([0.5 - 0.5 / np.sqrt(3), 0.5 + 0.5 / np.sqrt(3)])
    KeK = np.zeros((24, 24)); KeG = np.zeros((24, 24)); Bint = np.zeros((6, 24))
    for xi in g:
        for eta in g:
            for zeta in g:
                p = np.array([xi, eta, zeta])
                dN = np.zeros((8, 3))
                for a, c in enumerate(CORNERS):
                    f = np.where(c == 1, p, 1 - p)
                    s = np.where(c == 1, 1.0, -1.0)
                    dN[a] = [s[0] * f[1] * f[2], f[0] * s[1] * f[2], f[0] * f[1] * s[2]]
                B = np.zeros((6, 24))
                for a in range(8):
                    dx, dy, dz = dN[a]
                    B[0, 3 * a] = dx; B[1, 3 * a + 1] = dy; B[2, 3 * a + 2] = dz
                    B[3, 3 * a + 1] = dz; B[3, 3 * a + 2] = dy
                    B[4, 3 * a] = dz; B[4, 3 * a + 2] = dx
                    B[5, 3 * a] = dy; B[5, 3 * a + 1] = dx
                w = 1.0 / 8.0
                KeK += B.T @ CK @ B * w
                KeG += B.T @ CG @ B * w
                Bint += B * w
    return KeK, KeG, Bint


KEK, KEG, BINT = _hex8()


def _offset_index(d):
    return (d[0] + 1) * 9 + (d[1] + 1) * 3 + (d[2] + 1)


def homogenize(Kf, Gf, tol=1e-8, return_info=False):
    """Kf, Gf: arrays (N, N, N) of voxel bulk and shear moduli. Returns 6x6 C_eff (Voigt)."""
    N = Kf.shape[0]
    assert Kf.shape == (N, N, N)
    nn = N ** 3
    # ---- stencil assembly: S[node, offset, i, j]
    S = np.zeros((N, N, N, 27, 3, 3))
    for a in range(8):
        ca = CORNERS[a]
        Kr = np.roll(Kf, shift=tuple(ca), axis=(0, 1, 2))[..., None, None]
        Gr = np.roll(Gf, shift=tuple(ca), axis=(0, 1, 2))[..., None, None]
        for b in range(8):
            off = _offset_index(CORNERS[b] - ca)
            S[:, :, :, off] += Kr * KEK[3 * a:3 * a + 3, 3 * b:3 * b + 3] + Gr * KEG[3 * a:3 * a + 3, 3 * b:3 * b + 3]
    # ---- CSR: row (node, i), 27 offsets x 3 columns each
    ix, iy, iz = np.meshgrid(np.arange(N), np.arange(N), np.arange(N), indexing='ij')
    nbr = np.empty((N, N, N, 27), dtype=np.int64)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                nbr[..., _offset_index((dx, dy, dz))] = (((ix + dx) % N) * N + (iy + dy) % N) * N + (iz + dz) % N
    nbr = nbr.reshape(nn, 27)
    data = S.reshape(nn, 27, 3, 3).transpose(0, 2, 1, 3).reshape(-1)          # (node, i, off, j)
    cols = (3 * nbr[:, None, :, None] + np.arange(3)[None, None, None, :])
    cols = np.broadcast_to(cols, (nn, 3, 27, 3)).reshape(-1).astype(np.int32)
    indptr = np.arange(0, 3 * nn * 81 + 1, 81, dtype=np.int64)
    del S
    Kmat = sp.csr_matrix((data, cols, indptr), shape=(3 * nn, 3 * nn))
    # ---- loads for the six unit macro strains
    F = np.zeros((N, N, N, 3, 6))
    FK = -(BINT.T @ CK); FG = -(BINT.T @ CG)                                     # 24 x 6
    for a in range(8):
        ca = CORNERS[a]
        Kr = np.roll(Kf, shift=tuple(ca), axis=(0, 1, 2))[..., None, None]
        Gr = np.roll(Gf, shift=tuple(ca), axis=(0, 1, 2))[..., None, None]
        F += Kr * FK[3 * a:3 * a + 3] + Gr * FG[3 * a:3 * a + 3]
    F = F.reshape(3 * nn, 6)
    # ---- remove rigid translation: fix node 0
    keep = np.arange(3, 3 * nn)
    Kr_ = Kmat[keep][:, keep].tocsr()
    Bns = np.zeros((Kr_.shape[0], 3))
    for d in range(3):
        Bns[(keep % 3) == d, d] = 1.0
    M, maxit = _preconditioner(Kr_, Bns)
    U = np.zeros((3 * nn, 6)); iters = []
    for j in range(6):
        cnt = [0]
        x, info = spla.cg(Kr_, F[keep, j], rtol=tol, M=M, maxiter=maxit,
                          callback=lambda xk: cnt.__setitem__(0, cnt[0] + 1))
        U[keep, j] = x; iters.append(cnt[0])
    U = U.reshape(N, N, N, 3, 6)
    # ---- volume-averaged stress
    Ceff = np.zeros((6, 6))
    for j in range(6):
        strain = np.zeros((N, N, N, 6))
        for a in range(8):
            ua = np.roll(U[..., j], shift=tuple(-CORNERS[a]), axis=(0, 1, 2))   # node a of each element
            strain += ua @ BINT[:, 3 * a:3 * a + 3].T
        strain[..., j] += 1.0
        sig = Kf[..., None] * (strain @ CK.T) + Gf[..., None] * (strain @ CG.T)
        Ceff[:, j] = sig.reshape(-1, 6).mean(axis=0)
    Ceff = 0.5 * (Ceff + Ceff.T)
    if return_info:
        return Ceff, dict(iters=iters, dofs=3 * nn)
    return Ceff


# ---------------------------------------------------------------------------
# General per-voxel anisotropic stiffness (needed for laminate composite voxels)
# ---------------------------------------------------------------------------
def _basis():
    g = np.array([0.5 - 0.5 / np.sqrt(3), 0.5 + 0.5 / np.sqrt(3)])
    Bs = []
    for xi in g:
        for eta in g:
            for zeta in g:
                p = np.array([xi, eta, zeta]); dN = np.zeros((8, 3))
                for a, c in enumerate(CORNERS):
                    f = np.where(c == 1, p, 1 - p); s = np.where(c == 1, 1.0, -1.0)
                    dN[a] = [s[0] * f[1] * f[2], f[0] * s[1] * f[2], f[0] * f[1] * s[2]]
                B = np.zeros((6, 24))
                for a in range(8):
                    dx, dy, dz = dN[a]
                    B[0, 3 * a] = dx; B[1, 3 * a + 1] = dy; B[2, 3 * a + 2] = dz
                    B[3, 3 * a + 1] = dz; B[3, 3 * a + 2] = dy
                    B[4, 3 * a] = dz; B[4, 3 * a + 2] = dx
                    B[5, 3 * a] = dy; B[5, 3 * a + 1] = dx
                Bs.append(B)
    pairs = [(p, q) for p in range(6) for q in range(p, 6)]
    KB = np.zeros((21, 24, 24))
    for n, (p, q) in enumerate(pairs):
        E = np.zeros((6, 6)); E[p, q] = 1; E[q, p] = 1
        KB[n] = sum(B.T @ E @ B for B in Bs) / 8.0
    return pairs, KB


PAIRS, KBASIS = _basis()


def homogenize_general(Cel, tol=1e-5, return_info=False):
    """Cel: (N, N, N, 6, 6) Voigt stiffness of every voxel (engineering shear)."""
    N = Cel.shape[0]; nn = N ** 3
    coef = np.stack([Cel[..., p, q] for (p, q) in PAIRS], -1)              # (N,N,N,21)
    S = np.zeros((N, N, N, 27, 3, 3))
    for a in range(8):
        ca = CORNERS[a]
        cr = np.roll(coef, shift=tuple(ca), axis=(0, 1, 2))
        for b in range(8):
            off = _offset_index(CORNERS[b] - ca)
            blk = KBASIS[:, 3 * a:3 * a + 3, 3 * b:3 * b + 3].reshape(21, 9)
            S[:, :, :, off] += (cr @ blk).reshape(N, N, N, 3, 3)
    ix, iy, iz = np.meshgrid(np.arange(N), np.arange(N), np.arange(N), indexing='ij')
    nbr = np.empty((N, N, N, 27), dtype=np.int64)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                nbr[..., _offset_index((dx, dy, dz))] = (((ix + dx) % N) * N + (iy + dy) % N) * N + (iz + dz) % N
    nbr = nbr.reshape(nn, 27)
    data = S.reshape(nn, 27, 3, 3).transpose(0, 2, 1, 3).reshape(-1)
    cols = np.broadcast_to(3 * nbr[:, None, :, None] + np.arange(3)[None, None, None, :], (nn, 3, 27, 3)).reshape(-1).astype(np.int32)
    indptr = np.arange(0, 3 * nn * 81 + 1, 81, dtype=np.int64)
    del S
    Kmat = sp.csr_matrix((data, cols, indptr), shape=(3 * nn, 3 * nn))
    # loads: f_e = - Bint^T C_e eps_bar
    F = np.zeros((N, N, N, 3, 6))
    for a in range(8):
        Cr = np.roll(Cel, shift=tuple(CORNERS[a]), axis=(0, 1, 2))           # (N,N,N,6,6)
        F -= np.einsum('pi,...pj->...ij', BINT[:, 3 * a:3 * a + 3], Cr)
    F = F.reshape(3 * nn, 6)
    keep = np.arange(3, 3 * nn)
    Kr_ = Kmat[keep][:, keep].tocsr()
    Bns = np.zeros((Kr_.shape[0], 3))
    for d in range(3):
        Bns[(keep % 3) == d, d] = 1.0
    M, maxit = _preconditioner(Kr_, Bns)
    U = np.zeros((3 * nn, 6)); iters = []
    for j in range(6):
        cnt = [0]
        x, info = spla.cg(Kr_, F[keep, j], rtol=tol, M=M, maxiter=maxit,
                          callback=lambda xk: cnt.__setitem__(0, cnt[0] + 1))
        U[keep, j] = x; iters.append(cnt[0])
    U = U.reshape(N, N, N, 3, 6)
    Ceff = np.zeros((6, 6))
    for j in range(6):
        strain = np.zeros((N, N, N, 6))
        for a in range(8):
            ua = np.roll(U[..., j], shift=tuple(-CORNERS[a]), axis=(0, 1, 2))
            strain += ua @ BINT[:, 3 * a:3 * a + 3].T
        strain[..., j] += 1.0
        sig = np.einsum('...pq,...q->...p', Cel, strain)
        Ceff[:, j] = sig.reshape(-1, 6).mean(axis=0)
    Ceff = 0.5 * (Ceff + Ceff.T)
    return (Ceff, dict(iters=iters, dofs=3 * nn)) if return_info else Ceff


# ---------------------------------------------------------------------------
# Incompatible-mode hexahedron (Wilson-Taylor, as Abaqus C3D8I)
# 9 internal bubble modes u_c += a_cm (1 - xi_m^2), statically condensed.
# They remove the parasitic shear stiffness of the trilinear element.
# ---------------------------------------------------------------------------
def _basis_incompatible():
    g = np.array([0.5 - 0.5 / np.sqrt(3), 0.5 + 0.5 / np.sqrt(3)])
    Bu, Ba = [], []
    for xi in g:
        for eta in g:
            for zeta in g:
                p = np.array([xi, eta, zeta]); dN = np.zeros((8, 3))
                for a, c in enumerate(CORNERS):
                    f = np.where(c == 1, p, 1 - p); s = np.where(c == 1, 1.0, -1.0)
                    dN[a] = [s[0] * f[1] * f[2], f[0] * s[1] * f[2], f[0] * f[1] * s[2]]
                B = np.zeros((6, 24))
                for a in range(8):
                    dx, dy, dz = dN[a]
                    B[0, 3 * a] = dx; B[1, 3 * a + 1] = dy; B[2, 3 * a + 2] = dz
                    B[3, 3 * a + 1] = dz; B[3, 3 * a + 2] = dy
                    B[4, 3 * a] = dz; B[4, 3 * a + 2] = dx
                    B[5, 3 * a] = dy; B[5, 3 * a + 1] = dx
                Bu.append(B)
                nat = 2 * p - 1                                    # natural coordinates
                dphi = -4 * nat                                    # d(1 - xi_m^2)/dx_m, h = 1
                A = np.zeros((6, 9))
                voigt_of = {(0, 0): 0, (1, 1): 1, (2, 2): 2, (1, 2): 3, (2, 1): 3, (0, 2): 4, (2, 0): 4, (0, 1): 5, (1, 0): 5}
                for c in range(3):              # displacement component
                    for m in range(3):          # bubble direction
                        A[voigt_of[(c, m)], 3 * c + m] += dphi[m]
                Ba.append(A)
    pairs = [(p, q) for p in range(6) for q in range(p, 6)]
    Kuu = np.zeros((21, 24, 24)); Kua = np.zeros((21, 24, 9)); Kaa = np.zeros((21, 9, 9))
    for n, (p, q) in enumerate(pairs):
        E = np.zeros((6, 6)); E[p, q] = 1; E[q, p] = 1
        Kuu[n] = sum(B.T @ E @ B for B in Bu) / 8
        Kua[n] = sum(B.T @ E @ A for B, A in zip(Bu, Ba)) / 8
        Kaa[n] = sum(A.T @ E @ A for A in Ba) / 8
    return Kuu, Kua, Kaa


KUU, KUA, KAA = _basis_incompatible()


def homogenize_incompatible(Cel, tol=1e-5, return_info=False):
    """Same as homogenize_general but with condensed incompatible-mode elements.
    For undistorted voxels the bubble strains integrate to zero, so loads and the
    volume-averaged stress are computed from the compatible part only."""
    N = Cel.shape[0]; nn = N ** 3
    coef = np.stack([Cel[..., p, q] for (p, q) in PAIRS], -1).reshape(nn, 21)
    Kc = np.empty((nn, 24, 24))
    chunk = 20000
    for s0 in range(0, nn, chunk):
        c = coef[s0:s0 + chunk]
        kuu = np.einsum('en,nij->eij', c, KUU); kua = np.einsum('en,nij->eij', c, KUA); kaa = np.einsum('en,nij->eij', c, KAA)
        Kc[s0:s0 + chunk] = kuu - kua @ np.linalg.solve(kaa, np.swapaxes(kua, 1, 2))
    Kc = Kc.reshape(N, N, N, 24, 24)
    S = np.zeros((N, N, N, 27, 3, 3))
    for a in range(8):
        ca = CORNERS[a]
        for b in range(8):
            off = _offset_index(CORNERS[b] - ca)
            S[:, :, :, off] += np.roll(Kc[..., 3 * a:3 * a + 3, 3 * b:3 * b + 3], shift=tuple(ca), axis=(0, 1, 2))
    del Kc
    ix, iy, iz = np.meshgrid(np.arange(N), np.arange(N), np.arange(N), indexing='ij')
    nbr = np.empty((N, N, N, 27), dtype=np.int64)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                nbr[..., _offset_index((dx, dy, dz))] = (((ix + dx) % N) * N + (iy + dy) % N) * N + (iz + dz) % N
    nbr = nbr.reshape(nn, 27)
    data = S.reshape(nn, 27, 3, 3).transpose(0, 2, 1, 3).reshape(-1)
    cols = np.broadcast_to(3 * nbr[:, None, :, None] + np.arange(3)[None, None, None, :], (nn, 3, 27, 3)).reshape(-1).astype(np.int32)
    indptr = np.arange(0, 3 * nn * 81 + 1, 81, dtype=np.int64)
    del S
    Kmat = sp.csr_matrix((data, cols, indptr), shape=(3 * nn, 3 * nn))
    F = np.zeros((N, N, N, 3, 6))
    for a in range(8):
        Cr = np.roll(Cel, shift=tuple(CORNERS[a]), axis=(0, 1, 2))
        F -= np.einsum('pi,...pj->...ij', BINT[:, 3 * a:3 * a + 3], Cr)
    F = F.reshape(3 * nn, 6)
    keep = np.arange(3, 3 * nn)
    Kr_ = Kmat[keep][:, keep].tocsr()
    Bns = np.zeros((Kr_.shape[0], 3))
    for d in range(3):
        Bns[(keep % 3) == d, d] = 1.0
    M, maxit = _preconditioner(Kr_, Bns)
    U = np.zeros((3 * nn, 6)); iters = []
    for j in range(6):
        cnt = [0]
        x, info = spla.cg(Kr_, F[keep, j], rtol=tol, M=M, maxiter=maxit,
                          callback=lambda xk: cnt.__setitem__(0, cnt[0] + 1))
        U[keep, j] = x; iters.append(cnt[0])
    U = U.reshape(N, N, N, 3, 6)
    # energy-consistent effective stiffness: C_eff = (1/V) sum_e [Kc-energy + coupling]
    # computed from the condensed element: sigma_avg_e = C_e (eps_bar + Bint u_e) because
    # the bubble strains have zero element average.
    Ceff = np.zeros((6, 6))
    for j in range(6):
        strain = np.zeros((N, N, N, 6))
        for a in range(8):
            ua = np.roll(U[..., j], shift=tuple(-CORNERS[a]), axis=(0, 1, 2))
            strain += ua @ BINT[:, 3 * a:3 * a + 3].T
        strain[..., j] += 1.0
        sig = np.einsum('...pq,...q->...p', Cel, strain)
        Ceff[:, j] = sig.reshape(-1, 6).mean(axis=0)
    Ceff = 0.5 * (Ceff + Ceff.T)
    return (Ceff, dict(iters=iters, dofs=3 * nn)) if return_info else Ceff
