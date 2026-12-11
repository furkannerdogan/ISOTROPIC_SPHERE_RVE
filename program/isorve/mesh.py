"""Voxel mesh of the sphere RVE.

N^3 hexahedral elements of size h = 1/N. Each voxel gets the inclusion fraction f
it actually contains (sampled on an s x s x s sub-grid). Voxels cut by a sphere
surface receive mixed isotropic moduli, which removes most of the staircase error
of a binary voxel image.
"""
import numpy as np


def inclusion_fraction(x, r, N, s=4):
    M = N * s
    fine = np.zeros((M, M, M), dtype=bool)
    c = (np.arange(M) + 0.5) / M
    for xp, rp in zip(x, r):
        lo = np.floor((xp - rp) * M).astype(int)
        hi = np.ceil((xp + rp) * M).astype(int)
        ix = np.arange(lo[0], hi[0] + 1); iy = np.arange(lo[1], hi[1] + 1); iz = np.arange(lo[2], hi[2] + 1)
        dx = (ix + 0.5) / M - xp[0]; dy = (iy + 0.5) / M - xp[1]; dz = (iz + 0.5) / M - xp[2]
        inside = dx[:, None, None] ** 2 + dy[None, :, None] ** 2 + dz[None, None, :] ** 2 <= rp ** 2
        fine[np.ix_(ix % M, iy % M, iz % M)] |= inside
    return fine.reshape(N, s, N, s, N, s).mean(axis=(1, 3, 5))


def voxel_moduli(f, Ef, nuf, Em, num, binary=False):
    """Voxel K, G. Mixed voxels: Hill average (mean of Voigt and Reuss) of the two phases."""
    Kf, Gf = Ef / (3 * (1 - 2 * nuf)), Ef / (2 * (1 + nuf))
    Km, Gm = Em / (3 * (1 - 2 * num)), Em / (2 * (1 + num))
    if binary:
        f = (f >= 0.5).astype(float)
    KV = f * Kf + (1 - f) * Km; GV = f * Gf + (1 - f) * Gm
    KR = 1 / (f / Kf + (1 - f) / Km); GR = 1 / (f / Gf + (1 - f) / Gm)
    return 0.5 * (KV + KR), 0.5 * (GV + GR)


def resolution_for(r_min, cells_per_radius=3.0, N_min=24, N_max=64):
    """Smallest even N with r_min / h >= cells_per_radius."""
    N = int(np.ceil(cells_per_radius / r_min))
    N += N % 2
    return int(np.clip(N, N_min, N_max))


# ---------------------------------------------------------------------------
# Laminate composite voxels (Kabel, Merkert & Schneider 2015)
# ---------------------------------------------------------------------------
def _iso_voigt(E, nu):
    lam = E * nu / ((1 + nu) * (1 - 2 * nu)); mu = E / (2 * (1 + nu))
    C = np.zeros((6, 6)); C[:3, :3] = lam; C[[0, 1, 2], [0, 1, 2]] += 2 * mu; C[3:, 3:] = np.eye(3) * mu
    return C


def laminate_local(f, Ca, Cb):
    """Exact stiffness of a laminate with normal e3: phase a with fraction f, b with 1-f.
    Tangential strains (11, 22, 12) are continuous; normal tractions (33, 23, 13) are continuous."""
    t = [0, 1, 5]; n = [2, 3, 4]
    f = np.asarray(f)[:, None, None]
    def blocks(C):
        return C[np.ix_(t, t)], C[np.ix_(t, n)], C[np.ix_(n, t)], C[np.ix_(n, n)]
    Att, Atn, Ant, Ann = blocks(Ca); Btt, Btn, Bnt, Bnn = blocks(Cb)
    iAnn, iBnn = np.linalg.inv(Ann), np.linalg.inv(Bnn)
    Cnn = np.linalg.inv(f * iAnn + (1 - f) * iBnn)
    X = f * (iAnn @ Ant) + (1 - f) * (iBnn @ Bnt)                    # <Cnn^-1 Cnt>
    Y = f * (Atn @ iAnn) + (1 - f) * (Btn @ iBnn)                    # <Ctn Cnn^-1>
    Ctt = f * (Att - Atn @ iAnn @ Ant) + (1 - f) * (Btt - Btn @ iBnn @ Bnt) + Y @ Cnn @ X
    Cnt = Cnn @ X
    out = np.zeros((len(f), 6, 6))
    out[:, np.ix_(t, t)[0], np.ix_(t, t)[1]] = Ctt
    out[:, np.ix_(n, n)[0], np.ix_(n, n)[1]] = Cnn
    out[:, np.ix_(n, t)[0], np.ix_(n, t)[1]] = Cnt
    out[:, np.ix_(t, n)[0], np.ix_(t, n)[1]] = np.swapaxes(Cnt, 1, 2)
    return out


_VI = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
_WM = np.array([1, 1, 1, np.sqrt(2), np.sqrt(2), np.sqrt(2)])


def rotate_voigt(C, R):
    """C: (n,6,6) Voigt, R: (n,3,3) with columns = local axes in global coordinates."""
    # Mandel rotation matrix Q with C_glob = Q C_loc Q^T
    n = len(R); Q = np.zeros((n, 6, 6))
    for A, (i, j) in enumerate(_VI):
        for B, (k, l) in enumerate(_VI):
            if k == l:
                Q[:, A, B] = R[:, i, k] * R[:, j, l]
            else:
                Q[:, A, B] = R[:, i, k] * R[:, j, l] + R[:, i, l] * R[:, j, k]
            Q[:, A, B] *= _WM[A] / _WM[B] if k == l else _WM[A] / np.sqrt(2)
    Cm = C * np.outer(_WM, _WM)
    Cg = Q @ Cm @ np.swapaxes(Q, 1, 2)
    return Cg / np.outer(_WM, _WM)


def composite_voxels(x, r, N, Ef, nuf, Em, num, s=4):
    """Per-voxel 6x6 stiffness: pure phases isotropic, cut voxels as laminates whose
    normal points from the sphere center to the voxel center."""
    M = N * s
    lab = np.full((M, M, M), -1, dtype=np.int32)
    for p, (xp, rp) in enumerate(zip(x, r)):
        lo = np.floor((xp - rp) * M).astype(int); hi = np.ceil((xp + rp) * M).astype(int)
        ix = np.arange(lo[0], hi[0] + 1); iy = np.arange(lo[1], hi[1] + 1); iz = np.arange(lo[2], hi[2] + 1)
        dx = (ix + 0.5) / M - xp[0]; dy = (iy + 0.5) / M - xp[1]; dz = (iz + 0.5) / M - xp[2]
        inside = dx[:, None, None] ** 2 + dy[None, :, None] ** 2 + dz[None, None, :] ** 2 <= rp ** 2
        sub = lab[np.ix_(ix % M, iy % M, iz % M)]
        sub[inside] = p
        lab[np.ix_(ix % M, iy % M, iz % M)] = sub
    blk = lab.reshape(N, s, N, s, N, s).transpose(0, 2, 4, 1, 3, 5).reshape(N, N, N, s ** 3)
    f = (blk >= 0).mean(-1)
    owner = blk.max(-1)
    Cf, Cm = _iso_voigt(Ef, nuf), _iso_voigt(Em, num)
    Cel = np.where((f >= 1.0)[..., None, None], Cf, Cm).astype(float)
    mixed = (f > 0) & (f < 1)
    idx = np.argwhere(mixed)
    if len(idx):
        centers = (idx + 0.5) / N
        d = centers - x[owner[mixed]]
        d -= np.round(d)
        nrm = d / (np.linalg.norm(d, axis=1)[:, None] + 1e-15)
        helper = np.where(np.abs(nrm[:, [0]]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))
        t1 = np.cross(nrm, helper); t1 /= np.linalg.norm(t1, axis=1)[:, None]
        t2 = np.cross(nrm, t1)
        R = np.stack([t1, t2, nrm], axis=2)                         # columns
        Cloc = laminate_local(f[mixed], Cf, Cm)
        Cel[mixed] = rotate_voigt(Cloc, R)
    return Cel, f
