"""Isotropy measures and directional moduli of a 6x6 Voigt stiffness matrix.

Voigt order 11, 22, 33, 23, 13, 12 with engineering shear strain.
Mandel form multiplies the shear rows/columns by sqrt(2); in Mandel form the
matrix norm equals the tensor norm ||C|| = sqrt(C_ijkl C_ijkl).
"""
import numpy as np

VOIGT = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
W = np.array([1, 1, 1, np.sqrt(2), np.sqrt(2), np.sqrt(2)])
I3 = np.eye(3)


def voigt_to_mandel(Cv):
    return Cv * np.outer(W, W)


def mandel_to_voigt(Cm):
    return Cm / np.outer(W, W)


def voigt_to_tensor(Cv):
    T = np.zeros((3, 3, 3, 3))
    for a, (i, j) in enumerate(VOIGT):
        for b, (k, l) in enumerate(VOIGT):
            for p, q in {(i, j), (j, i)}:
                for s, t in {(k, l), (l, k)}:
                    T[p, q, s, t] = Cv[a, b]
    return T


def tensor_to_voigt(T):
    return np.array([[T[i, j, k, l] for (k, l) in VOIGT] for (i, j) in VOIGT])


def compliance_tensor(Cv):
    """S as a 4th-order tensor (S_ijkl with eps_ij = S_ijkl sigma_kl)."""
    Sm = np.linalg.inv(voigt_to_mandel(Cv))
    return voigt_to_tensor(mandel_to_voigt(Sm))


P1 = np.einsum('ij,kl->ijkl', I3, I3) / 3
IS = 0.5 * (np.einsum('ik,jl->ijkl', I3, I3) + np.einsum('il,jk->ijkl', I3, I3))
P2 = IS - P1


def iso_projection(Cv):
    """Nearest isotropic tensor in the tensor norm: K = C_iijj / 9, G = (C_ijij - C_iijj/3) / 10."""
    C = voigt_to_tensor(Cv)
    K = np.einsum('iijj', C) / 9
    G = (np.einsum('ijij', C) - np.einsum('iijj', C) / 3) / 10
    return K, G, tensor_to_voigt(3 * K * P1 + 2 * G * P2)


def d_iso(Cv):
    """||C - C_iso|| / ||C||, tensor (Mandel) norm. Zero only for an isotropic C."""
    _, _, Ci = iso_projection(Cv)
    return float(np.linalg.norm(voigt_to_mandel(Cv - Ci)) / np.linalg.norm(voigt_to_mandel(Cv)))


def universal_anisotropy(Cv):
    """A^U = 5 G_V/G_R + K_V/K_R - 6 (Ranganathan & Ostoja-Starzewski 2008)."""
    C = voigt_to_tensor(Cv); S = compliance_tensor(Cv)
    KV = np.einsum('iijj', C) / 9; GV = (np.einsum('ijij', C) - np.einsum('iijj', C) / 3) / 10
    KR = 1 / np.einsum('iijj', S); GR = 1 / (0.4 * (np.einsum('ijij', S) - np.einsum('iijj', S) / 3))
    return float(5 * GV / GR + KV / KR - 6)


def sphere_dirs(n=4000, seed=0):
    v = np.random.default_rng(seed).normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1)[:, None]


def young_dir(Cv, n):
    """E(n) = 1 / (n⊗n : S : n⊗n): stiffness under uniaxial STRESS along n."""
    S = compliance_tensor(Cv)
    return 1 / np.einsum('ijkl,ni,nj,nk,nl->n', S, n, n, n, n)


def longitudinal_dir(Cv, n):
    """C_n = n⊗n : C : n⊗n: stress along n per unit uniaxial STRAIN along n."""
    C = voigt_to_tensor(Cv)
    return np.einsum('ijkl,ni,nj,nk,nl->n', C, n, n, n, n)


# ---------------- C_n (longitudinal / P-wave modulus) criterion ----------------
def fibonacci_dirs(n=2000):
    """Nearly uniform directions on the unit sphere (equal area per point)."""
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    t = np.pi * (1 + 5 ** 0.5) * i
    s = np.sqrt(1 - z ** 2)
    return np.stack([s * np.cos(t), s * np.sin(t), z], 1)


def _voigt_strain(n):
    return np.stack([n[:, 0] ** 2, n[:, 1] ** 2, n[:, 2] ** 2,
                     2 * n[:, 1] * n[:, 2], 2 * n[:, 0] * n[:, 2], 2 * n[:, 0] * n[:, 1]], 1)


def cn_stats(Cv, ndir=2000, refine=True):
    """Isotropy statistics of C_n = n⊗n : C : n⊗n over the whole unit sphere.
    delta_C = C_n,max / C_n,min - 1  (the reported isotropy parameter),
    Cn_rms  = RMS deviation of C_n over the sphere / mean C_n.
    The extremes are refined by a local search from the best grid directions."""
    Cv = 0.5 * (np.asarray(Cv, float) + np.asarray(Cv, float).T)
    f = lambda n: np.einsum('ni,ij,nj->n', _voigt_strain(np.atleast_2d(n)), Cv, _voigt_strain(np.atleast_2d(n)))
    n = fibonacci_dirs(ndir); v = f(n)
    mean = float(v.mean()); rms = float(v.std() / mean); lo, hi = float(v.min()), float(v.max())
    if refine:
        for sign, i0 in ((1, int(v.argmin())), (-1, int(v.argmax()))):
            x = n[i0].copy(); best = sign * f(x)[0]; step = 0.05
            while step > 1e-7:
                moved = False
                for d in np.vstack([np.eye(3), -np.eye(3)]):
                    y = x + step * d; y /= np.linalg.norm(y); val = sign * f(y)[0]
                    if val < best - 1e-15:
                        x, best, moved = y, val, True
                if not moved:
                    step *= 0.5
            if sign == 1: lo = min(lo, best)
            else: hi = max(hi, -best)
    return dict(Cn_mean=mean, Cn_min=float(lo), Cn_max=float(hi), delta_C=float(hi / lo - 1), Cn_rms=rms)


def cn_rms_map(ndir=2000):
    """Linear map L (r x 36) with |L y| = RMS over the sphere of the C_n deviation produced by an
    anisotropic Mandel 6x6 tensor y (flattened), scaled so that the largest singular value is 1.
    Only the fully symmetric part of y (15 of 21 constants) reaches C_n, so L has rank <= 14 after
    removing the mean."""
    n = fibonacci_dirs(ndir)
    a = _voigt_strain(n) / W                                  # Voigt strain -> Mandel weights
    B = np.einsum('ni,nj->nij', a, a).reshape(ndir, 36)
    B0 = (B - B.mean(0)) / np.sqrt(ndir)
    U, S, Vt = np.linalg.svd(B0, full_matrices=False)
    keep = S > 1e-10 * S[0]
    return (S[keep, None] * Vt[keep]) / S[0], S[0]


CN_L, CN_SCALE = cn_rms_map()        # |CN_L y| * CN_SCALE = RMS of C_n deviation (units of y)


def cn_rel(Cv):
    """mean C_n divided by ||C|| (Mandel); converts the CN_L norm of y = A/||C|| into an RMS relative to mean C_n."""
    return cn_stats(Cv, refine=False)['Cn_mean'] / np.linalg.norm(voigt_to_mandel(Cv))


def summary(Cv):
    K, G, _ = iso_projection(Cv)
    n = sphere_dirs()
    E = young_dir(Cv, n)
    return dict(K_iso=float(K), G_iso=float(G), d_iso=d_iso(Cv), A_U=universal_anisotropy(Cv),
                E_min=float(E.min()), E_max=float(E.max()), E_spread=float(E.max() / E.min() - 1),
                **cn_stats(Cv))


def hashin_shtrikman(phi, Ef, nuf, Em, num):
    """HS bounds for K and G of a two-phase isotropic composite (phase f stiffer)."""
    K1, G1 = Em / (3 * (1 - 2 * num)), Em / (2 * (1 + num))
    K2, G2 = Ef / (3 * (1 - 2 * nuf)), Ef / (2 * (1 + nuf))
    f1, f2 = 1 - phi, phi
    K_lo = K1 + f2 / (1 / (K2 - K1) + 3 * f1 / (3 * K1 + 4 * G1))
    G_lo = G1 + f2 / (1 / (G2 - G1) + 6 * f1 * (K1 + 2 * G1) / (5 * G1 * (3 * K1 + 4 * G1)))
    K_hi = K2 + f1 / (1 / (K1 - K2) + 3 * f2 / (3 * K2 + 4 * G2))
    G_hi = G2 + f1 / (1 / (G1 - G2) + 6 * f2 * (K2 + 2 * G2) / (5 * G2 * (3 * K2 + 4 * G2)))
    return (K_lo, K_hi), (G_lo, G_hi)
