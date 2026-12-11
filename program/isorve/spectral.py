"""Spectral (k-space) description of a sphere RVE and its isotropy objective.

Indicator of the inclusions:  chi(x) = 1 inside a sphere, 0 outside.
Fourier coefficient on the periodic unit cube, k = 2*pi*m, m integer:
    chi_hat(k) = sum_p v(|k|, r_p) exp(-i k . x_p),
    v(k, r) = 4*pi*(sin(kr) - kr*cos(kr)) / k^3   (transform of one sphere).
Spectral density P(k) = |chi_hat(k)|^2,  sum_{k != 0} P(k) = phi(1 - phi).

To second order in the phase contrast, the anisotropic part of C_eff is a fixed
linear function of the fourth moment tensor
    D4 = sum_k P(k) (xi⊗xi⊗xi⊗xi - I4/15) / (phi(1-phi)),   xi = k/|k|,
because the Green operator Gamma0(xi) contains xi only up to fourth order.
D4 = 0  =>  second-order C_eff is isotropic.

All objectives here have the form  y = sum_k P(k) G[k]  (a vector) and J = |y|^2,
with gradient wrt sphere centers computed analytically.
"""
import numpy as np
from .metrics import voigt_to_mandel, W, I3

I4 = (np.einsum('ij,kl->ijkl', I3, I3) + np.einsum('ik,jl->ijkl', I3, I3)
      + np.einsum('il,jk->ijkl', I3, I3))


def sphere_ft(k, r):
    kr = np.outer(k, r)                                        # (nk, n)
    return 4 * np.pi * (np.sin(kr) - kr * np.cos(kr)) / k[:, None] ** 3


class KSpace:
    def __init__(self, kmax=12, edges=(0, 1.5, 2.5, 3.5, 5.0, 7.0, 9.5, 12.5)):
        rng = np.arange(-kmax, kmax + 1)
        m = np.stack(np.meshgrid(rng, rng, rng, indexing='ij'), -1).reshape(-1, 3)
        half = (m[:, 0] > 0) | ((m[:, 0] == 0) & (m[:, 1] > 0)) | ((m[:, 0] == 0) & (m[:, 1] == 0) & (m[:, 2] > 0))
        mn = np.linalg.norm(m, axis=1)
        keep = half & (mn <= kmax)
        self.m = m[keep].astype(float); self.mn = mn[keep]
        self.kvec = 2 * np.pi * self.m; self.k = 2 * np.pi * self.mn
        self.xi = self.m / self.mn[:, None]
        self.edges = np.asarray(edges)
        self.band = np.clip(np.searchsorted(self.edges, self.mn, side='left') - 1, 0, len(edges) - 2)
        self.nb = len(edges) - 1
        x = self.xi
        self.A4 = (np.einsum('ni,nj,nk,nl->nijkl', x, x, x, x) - I4 / 15).reshape(-1, 81)
        self.A2 = (np.einsum('ni,nj->nij', x, x) - I3 / 3).reshape(-1, 9)

    # ---------- spectrum ----------
    def chi_hat(self, x, r):
        key = (r.shape, float(r.sum()), float((r ** 2).sum()))
        if getattr(self, '_vkey', None) != key:               # radii never change during an optimization
            self._V = sphere_ft(self.k, r); self._vkey = key
        V = self._V                                            # (nk, n)
        E = np.exp(-1j * self.kvec @ x.T)                     # (nk, n)
        return (V * E).sum(1), V, E

    def power(self, x, r):
        c, _, _ = self.chi_hat(x, r)
        return np.abs(c) ** 2

    # ---------- generic objective y = sum_k P(k) G[k],  J = |y|^2 ----------
    def objective(self, x, r, G, target=None):
        c, V, E = self.chi_hat(x, r)
        P = np.abs(c) ** 2
        y = 2 * P @ G                                          # factor 2: half-space
        e = y if target is None else y - target
        J = float(e @ e)
        g_k = 2 * (2 * G @ e)                                  # dJ/dP(k)
        # dP/dx_p = 2 v_p k Im(conj(c) e^{-ik.x_p})
        Q = 2 * V * np.imag(np.conj(c)[:, None] * E)           # (nk, n)
        grad = (Q * g_k[:, None]).T @ self.kvec                # (n, 3)
        return J, grad, y

    # ---------- weight matrices ----------
    def G_theory(self, phi):
        """y = D4 (81 components): pure second-order isotropy condition."""
        return self.A4 / (phi * (1 - phi))

    def band_features(self, x, r, phi):
        """D4 per band (nb x 81), i.e. the anisotropic 4th moment of each |k| shell group."""
        P = 2 * self.power(x, r) / (phi * (1 - phi))
        out = np.zeros((self.nb, 81))
        np.add.at(out, self.band, P[:, None] * self.A4)
        return out

    def captured(self, x, r, phi):
        return float(2 * self.power(x, r).sum() / (phi * (1 - phi)))


# ---------- second-order map from moments to the anisotropic part of C ----------
def to_mandel4(T):
    """4th-order tensor with minor symmetries -> 6x6 Mandel."""
    idx = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
    return np.array([[W[a] * W[b] * T[i, j, k, l] for b, (k, l) in enumerate(idx)] for a, (i, j) in enumerate(idx)])


def sym2(D2):
    return (np.einsum('ik,jl->ijkl', I3, D2) + np.einsum('il,jk->ijkl', I3, D2)
            + np.einsum('jk,il->ijkl', I3, D2) + np.einsum('jl,ik->ijkl', I3, D2))


def physics_basis(ks, dC_mandel, normC):
    """For every k: the two 6x6 Mandel tensors whose band-weighted sums give the
    anisotropic second-order correction:
        T1(k) = dC : Sym2(xi xi - I/3) : dC,   T2(k) = dC : (xi^4 - I4/15) : dC
    returned flattened (nk, 36), divided by ||C_iso||."""
    nk = len(ks.k)
    T1 = np.zeros((nk, 36)); T2 = np.zeros((nk, 36))
    # use linearity: build Mandel images of the 6 independent dev-2nd-order and 15 sym-4th-order basis
    A2 = ks.A2.reshape(nk, 3, 3); A4 = ks.A4.reshape(nk, 3, 3, 3, 3)
    for n in range(nk):
        T1[n] = (dC_mandel @ to_mandel4(sym2(A2[n])) @ dC_mandel).ravel()
        T2[n] = (dC_mandel @ to_mandel4(A4[n]) @ dC_mandel).ravel()
    return T1 / normC, T2 / normC


def G_per_band(ks, phi, weights=None):
    """y = [D4_band1, D4_band2, ...]: every |k| band isotropic on its own."""
    nb = ks.nb; w = np.ones(nb) if weights is None else np.asarray(weights)
    G = np.zeros((len(ks.k), nb * 81))
    for b in range(nb):
        sel = ks.band == b
        G[sel, b * 81:(b + 1) * 81] = w[b] * ks.A4[sel] / (phi * (1 - phi))
    return G


_VI = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
_I = np.array([p[0] for p in _VI]); _J = np.array([p[1] for p in _VI])


def to_mandel4_batch(T):
    """(n,3,3,3,3) -> (n,6,6) Mandel."""
    M = T[:, _I[:, None], _J[:, None], _I[None, :], _J[None, :]]
    return M * np.outer(W, W)


def sym2_batch(D2):
    """(n,3,3) -> (n,3,3,3,3): delta_ik D_jl + delta_il D_jk + delta_jk D_il + delta_jl D_ik."""
    return (np.einsum('ik,njl->nijkl', I3, D2) + np.einsum('il,njk->nijkl', I3, D2)
            + np.einsum('jk,nil->nijkl', I3, D2) + np.einsum('jl,nik->nijkl', I3, D2))


CUBIC_H = (sum(np.einsum('i,j,k,l->ijkl', e, e, e, e) for e in I3) - I4 / 5)
