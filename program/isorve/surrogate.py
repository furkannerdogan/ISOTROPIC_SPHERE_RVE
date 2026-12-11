"""Machine-learned map from the spectral microstructure description to the
anisotropic part of the FEM stiffness.

Physics-informed linear model (rotation-covariant by construction):
    y = sum_b [ alpha_b * T1_b + beta_b * T2_b ] + c * H_cubic
      T1_b = dC : Sym2(D2_b) : dC,   T2_b = dC : D4_b : dC        (Mandel 6x6)
      D4_b = anisotropic 4th moment of the spectral density in |k| band b,
      D2_b = its trace (2nd moment), dC = C_filler - C_matrix,
      H_cubic = grid-aligned cubic harmonic tensor: absorbs the mesh bias.
    y = (C_FEM - C_iso) / ||C_FEM||  in Mandel form.
Second-order perturbation theory gives this form with fixed alpha, beta; fitting
alpha_b, beta_b to FEM data lets the model weight each length scale correctly at
finite contrast. The optimizer then minimizes the geometric part (c excluded).

Data-driven baseline: an MLP on the raw band moments, with exact data
augmentation by the 24 rotations of the cube.
"""
import itertools
import numpy as np
import os
try:                                   # only needed for the MLP comparison baseline; optional
    if os.environ.get('ISORVE_NO_SKLEARN'):
        raise ImportError('disabled by ISORVE_NO_SKLEARN')
    from sklearn.neural_network import MLPRegressor
    SKLEARN_ERROR = None
except Exception as _e:                # missing, or blocked (e.g. by Windows App Control)
    MLPRegressor = None
    SKLEARN_ERROR = str(_e)
from .spectral import to_mandel4_batch, sym2_batch, CUBIC_H, I3
from .metrics import voigt_to_mandel, iso_projection, voigt_to_tensor, tensor_to_voigt
from .mesh import _iso_voigt

HC_M = to_mandel4_batch(CUBIC_H[None])[0]


def cube_rotations():
    out = []
    for perm in itertools.permutations(range(3)):
        for sg in itertools.product([1, -1], repeat=3):
            R = np.zeros((3, 3))
            for i, p in enumerate(perm): R[i, p] = sg[i]
            if np.linalg.det(R) > 0: out.append(R)
    return out


ROTS = cube_rotations()


def aniso_target(Cv):
    """(C - C_iso)/||C|| in Mandel 6x6."""
    _, _, Ci = iso_projection(Cv)
    return voigt_to_mandel(Cv - Ci) / np.linalg.norm(voigt_to_mandel(Cv))


def grid_cubic_part(Y):
    """Projection of a Mandel 6x6 anisotropic tensor on the grid cubic harmonic."""
    return float(np.sum(Y * HC_M) / np.sum(HC_M * HC_M))


class PhysicsSurrogate:
    def __init__(self, ks, phi, mat):
        Ef, nuf, Em, num = mat
        self.ks, self.phi = ks, phi
        self.dC = voigt_to_mandel(_iso_voigt(Ef, nuf) - _iso_voigt(Em, num))
        Cref = voigt_to_mandel(phi * _iso_voigt(Ef, nuf) + (1 - phi) * _iso_voigt(Em, num))
        self.scale = 1.0 / np.linalg.norm(Cref)
        self.theta = None

    def basis(self, D4b):
        """D4b: (nb, 81) -> (2nb, 36) basis tensors."""
        D4 = D4b.reshape(-1, 3, 3, 3, 3)
        D2 = np.einsum('nijkk->nij', D4)
        T1 = self.dC @ to_mandel4_batch(sym2_batch(D2)) @ self.dC
        T2 = self.dC @ to_mandel4_batch(D4) @ self.dC
        return np.concatenate([T1, T2]).reshape(-1, 36) * self.scale

    def design(self, D4b):
        B = self.basis(D4b)
        return np.vstack([B, HC_M.ravel()[None]])                      # (2nb+1, 36)

    def fit(self, D4_list, Y_list, ridge=1e-8):
        X = np.stack([self.design(d) for d in D4_list])                 # (n, p, 36)
        A = X.transpose(0, 2, 1).reshape(-1, X.shape[1])                # (n*36, p)
        y = np.stack([Y.ravel() for Y in Y_list]).reshape(-1)
        self.theta = np.linalg.solve(A.T @ A + ridge * np.eye(A.shape[1]), A.T @ y)
        return self

    def predict(self, D4b, geometric_only=False):
        th = self.theta.copy()
        if geometric_only: th[-1] = 0.0
        return (th @ self.design(D4b)).reshape(6, 6)

    def bias(self):
        return float(self.theta[-1])

    def G_matrix(self):
        """Per-k weights so that y_geom = sum_k P(k) G[k] (half-space convention of KSpace)."""
        ks = self.ks; nb = ks.nb
        alpha, beta = self.theta[:nb], self.theta[nb:2 * nb]
        A2 = ks.A2.reshape(-1, 3, 3); A4 = ks.A4.reshape(-1, 3, 3, 3, 3)
        T1 = self.dC @ to_mandel4_batch(sym2_batch(A2)) @ self.dC
        T2 = self.dC @ to_mandel4_batch(A4) @ self.dC
        w = (alpha[ks.band][:, None, None] * T1 + beta[ks.band][:, None, None] * T2) * self.scale
        return w.reshape(-1, 36) / (self.phi * (1 - self.phi))


# ---------------- data-driven baseline ----------------
def _rot_D4(D4b, R):
    return np.einsum('ia,jb,kc,ld,nabcd->nijkl', R, R, R, R, D4b.reshape(-1, 3, 3, 3, 3)).reshape(len(D4b), 81)


def _rot_C(Y, R):
    from .metrics import mandel_to_voigt
    T = voigt_to_tensor(mandel_to_voigt(Y))
    return voigt_to_mandel(tensor_to_voigt(np.einsum('ia,jb,kc,ld,abcd->ijkl', R, R, R, R, T)))


IU = np.triu_indices(6)


def _feat(D4b):
    return D4b.reshape(len(D4b), 3, 3, 3, 3)[:, [0, 1, 2, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 1, 2],
                                              [0, 1, 2, 0, 0, 1, 0, 1, 1, 0, 1, 1, 1, 2, 2],
                                              [0, 1, 2, 0, 1, 1, 1, 1, 2, 2, 1, 2, 2, 2, 2],
                                              [0, 1, 2, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2]].ravel()


def _kfold(n, folds, seed):
    """The same splits as scikit-learn's shuffled k-fold with this seed, numpy only."""
    idx = np.arange(n); np.random.RandomState(seed).shuffle(idx)
    sizes = np.full(folds, n // folds); sizes[:n % folds] += 1
    start = 0
    for size in sizes:
        mask = np.zeros(n, bool); mask[idx[start:start + size]] = True; start += size
        yield np.arange(n)[~mask], np.arange(n)[mask]


def mlp_cv(D4_list, Y_list, seed=0, folds=5):
    """5-fold CV of an MLP with cube-rotation augmentation; returns per-sample predictions."""
    if MLPRegressor is None:              # the MLP is only a comparison baseline
        return None
    n = len(D4_list); pred = np.zeros((n, 6, 6))
    for tr, te in _kfold(n, folds, seed):
        Xa, Ya = [], []
        for i in tr:
            for R in ROTS:
                Xa.append(_feat(_rot_D4(D4_list[i], R))); Ya.append(_rot_C(Y_list[i], R)[IU])
        m = MLPRegressor(hidden_layer_sizes=(128, 128), alpha=1e-4, max_iter=3000, random_state=seed)
        sx = np.std(Xa, 0) + 1e-12; sy = np.std(Ya, 0) + 1e-12
        m.fit(np.array(Xa) / sx, np.array(Ya) / sy)
        for i in te:
            v = m.predict((_feat(D4_list[i]) / sx)[None])[0] * sy
            P = np.zeros((6, 6)); P[IU] = v; P = P + P.T - np.diag(np.diag(P)); pred[i] = P
    return pred


def physics_cv(sur_factory, D4_list, Y_list, seed=0, folds=5):
    n = len(D4_list); pred = np.zeros((n, 6, 6))
    for tr, te in _kfold(n, folds, seed):
        s = sur_factory().fit([D4_list[i] for i in tr], [Y_list[i] for i in tr])
        for i in te:
            pred[i] = s.predict(D4_list[i])
    return pred
