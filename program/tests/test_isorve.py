"""Basic correctness checks. Run: python tests/test_isorve.py"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from isorve.fem import homogenize_incompatible, homogenize_general
from isorve.mesh import _iso_voigt, laminate_local, rotate_voigt, composite_voxels
from isorve.geometry import random_spheres, min_gap
from isorve.spectral import KSpace, G_per_band
from isorve.metrics import d_iso, universal_anisotropy, young_dir, longitudinal_dir, sphere_dirs, iso_projection


def test_homogeneous():
    C0 = _iso_voigt(3.0, 0.35); Cel = np.broadcast_to(C0, (6, 6, 6, 6, 6)).copy()
    assert np.abs(homogenize_incompatible(Cel) - C0).max() < 1e-10
    assert np.abs(homogenize_general(Cel) - C0).max() < 1e-6


def test_laminate():
    Ca, Cb = _iso_voigt(72, 0.22), _iso_voigt(3, 0.35); N = 8
    Cel = np.empty((N, N, N, 6, 6)); Cel[:4] = Ca; Cel[4:] = Cb
    L = laminate_local(np.array([0.5]), Ca, Cb)
    R = np.array([[[0, 0, 1], [0, 1, 0], [-1, 0, 0.]]])
    Lx = rotate_voigt(L, R)[0]
    assert np.abs(homogenize_incompatible(Cel) - Lx).max() / Lx.max() < 1e-6


def test_geometry_exact_rho():
    x, r = random_spheres(0.3, 0.07, 0.11, 0.03, seed=3)
    assert abs(4 / 3 * np.pi * np.sum(r ** 3) - 0.3) < 1e-12
    assert min_gap(x, r) >= 0.03 - 1e-6


def test_spectral_gradient():
    x, r = random_spheres(0.3, 0.07, 0.11, 0.03, seed=1)
    ks = KSpace(kmax=8); G = G_per_band(ks, 0.3)
    J, g, _ = ks.objective(x, r, G)
    d = np.random.default_rng(0).normal(size=x.shape); e = 1e-6
    fd = (ks.objective(x + e * d, r, G)[0] - ks.objective(x - e * d, r, G)[0]) / (2 * e)
    assert abs(fd - np.sum(g * d)) < 1e-5 * abs(fd) + 1e-12


def test_metrics():
    C = _iso_voigt(10, 0.3)
    assert d_iso(C) < 1e-12 and abs(universal_anisotropy(C)) < 1e-10
    n = sphere_dirs(500)
    assert np.allclose(young_dir(C, n), 10) and np.allclose(longitudinal_dir(C, n), C[0, 0])
    Cs = np.array([[120, 60, 80, 0, 0, 0], [60, 120, 40, 0, 0, 0], [80, 40, 120, 0, 0, 0],
                   [0, 0, 0, 40, 0, 0], [0, 0, 0, 0, 20, 0], [0, 0, 0, 0, 0, 30.]])
    assert np.allclose(longitudinal_dir(Cs, n), 120)            # C_n blind spot
    assert universal_anisotropy(Cs) > 0.5


def test_cn_criterion():
    from isorve.metrics import cn_stats, CN_L, CN_SCALE, cn_rel
    from isorve.surrogate import aniso_target
    assert cn_stats(_iso_voigt(10, 0.3))['delta_C'] < 1e-12
    rng = np.random.default_rng(4)
    C = _iso_voigt(10, 0.3) + 0.05 * rng.normal(size=(6, 6)); C = 0.5 * (C + C.T)
    s = cn_stats(C)
    rms_map = np.linalg.norm(CN_L @ aniso_target(C).ravel()) * CN_SCALE / cn_rel(C)
    assert abs(rms_map - s['Cn_rms']) < 1e-9 * max(1, s['Cn_rms'])
    assert CN_L.shape[0] == 14                                   # C_n sees 15 constants, minus the mean


def test_two_phase_within_bounds():
    from isorve.metrics import hashin_shtrikman
    x, r = random_spheres(0.3, 0.07, 0.11, 0.03, seed=2)
    Cel, _ = composite_voxels(x, r, 16, 72, 0.22, 3, 0.35)
    K, G, _ = iso_projection(homogenize_incompatible(Cel))
    (Kl, Kh), (Gl, Gh) = hashin_shtrikman(0.3, 72, 0.22, 3, 0.35)
    assert Kl < K < Kh and Gl < G < Gh


def test_strict_radii_and_gap():
    x, r = random_spheres(0.3, 0.05, 0.10, 0.0167, seed=5, strict=True)
    assert r.min() >= 0.05 - 1e-12 and r.max() <= 0.10 + 1e-12
    assert abs(4 / 3 * np.pi * np.sum(r ** 3) - 0.3) < 1e-12
    assert min_gap(x, r) >= 0.0167 - 1e-6


def test_resolve_mesh_rule():
    from isorve.pipeline import Config, resolve
    c, pre = resolve(Config(rho=0.3, r_min=0.05, r_max=0.10, cells_per_radius=3, gap=-1))
    assert max(c.N_verify) == 60 and c.N_train == 30 and abs(c.gap - 1 / 60) < 1e-12
    assert pre['rmin_over_h_finest'] >= 3 - 1e-9
    c0, _ = resolve(Config(rho=0.3))                              # defaults unchanged from v2
    assert c0.N_train == 24 and c0.N_verify == (24, 32, 40, 48) and c0.kmax == 12 and c0.gap == 0.03


def test_radial_distribution_uniform():
    from isorve.geometry import radial_distribution
    x = np.random.default_rng(0).random((3000, 3))
    s, g = radial_distribution(x, 0.4, 20)
    assert abs(g[5:].mean() - 1) < 0.05


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn(); print('ok', name)
