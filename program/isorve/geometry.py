"""Random non-overlapping spheres in the periodic unit cube [0, 1)^3.

The volume fraction is hit exactly: radii are drawn from [r_min, r_max] and then
scaled by one common factor so that sum(4/3 pi r^3) = rho. Because spheres never
overlap, that sum *is* the inclusion volume fraction.
"""
import numpy as np
from scipy.optimize import minimize


def min_image(d):
    return d - np.round(d)


def expected_count(rho, r_min, r_max):
    """Expected number of spheres for radii drawn uniformly from [r_min, r_max] (exact mean of r^3)."""
    m3 = (r_max ** 4 - r_min ** 4) / (4 * (r_max - r_min)) if r_max > r_min else r_min ** 3
    return max(1, int(round(rho / (4 / 3 * np.pi * m3))))


def draw_radii(rho, r_min, r_max, rng, strict=False, tries=5000):
    """Radii drawn uniformly from [r_min, r_max], then scaled by one common factor so that the
    total sphere volume is exactly rho.

    strict=False: the common factor may push a few radii slightly outside [r_min, r_max].
    strict=True : redraw (and vary the sphere count by a few) until every scaled radius lies
                  inside [r_min, r_max]; raises ValueError if that is impossible."""
    if not strict:                      # original v2 behaviour (same random numbers, same RVEs)
        vol_mean = 4 / 3 * np.pi * np.mean(rng.uniform(r_min, r_max, 4000) ** 3)
        r = rng.uniform(r_min, r_max, max(1, int(round(rho / vol_mean))))
        r *= (rho / (4 / 3 * np.pi * np.sum(r ** 3))) ** (1 / 3)
        return np.sort(r)[::-1]
    n0 = expected_count(rho, r_min, r_max)
    for t in range(tries):
        n = max(1, n0 + int(rng.integers(-2, 3)))
        r = rng.uniform(r_min, r_max, n)
        r *= (rho / (4 / 3 * np.pi * np.sum(r ** 3))) ** (1 / 3)
        if r.min() >= r_min * (1 - 1e-12) and r.max() <= r_max * (1 + 1e-12):
            return np.sort(r)[::-1]
    raise ValueError(f'could not draw radii inside [{r_min}, {r_max}] that give rho = {rho} exactly; '
                     'widen the radius range or drop --strict-radii')


def overlap_penalty(x, r, gap):
    """sum over pairs of max(0, r_i + r_j + gap - d_ij)^2 and its gradient wrt x."""
    n = len(r)
    i, j = np.triu_indices(n, 1)
    d = min_image(x[i] - x[j])
    dist = np.linalg.norm(d, axis=1) + 1e-12
    viol = r[i] + r[j] + gap - dist
    m = viol > 0
    P = np.sum(viol[m] ** 2)
    g = np.zeros_like(x)
    if m.any():
        coef = (-2 * viol[m] / dist[m])[:, None] * d[m]       # dP/dx_i
        np.add.at(g, i[m], coef)
        np.add.at(g, j[m], -coef)
    return P, g


def min_gap(x, r):
    i, j = np.triu_indices(len(r), 1)
    dist = np.linalg.norm(min_image(x[i] - x[j]), axis=1)
    return float(np.min(dist - r[i] - r[j])) if len(r) > 1 else 1.0


def relax(x, r, gap, iters=4000):
    """Remove overlaps by minimizing the overlap penalty alone."""
    f = lambda v: overlap_penalty(v.reshape(-1, 3), r, gap)
    for _ in range(5):
        res = minimize(lambda v: (lambda P, g: (P, g.ravel()))(*f(v)), x.ravel(), jac=True,
                       method='L-BFGS-B', options=dict(maxiter=iters, ftol=1e-30, gtol=1e-14))
        x = res.x.reshape(-1, 3) % 1.0
        if min_gap(x, r) >= gap - 1e-9:
            break
    return x


def random_spheres(rho, r_min, r_max, gap, seed=0, max_tries=20000, strict=False):
    """Random sequential addition (largest first); spheres that do not fit are
    placed at random and the overlaps are relaxed away.
    Raises RuntimeError if the minimum gap cannot be reached (volume fraction too
    high for this gap and radius range)."""
    rng = np.random.default_rng(seed)
    r = draw_radii(rho, r_min, r_max, rng, strict=strict)
    x = np.zeros((len(r), 3)); placed = 0; pending = []
    for k, rk in enumerate(r):
        ok = False
        for _ in range(max_tries // len(r) + 50):
            c = rng.random(3)
            if placed == 0 or np.all(np.linalg.norm(min_image(x[:placed] - c), axis=1) >= r[:placed] + rk + gap):
                ok = True; break
        x[placed] = c if ok else rng.random(3)
        if not ok:
            pending.append(placed)
        placed += 1
    if pending or min_gap(x, r) < gap:
        x = relax(x, r, gap)
        if min_gap(x, r) < gap - 1e-6:
            raise RuntimeError(f'spheres could not be separated by gap {gap:.4f} at rho = {rho} '
                               f'(smallest gap reached {min_gap(x, r):.4f}); lower the gap or rho')
    return x, r


def radial_distribution(x, r_max=0.5, nbins=50):
    """Radial distribution function g(s) of the sphere centres in the periodic unit cube
    (Segurado & Llorca 2002, Eq. 7): number of centres found at distance s from a centre,
    divided by the number expected for a uniform distribution. g -> 1 at large s for a
    random arrangement; lasting peaks and gaps indicate a lattice."""
    n = len(x)
    i, j = np.triu_indices(n, 1)
    d = np.linalg.norm(min_image(x[i] - x[j]), axis=1)
    edges = np.linspace(0, r_max, nbins + 1)
    cnt, _ = np.histogram(d, edges)
    shell = 4 / 3 * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    g = 2 * cnt / (n * (n - 1) * shell)          # unit volume, n(n-1)/2 pairs
    return 0.5 * (edges[1:] + edges[:-1]), g
