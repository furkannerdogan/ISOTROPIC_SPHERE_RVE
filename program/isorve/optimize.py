"""Move sphere centers (radii fixed, so rho is unchanged) to minimize a spectral
isotropy objective J = |sum_k P(k) G[k]|^2 while keeping a minimum gap."""
import numpy as np
from scipy.optimize import minimize
from .geometry import overlap_penalty, relax, min_gap


def optimize_positions(x0, r, ks, G, gap, maxiter=400, mu=1e4, verbose=False, target=None):
    J0 = ks.objective(x0, r, G, target)[0] + 1e-30
    rbar2 = np.mean(r) ** 2
    hist = []

    def f(v):
        x = v.reshape(-1, 3)
        J, gJ, _ = ks.objective(x, r, G, target)
        P, gP = overlap_penalty(x, r, gap)
        hist.append(J / J0)
        return J / J0 + mu * P / rbar2, (gJ / J0 + mu * gP / rbar2).ravel()

    x = x0.copy()
    for stage in range(3):                      # tighten the penalty if overlaps remain
        res = minimize(f, x.ravel(), jac=True, method='L-BFGS-B',
                       options=dict(maxiter=maxiter, maxcor=30, ftol=1e-14, gtol=1e-12))
        x = res.x.reshape(-1, 3) % 1.0
        if min_gap(x, r) >= gap - 1e-4:
            break
        mu *= 10
    x = relax(x, r, gap)                        # remove residual overlaps exactly
    if verbose:
        print(f'J/J0 = {ks.objective(x, r, G, target)[0] / J0:.3e}, min gap = {min_gap(x, r):.4f}, evals = {len(hist)}')
    return x, ks.objective(x, r, G, target)[0] / J0
