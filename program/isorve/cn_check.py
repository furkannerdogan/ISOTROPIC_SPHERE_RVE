"""Cn isotropy check for isorve results.

The longitudinal (P-wave) modulus along a unit direction n is
    Cn = (n x n) : C : (n x n) = e^T C e,   e = (n1^2, n2^2, n3^2, 2 n2 n3, 2 n1 n3, 2 n1 n2)
with C the 6x6 Voigt stiffness (order 11, 22, 33, 23, 13, 12, engineering shear).
An isotropic material has the same Cn in every direction. The isotropy parameter is
    delta_C = Cn_max / Cn_min - 1
evaluated over the WHOLE unit sphere of directions (not only the three coordinate planes).

Usage
    python cn_check.py run_folder/results.json            # every 6x6 matrix found in the file
    python cn_check.py matrix.txt                          # one 6x6 matrix, six rows of six numbers
    python cn_check.py results.json --tol 0.005 --plot cn_polar.png

In code
    from cn_check import cn_metrics
    m = cn_metrics(C)        # dict: delta_C, rms, mean, min, max
"""
import argparse
import json
import sys

import numpy as np


def sphere_directions(n_theta=60, n_phi=120):
    """Directions on the unit sphere, midpoint rule in the polar angle (same grid as the primer: 7200 directions)."""
    ph = np.pi * (np.arange(n_theta) + 0.5) / n_theta
    th = 2 * np.pi * np.arange(n_phi) / n_phi
    P, T = np.meshgrid(ph, th, indexing='ij')
    n = np.stack([np.sin(P) * np.cos(T), np.sin(P) * np.sin(T), np.cos(P)], axis=-1).reshape(-1, 3)
    w = np.sin(P).reshape(-1)  # area weights
    return n, w / w.sum()


def voigt_strain(n):
    n = np.atleast_2d(n)
    return np.stack([n[:, 0] ** 2, n[:, 1] ** 2, n[:, 2] ** 2,
                     2 * n[:, 1] * n[:, 2], 2 * n[:, 0] * n[:, 2], 2 * n[:, 0] * n[:, 1]], axis=1)


def cn_values(C, n):
    C = 0.5 * (np.asarray(C, float) + np.asarray(C, float).T)
    e = voigt_strain(n)
    return np.einsum('ni,ij,nj->n', e, C, e)


def cn_metrics(C, n_theta=60, n_phi=120):
    n, w = sphere_directions(n_theta, n_phi)
    v = cn_values(C, n)
    mean = float(np.sum(w * v))
    rms = float(np.sqrt(np.sum(w * (v - mean) ** 2)) / mean)
    # refine the extremes with a local search from the best grid points
    vmin, vmax = float(v.min()), float(v.max())
    for sign, idx in ((1, int(v.argmin())), (-1, int(v.argmax()))):
        x = n[idx].copy()
        step = 0.05
        best = sign * cn_values(C, x)[0]
        for _ in range(200):
            improved = False
            for d in np.vstack([np.eye(3), -np.eye(3)]):
                y = x + step * d
                y /= np.linalg.norm(y)
                val = sign * cn_values(C, y)[0]
                if val < best - 1e-15:
                    x, best, improved = y, val, True
            if not improved:
                step *= 0.5
                if step < 1e-7:
                    break
        if sign == 1:
            vmin = min(vmin, best)
        else:
            vmax = max(vmax, -best)
    return dict(delta_C=vmax / vmin - 1.0, rms=rms, mean=mean, min=vmin, max=vmax)


def plane_cuts(C, n_pts=361):
    a = np.linspace(0, 2 * np.pi, n_pts)
    cuts = {'x1-x2': np.stack([np.cos(a), np.sin(a), 0 * a], 1),
            'x1-x3': np.stack([np.cos(a), 0 * a, np.sin(a)], 1),
            'x2-x3': np.stack([0 * a, np.cos(a), np.sin(a)], 1)}
    return a, {k: cn_values(C, v) for k, v in cuts.items()}


def find_matrices(obj, path=''):
    """Yield (path, 6x6 array) for every 6x6 numeric matrix inside a JSON object."""
    if isinstance(obj, list):
        try:
            A = np.array(obj, float)
            if A.shape == (6, 6):
                yield path or '(root)', A
                return
        except (ValueError, TypeError):
            pass
        for i, x in enumerate(obj):
            yield from find_matrices(x, f'{path}[{i}]')
    elif isinstance(obj, dict):
        for k, x in obj.items():
            yield from find_matrices(x, f'{path}.{k}' if path else str(k))


def load(path):
    if path.endswith('.json'):
        with open(path) as f:
            return list(find_matrices(json.load(f)))
    A = np.loadtxt(path, delimiter=None if not path.endswith('.csv') else ',')
    if A.shape != (6, 6):
        sys.exit(f'{path}: expected a 6x6 matrix, got {A.shape}')
    return [(path, A)]


def verdict(d, tol):
    return 'isotropic (within tolerance)' if d < tol else 'not isotropic'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('file')
    ap.add_argument('--tol', type=float, default=0.005, help='tolerance on delta_C (default 0.005 = 0.5 %%)')
    ap.add_argument('--plot', help='write polar cuts of Cn/mean for the matrices found (PNG)')
    ap.add_argument('--only', help='only matrices whose path contains this text')
    a = ap.parse_args()
    mats = [(p, C) for p, C in load(a.file) if not a.only or a.only in p]
    if not mats:
        sys.exit('no 6x6 matrices found')
    print(f'{"matrix":40s} {"delta_C":>9s} {"RMS":>8s} {"mean Cn":>10s}  verdict (tol {100 * a.tol:.2f} %)')
    for p, C in mats:
        m = cn_metrics(C)
        print(f'{p[:40]:40s} {100 * m["delta_C"]:8.3f}% {100 * m["rms"]:7.3f}% {m["mean"]:10.4f}  {verdict(m["delta_C"], a.tol)}')
    if a.plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, 3, subplot_kw={'projection': 'polar'}, figsize=(14, 5))
        for p, C in mats[:6]:
            mean = cn_metrics(C)['mean']
            ang, cuts = plane_cuts(C)
            for ax, (k, v) in zip(axs, cuts.items()):
                ax.plot(ang, v / mean, lw=2, label=p[:30])
                ax.set_title(f'Cn / mean, {k} plane')
        axs[0].legend(loc='lower left', bbox_to_anchor=(0, -0.35), fontsize=8)
        fig.tight_layout()
        fig.savefig(a.plot, dpi=150)
        print('wrote', a.plot)


if __name__ == '__main__':
    main()
