"""Figures written to the output folder after a run."""
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
from .metrics import young_dir, longitudinal_dir
from .geometry import radial_distribution

INK, MUTED, A1, A2, GRID = '#1d2433', '#5b6475', '#2445a8', '#c2410c', '#e3e7ef'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'text.color': INK,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.grid': True, 'grid.color': GRID,
                     'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 160, 'legend.frameon': False})


def plane_dirs(plane, n=361):
    t = np.linspace(0, 2 * np.pi, n)
    c, s, z = np.cos(t), np.sin(t), 0 * t
    return t, {'x-y': np.stack([c, s, z], 1), 'x-z': np.stack([c, z, s], 1), 'y-z': np.stack([z, c, s], 1)}[plane]


def polar_compare(C_rand, C_best, path, labels=('random RVE', 'optimized RVE')):
    fig, axs = plt.subplots(2, 3, subplot_kw=dict(projection='polar'), figsize=(10, 6.6))
    for j, plane in enumerate(['x-y', 'x-z', 'y-z']):
        t, n = plane_dirs(plane)
        for i, (fn, name) in enumerate([(young_dir, 'E(n)'), (longitudinal_dir, 'C_n')]):
            ax = axs[i, j]; vals = []
            for C, col, lab in ((C_rand, A2, labels[0]), (C_best, A1, labels[1])):
                v = fn(np.asarray(C), n); v = v / v.mean(); vals.append(v); ax.plot(t, v, color=col, lw=1.8, label=lab)
            lo, hi = min(v.min() for v in vals), max(v.max() for v in vals); span = max(hi - lo, 0.02)
            ax.set_ylim(max(0, lo - 0.4 * span), hi + 0.15 * span); ax.tick_params(axis='y', labelsize=7); ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
            ax.set_title(f'{name} / mean, {plane} plane', fontsize=10, pad=12)
    axs[0, 0].legend(loc='upper left', bbox_to_anchor=(-0.35, 1.25), fontsize=9)
    fig.text(0.5, 0.01, 'Each modulus divided by its mean; the radial axis starts near the minimum to make deviations of a few percent visible. A circle means isotropic in that plane.',
             ha='center', fontsize=8, color=MUTED)
    fig.tight_layout(rect=[0, 0.03, 1, 1]); fig.savefig(path); plt.close(fig)


def history(res, path):
    data = res['data']; kinds = [d['kind'] for d in data]
    crit = res['config'].get('criterion', 'diso')
    dg = np.array([d.get('score', d['d_geo']) for d in data])
    cols = {'random': A2, 'targeted': '#8a5cf6', 'theory': '#0f766e'}
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for i, (k, v) in enumerate(zip(kinds, dg)):
        ax.semilogy(i, v, 'o', ms=5, color=cols.get(k, A1))
    ax.semilogy(np.minimum.accumulate(dg), color=INK, lw=1.2, label='best so far')
    for k, c in list(cols.items()) + [('active learning', A1)]:
        ax.plot([], [], 'o', color=c, label=k)
    ax.set_xlabel('FEM evaluation')
    ax.set_ylabel('geometric C_n RMS / mean C_n' if crit == 'cn' else 'geometric anisotropy d_geo'); ax.legend(ncol=5, fontsize=8, loc='upper right')
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def parity(ds, path, r2):
    Y = ds['Y'].reshape(len(ds['Y']), -1)
    keys = [k for k in ('cv_phys', 'cv_mlp') if r2.get(k) is not None]
    fig, axs = plt.subplots(1, len(keys), figsize=(4 * len(keys), 3.8), sharex=True, sharey=True, squeeze=False)
    axs = axs[0]
    names = {'cv_phys': 'physics-informed', 'cv_mlp': 'MLP (rotation-augmented)'}
    for ax, key, name in zip(axs, keys, [names[k] for k in keys]):
        P = ds[key].reshape(len(Y), -1)
        ax.plot(Y.ravel(), P.ravel(), '.', ms=3, color=A1 if key == 'cv_phys' else A2, alpha=0.6)
        lim = np.abs(Y).max() * 1.05; ax.plot([-lim, lim], [-lim, lim], color=MUTED, lw=0.8)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
        ax.set_title(f'{name}: R² = {r2[key]:.3f}', fontsize=10); ax.set_xlabel('FEM, anisotropic part (Mandel entries)')
    axs[0].set_ylabel('predicted (5-fold cross-validation)')
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def convergence(res, path):
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for key, col, lab in (('random', A2, 'random RVE'), ('best', A1, 'optimized RVE')):
        v = res[key]['verify']; Ns = sorted(int(k) for k in v if k != 'extrapolated')
        h = 1 / np.array(Ns)
        ax.plot(h, [v[str(N)]['c_grid'] for N in Ns], 'o-', color=col, label=f'{lab}: grid-cubic part')
        ax.plot(h, [v[str(N)]['noncubic'] for N in Ns], 's--', color=col, label=f'{lab}: geometric part')
    ax.axhline(0, color=MUTED, lw=0.8); ax.set_xlim(0, None)
    ax.set_xlabel('element size h (cube edge = 1)'); ax.set_ylabel('anisotropy (relative to ||C||)')
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(path); plt.close(fig)


def render_rve(x, r, path, title):
    fig = plt.figure(figsize=(4.2, 4.2)); ax = fig.add_subplot(projection='3d')
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 18), np.linspace(0, np.pi, 10))
    for (cx, cy, cz), rr in zip(x, r):
        for sx in (-1, 0, 1):
            for sy in (-1, 0, 1):
                for sz in (-1, 0, 1):
                    c = np.array([cx + sx, cy + sy, cz + sz])
                    if np.all(c + rr > 0) and np.all(c - rr < 1):
                        ax.plot_surface(c[0] + rr * np.cos(u) * np.sin(v), c[1] + rr * np.sin(u) * np.sin(v),
                                        c[2] + rr * np.cos(v), color=A1, linewidth=0, alpha=0.9, shade=True)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_zlim(0, 1); ax.set_box_aspect((1, 1, 1))
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([]); ax.set_title(title, fontsize=10)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def rdf(spheres, path):
    """g(s) of the sphere centres (Segurado & Llorca 2002): designed vs random RVE."""
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for (lab, a), col in zip(spheres.items(), (A2, A1)):
        s, g = radial_distribution(a[:, :3], 0.5, 40)
        ax.plot(s / (2 * a[:, 3].mean()), g, color=col, lw=1.6, label=lab)
    ax.axhline(1, color=MUTED, lw=0.8)
    ax.set_xlabel('centre distance / mean sphere diameter'); ax.set_ylabel('g (1 = uniform)')
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(path); plt.close(fig)


def make_all(out):
    res = json.load(open(os.path.join(out, 'results.json')))
    ds = np.load(os.path.join(out, 'dataset.npz'))
    polar_compare(res['random']['verify']['extrapolated']['C'], res['best']['verify']['extrapolated']['C'],
                  os.path.join(out, 'polar_E_Cn.png'))
    history(res, os.path.join(out, 'active_learning.png'))
    parity(ds, os.path.join(out, 'surrogate_parity.png'), {'cv_phys': res['cv']['physics_R2'], 'cv_mlp': res['cv']['mlp_R2']})
    convergence(res, os.path.join(out, 'mesh_convergence.png'))
    sph = {}
    for name in ('random_rve', 'isotropic_rve'):
        a = np.loadtxt(os.path.join(out, f'{name}_spheres.csv'), delimiter=',', skiprows=1)
        sph[name.replace('_', ' ')] = a
        render_rve(a[:, :3], a[:, 3], os.path.join(out, f'{name}.png'), name.replace('_', ' '))
    rdf(sph, os.path.join(out, 'radial_distribution.png'))
