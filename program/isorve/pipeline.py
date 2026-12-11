"""isorve pipeline: from a target inclusion volume fraction rho to an RVE of
non-overlapping spheres whose homogenized stiffness is isotropic.

  1. Input           rho, radius range, minimum gap, phase properties
  2. Geometry        random non-overlapping spheres, exact rho
  3. Spectral design move centers so the spectral 4th-moment tensor of every
                     |k| band is isotropic (second-order theory, no FEM)
  4. Mesh            voxel mesh, laminate composite voxels on interfaces
  5. FEA             periodic BCs, 6 load cases, incompatible-mode hexahedra -> C
  6. Isotropy        C_n over the whole sphere (delta_C, the reported parameter),
                     d_iso, A^U, grid-cubic / geometric split, polar plots
  7. ML + active     fit the physics-informed surrogate to FEM data, optimize with
     learning        it, verify the candidates with FEM, refit, repeat
  8. Verification    best RVE at several resolutions, mesh bias extrapolated out

Isotropy criterion (--criterion):
  cn    (default) score = RMS over all directions of the geometric part of C_n,
        relative to the mean C_n; the optimizer minimizes the C_n-visible part of
        the surrogate's prediction. Reported: delta_C = C_n,max / C_n,min - 1.
  diso  score = geometric part of the full-tensor anisotropy (all 21 constants).
"""
import json, os, time, math
from dataclasses import dataclass, asdict, field, replace
import numpy as np
from .geometry import random_spheres, min_gap, expected_count
from .spectral import KSpace, G_per_band, I4
from .optimize import optimize_positions
from .mesh import composite_voxels
from .fem import homogenize_incompatible
from .metrics import summary, d_iso, voigt_to_mandel, cn_stats, cn_rel, CN_L, CN_SCALE
from .surrogate import (PhysicsSurrogate, aniso_target, grid_cubic_part, HC_M,
                        mlp_cv, physics_cv)


@dataclass
class Config:
    rho: float = 0.30                 # inclusion volume fraction (the only required input)
    r_min: float = 0.07               # radius range, cube edge = 1
    r_max: float = 0.11
    strict_radii: bool = False        # False: radii rescaled by one factor to hit rho (may leave the range slightly)
                                      # True : every radius stays inside [r_min, r_max]
    gap: float = 0.03                 # minimum matrix ligament between spheres; < 0 means one voxel of the finest mesh
    Ef: float = 72.0; nuf: float = 0.22   # filler (E-glass-like), GPa
    Em: float = 3.0; num: float = 0.35    # matrix (epoxy-like), GPa
    kmax: int = 0                     # spectral cut-off |m| <= kmax; 0 = automatic (12 for the default radii, more for smaller spheres)
    cells_per_radius: float = 0.0     # > 0: choose the mesh from the rule r_min >= cells_per_radius * h (e.g. 2, 3, 4)
                                      # = 0: use N_train and N_verify as given
    n_max: int = 64                   # largest mesh (voxels per edge) the rule may choose; memory grows as N^3
    n_verify_levels: int = 4          # number of verification meshes when cells_per_radius > 0
    N_train: int = 24                 # voxels per edge in the active-learning loop
    N_verify: tuple = (24, 32, 40, 48)
    tol: float = 0.005                # isotropy tolerance on delta_C = Cn_max / Cn_min - 1 for the final verdict
    n_random: int = 16
    n_targeted: int = 16
    n_theory: int = 8
    rounds: int = 4
    per_round: int = 6
    reg_band: float = 0.1             # weight of the per-band theory term during surrogate optimization
    criterion: str = 'cn'             # 'cn': isotropy judged by C_n over all directions; 'diso': full tensor
    target_dgeo: float = 1e-3         # stop (criterion 'diso') when the best geometric anisotropy is below this
    target_cn: float = 2e-4           # stop (criterion 'cn') when the best relative RMS of geometric C_n is below this
    seed: int = 0
    out: str = 'isorve_out'


def _even(n):
    n = int(round(n)); return n + (n % 2)


def resolve(cfg: Config):
    """Turn the user inputs into concrete run settings and a preflight report.

    Returns (resolved Config, dict with sphere count, resolution, warnings)."""
    c = replace(cfg)
    warn = []
    if not (0 < c.rho < 0.65):
        raise ValueError('rho must be between 0 and about 0.6 for non-overlapping spheres')
    if not (0 < c.r_min <= c.r_max < 0.5):
        raise ValueError('need 0 < r_min <= r_max < 0.5 (cube edge = 1)')
    r_mean = 0.5 * (c.r_min + c.r_max)
    if c.kmax <= 0:                                   # same k * r range as the default (12 * 0.09)
        c.kmax = int(max(12, round(1.08 / r_mean)))
    if c.cells_per_radius > 0:
        # the rule applies to the finest (reported) mesh; training runs on a coarser mesh whose
        # grid bias the surrogate learns and removes (see README)
        Nf = max(24, _even(math.ceil(c.cells_per_radius / c.r_min)))
        if Nf > _even(c.n_max):
            warn.append(f'the rule r_min >= {c.cells_per_radius} h needs N = {Nf}, more than n_max = {c.n_max}; '
                        f'using N = {_even(c.n_max)} (r_min / h = {c.r_min * _even(c.n_max):.2f})')
            Nf = _even(c.n_max)
        N0 = min(Nf, max(24, _even(Nf / 2)))
        lv = max(2, c.n_verify_levels)
        c.N_train = N0
        c.N_verify = tuple(sorted({_even(N0 + (Nf - N0) * t / (lv - 1)) for t in range(lv)}))
    if c.gap < 0:                                             # one voxel of the finest mesh
        c.gap = 1.0 / max(c.N_verify)
    h_tr, h_fine = 1.0 / c.N_train, 1.0 / max(c.N_verify)
    n_sph = expected_count(c.rho, c.r_min, c.r_max)
    contrast = max(c.Ef / c.Em, c.Em / c.Ef)
    if c.r_min / h_fine < 2:
        warn.append(f'finest mesh: smallest radius is only {c.r_min / h_fine:.2f} voxels; '
                    'set --cells-per-radius 2 (or 3, 4) or larger --n-verify')
    if c.gap / h_fine < 1 - 1e-9:
        warn.append(f'gap = {c.gap:.4f} is thinner than one voxel of the finest mesh ({h_fine:.4f}); '
                    'the thinnest matrix ligaments are under-resolved')
    if c.rho > 0.45:
        warn.append('rho > 0.45: sphere generation may fail for this gap; lower the gap if it does')
    if contrast > 50:
        warn.append(f'phase contrast {contrast:.0f}: the second-order theory behind the C_n argument is less reliable; '
                    'check d_iso as well (--criterion diso)')
    if min(c.Ef, c.Em) <= 0:
        raise ValueError('phase moduli must be positive; model voids with a very soft filler, e.g. Ef = 1e-3 * Em')
    mem = 1.7e-5 * max(c.N_verify) ** 3                       # measured: about 4.5 GB at N = 64
    t_fem = lambda N: 41.0 * (N / 48) ** 3.6                    # measured on 2 cores: 41 s at N = 48
    n_train_runs = c.n_random + c.n_targeted + c.n_theory + c.rounds * c.per_round
    t_total = n_train_runs * t_fem(c.N_train) + 2 * sum(t_fem(N) for N in c.N_verify)
    # spectral position optimizations, measured on 2 cores: about 27 s (800 iterations) for 94 spheres and
    # kmax = 12, about 120 s for 153 spheres and kmax = 14; cost ~ (n * kmax^3)^1.6
    t_opt = ((c.n_theory + c.rounds * c.per_round) * 27 + c.n_targeted * 9) * ((n_sph / 94) * (c.kmax / 12) ** 3) ** 1.6
    pre = dict(n_spheres=n_sph, r_mean=r_mean, kmax=c.kmax, N_train=c.N_train, N_verify=list(c.N_verify),
               h_train=h_tr, rmin_over_h_train=c.r_min / h_tr, rmin_over_h_finest=c.r_min / h_fine,
               gap=c.gap, gap_over_h_finest=c.gap / h_fine, contrast=contrast, mem_GB_finest=mem,
               fem_runs=n_train_runs + 2 * len(c.N_verify), est_minutes=t_total / 60, est_opt_minutes=t_opt / 60,
               warnings=warn)
    return c, pre


def preflight_text(pre):
    lines = [f"spheres per RVE      ~{pre['n_spheres']}  (mean radius {pre['r_mean']:.3f})",
             f"training mesh        N = {pre['N_train']}  (h = {pre['h_train']:.4f}, r_min / h = {pre['rmin_over_h_train']:.2f})",
             f"verification meshes  N = {pre['N_verify']}  (finest r_min / h = {pre['rmin_over_h_finest']:.2f}, "
             f"roughly {pre['mem_GB_finest']:.1f} GB at the finest)",
             f"minimum gap          {pre['gap']:.4f}  ({pre['gap_over_h_finest']:.2f} voxels of the finest mesh)",
             f"spectral cut-off     kmax = {pre['kmax']}",
             f"phase contrast       {pre['contrast']:.1f}",
             f"FEM solves           about {pre['fem_runs']}",
             f"rough run time       {pre['est_minutes'] + pre['est_opt_minutes']:.0f} min on 2 cores "
             f"({pre['est_minutes']:.0f} FEM + {pre['est_opt_minutes']:.0f} position optimization)"]
    lines += ['WARNING: ' + w for w in pre['warnings']]
    return '\n'.join(lines)


class Run:
    def __init__(self, cfg: Config):
        if cfg.criterion not in ('cn', 'diso'):
            raise ValueError("criterion must be 'cn' or 'diso'")
        cfg, self.pre = resolve(cfg)
        self.cfg = cfg
        self.mat = (cfg.Ef, cfg.nuf, cfg.Em, cfg.num)
        edges = tuple(e * cfg.kmax / 12 for e in (0, 1.5, 2.5, 3.5, 5.0, 7.0, 9.5, 12.5))
        self.ks = KSpace(cfg.kmax, edges=edges)
        self.Gband = G_per_band(self.ks, cfg.rho)
        self.data = []
        os.makedirs(cfg.out, exist_ok=True)
        self.log_f = open(os.path.join(cfg.out, 'log.txt'), 'a')
        self.t0 = time.time()

    def log(self, *a):
        msg = f'[{time.time() - self.t0:7.1f}s] ' + ' '.join(str(v) for v in a)
        print(msg, flush=True); self.log_f.write(msg + '\n'); self.log_f.flush()

    # ---------------- FEM ----------------
    def fem(self, x, r, N):
        Cel, _ = composite_voxels(x, r, N, *self.mat)
        return homogenize_incompatible(Cel)

    def add(self, x, r, kind):
        C = self.fem(x, r, self.cfg.N_train)
        rec = dict(kind=kind, x=x, r=r, C=C, Y=aniso_target(C),
                   D4=self.ks.band_features(x, r, self.cfg.rho), d_iso=d_iso(C),
                   delta_C=cn_stats(C)['delta_C'], cn_rel=cn_rel(C))
        self.data.append(rec)
        return rec

    def d_geo(self, rec):
        """FEM anisotropy with the learned grid bias removed."""
        return float(np.linalg.norm(rec['Y'] - self.sur.bias() * HC_M))

    def cn_geo(self, rec):
        """RMS over all directions of the C_n deviation of the geometric part (grid bias removed),
        relative to the mean C_n."""
        g = (rec['Y'] - self.sur.bias() * HC_M).ravel()
        return float(np.linalg.norm(CN_L @ g) * CN_SCALE / rec['cn_rel'])

    def score(self, rec):
        """Isotropy score used for ranking and stopping (lower = more isotropic)."""
        return self.cn_geo(rec) if self.cfg.criterion == 'cn' else self.d_geo(rec)

    # ---------------- stages ----------------
    def initial_data(self):
        c, rng = self.cfg, np.random.default_rng(self.cfg.seed)
        s = c.seed * 1000
        for i in range(c.n_random):
            x, r = random_spheres(c.rho, c.r_min, c.r_max, c.gap, strict=c.strict_radii, seed=s + i)
            self.add(x, r, 'random')
        self.log(f'random: {c.n_random} RVEs, mean d_iso {np.mean([d["d_iso"] for d in self.data]):.4f}')
        for i in range(c.n_targeted):
            x, r = random_spheres(c.rho, c.r_min, c.r_max, c.gap, strict=c.strict_radii, seed=s + 100 + i)
            xi = rng.normal(size=3); xi /= np.linalg.norm(xi)
            t = (np.einsum('i,j,k,l->ijkl', xi, xi, xi, xi) - I4 / 15).ravel()
            amp = rng.uniform(0.01, 0.06) * rng.choice([-1, 1])
            target = np.tile(amp * t, self.ks.nb)
            x, _ = optimize_positions(x, r, self.ks, self.Gband, c.gap, maxiter=250, target=target)
            self.add(x, r, 'targeted')
        self.log(f'targeted anisotropic: {c.n_targeted} RVEs')
        for i in range(c.n_theory):
            x, r = random_spheres(c.rho, c.r_min, c.r_max, c.gap, strict=c.strict_radii, seed=s + 200 + i)
            x, _ = optimize_positions(x, r, self.ks, self.Gband, c.gap, maxiter=800)
            self.add(x, r, 'theory')
        self.log(f'theory-optimized: {c.n_theory} RVEs')

    def fit(self):
        self.sur = PhysicsSurrogate(self.ks, self.cfg.rho, self.mat).fit(
            [d['D4'] for d in self.data], [d['Y'] for d in self.data])
        return self.sur

    def active_learning(self):
        c = self.cfg
        self.history = []
        for rd in range(c.rounds):
            self.fit()
            Gs = self.sur.G_matrix()
            if c.criterion == 'cn':              # keep only what C_n can see
                Gs = Gs @ CN_L.T
            G = np.hstack([Gs, np.sqrt(c.reg_band) * self.Gband])
            ranked = sorted(self.data, key=self.score)
            starts = [(d['x'], d['r']) for d in ranked[:c.per_round // 2]]
            for i in range(c.per_round - len(starts)):
                starts.append(random_spheres(c.rho, c.r_min, c.r_max, c.gap, strict=c.strict_radii, seed=c.seed * 1000 + 500 + rd * 50 + i))
            for x0, r in starts:
                x, _ = optimize_positions(x0, r, self.ks, G, c.gap, maxiter=800)
                rec = self.add(x, r, f'AL{rd + 1}')
            self.fit()
            best = min(self.data, key=self.score)
            self.history.append(dict(round=rd + 1, best_score=self.score(best), best_dgeo=self.d_geo(best),
                                     best_cn_geo=self.cn_geo(best), best_delta_C=best['delta_C'], n=len(self.data)))
            self.log(f'round {rd + 1}: best {self.score_name()} {self.score(best):.5f} '
                     f'(delta_C at N={c.N_train}: {best["delta_C"]:.5f}), data {len(self.data)}')
            target = c.target_cn if c.criterion == 'cn' else c.target_dgeo
            if self.score(best) < target:
                break
        return min(self.data, key=self.score)

    def score_name(self):
        return 'geometric C_n RMS' if self.cfg.criterion == 'cn' else 'geometric anisotropy'

    def cross_validate(self):
        D4 = [d['D4'] for d in self.data]; Y = [d['Y'] for d in self.data]
        fac = lambda: PhysicsSurrogate(self.ks, self.cfg.rho, self.mat)
        P1 = physics_cv(fac, D4, Y); P2 = mlp_cv(D4, Y)
        def r2(P):
            Yt = np.stack(Y).reshape(len(Y), -1); Pp = P.reshape(len(Y), -1)
            return float(1 - np.sum((Yt - Pp) ** 2) / np.sum((Yt - Yt.mean(0)) ** 2))
        if P2 is None:
            self.cv = dict(physics_R2=r2(P1), mlp_R2=None, physics_pred=P1, mlp_pred=np.full_like(P1, np.nan))
            self.log(f'cross-validated R^2 of the anisotropic part: physics-informed {r2(P1):.3f} '
                     '(MLP baseline skipped: scikit-learn not available)')
        else:
            self.cv = dict(physics_R2=r2(P1), mlp_R2=r2(P2), physics_pred=P1, mlp_pred=P2)
            self.log(f'cross-validated R^2 of the anisotropic part: physics-informed {r2(P1):.3f}, MLP {r2(P2):.3f}')
        return self.cv

    def verify(self, rec, label):
        out = {}
        for N in self.cfg.N_verify:
            C = self.fem(rec['x'], rec['r'], N)
            Y = aniso_target(C)
            c_grid = grid_cubic_part(Y)
            out[N] = dict(C=C, c_grid=c_grid, noncubic=float(np.linalg.norm(Y - c_grid * HC_M)), **summary(C))
            self.log(f'verify {label} N={N}: delta_C={out[N]["delta_C"]:.5f} d_iso={out[N]["d_iso"]:.5f} '
                     f'grid-cubic={c_grid:+.5f} non-cubic={out[N]["noncubic"]:.5f}')
        Ns = sorted(out); h = 1.0 / np.array(Ns)
        # extrapolate C to h -> 0 linearly from the two finest meshes
        C1, C2 = out[Ns[-2]]['C'], out[Ns[-1]]['C']; h1, h2 = h[-2], h[-1]
        Cinf = C2 + (C2 - C1) * h2 / (h1 - h2)
        cg = np.array([out[N]['c_grid'] for N in Ns])
        out['extrapolated'] = dict(C=Cinf, c_grid_fit=np.polyfit(h[-2:], cg[-2:], 1).tolist(), **summary(Cinf))
        ex = out['extrapolated']
        ex['isotropic'] = bool(ex['delta_C'] < self.cfg.tol)
        self.log(f'verify {label} extrapolated h->0: delta_C={ex["delta_C"]:.5f} (C_n RMS {ex["Cn_rms"]:.5f}) '
                 f'd_iso={ex["d_iso"]:.5f} A_U={ex["A_U"]:.2e} -> '
                 f'{"isotropic" if ex["isotropic"] else "NOT isotropic"} at tol {self.cfg.tol:.4f}')
        return out

    # ---------------- run all ----------------
    def run(self):
        c = self.cfg
        self.log('config', json.dumps(asdict(c)))
        self.log('preflight\n' + preflight_text(self.pre))
        self.initial_data(); self.fit()
        self.log(f'surrogate fitted, grid bias at N={c.N_train}: {self.sur.bias():+.5f}; criterion: {c.criterion}')
        best = self.active_learning()
        self.cross_validate()
        base = min([d for d in self.data if d['kind'] == 'random'], key=lambda d: abs(d['d_iso'] - np.median([e['d_iso'] for e in self.data if e['kind'] == 'random'])))
        self.ver_best = self.verify(best, 'best')
        self.ver_base = self.verify(base, 'random (median)')
        self.best, self.base = best, base
        self.save()
        return self

    def save(self):
        c = self.cfg; o = c.out
        def ser(v):
            if isinstance(v, np.ndarray): return v.tolist()
            if isinstance(v, dict): return {str(k): ser(w) for k, w in v.items()}
            if isinstance(v, (list, tuple)): return [ser(w) for w in v]
            if isinstance(v, (np.floating, np.integer)): return v.item()
            return v
        np.savetxt(os.path.join(o, 'isotropic_rve_spheres.csv'), np.c_[self.best['x'], self.best['r']],
                   delimiter=',', header='x,y,z,radius (cube edge = 1)', comments='')
        np.savetxt(os.path.join(o, 'random_rve_spheres.csv'), np.c_[self.base['x'], self.base['r']],
                   delimiter=',', header='x,y,z,radius (cube edge = 1)', comments='')
        res = dict(config=asdict(c), preflight=self.pre, surrogate_theta=self.sur.theta, grid_bias=self.sur.bias(),
                   history=self.history, cv=dict(physics_R2=self.cv['physics_R2'], mlp_R2=self.cv['mlp_R2']),
                   best=dict(kind=self.best['kind'], score=self.score(self.best), d_geo=self.d_geo(self.best),
                             cn_geo=self.cn_geo(self.best), verify=self.ver_best),
                   random=dict(score=self.score(self.base), d_geo=self.d_geo(self.base),
                               cn_geo=self.cn_geo(self.base), verify=self.ver_base),
                   data=[dict(kind=d['kind'], score=self.score(d), d_iso=d['d_iso'], d_geo=self.d_geo(d),
                              cn_geo=self.cn_geo(d), delta_C=d['delta_C'], C=d['C']) for d in self.data])
        json.dump(ser(res), open(os.path.join(o, 'results.json'), 'w'), indent=1)
        np.savez(os.path.join(o, 'dataset.npz'), D4=np.stack([d['D4'] for d in self.data]),
                 Y=np.stack([d['Y'] for d in self.data]), C=np.stack([d['C'] for d in self.data]),
                 kind=np.array([d['kind'] for d in self.data]),
                 cv_phys=self.cv['physics_pred'], cv_mlp=self.cv['mlp_pred'])
        self.log('saved to', o)
