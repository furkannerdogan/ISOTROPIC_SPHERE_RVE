"""Builds the static explorer page into docs/ (GitHub Pages: deploy from /docs).

usage: python build.py [RUNS_FOLDER]
  RUNS_FOLDER  folder with one sub-folder per isorve run (default: runs/). A run folder counts when it holds
               results.json and the two sphere files; a folder with only log.txt is listed as not computed.

Only the standard library. Copies src/ to docs/ and writes docs/data/: site.json (summary of every run, for the
page), runs/<run>.json (everything one run view needs) and the CSV downloads. Local paths and host names are
not copied into the output.
"""
import csv, json, math, os, re, shutil, sys

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'runs'))
SRC, OUT = os.path.join(HERE, 'src'), os.path.join(HERE, 'docs')
VKEYS = ['delta_C', 'd_iso', 'A_U', 'c_grid', 'noncubic', 'K_iso', 'G_iso', 'E_min', 'E_max', 'E_spread',
         'Cn_mean', 'Cn_min', 'Cn_max', 'Cn_rms']
CFG = ['rho', 'r_min', 'r_max', 'strict_radii', 'gap', 'Ef', 'nuf', 'Em', 'num', 'kmax', 'N_train', 'N_verify', 'tol',
       'n_random', 'n_targeted', 'n_theory', 'rounds', 'per_round', 'criterion', 'seed']
DEFAULTS = dict(tol=0.005, strict_radii=False)
VOIGT = ['11', '22', '33', '23', '13', '12']


def r(v, n=8):
    """v rounded to n significant digits (keeps the files small, far beyond plotting accuracy)."""
    if v is None or isinstance(v, bool) or not isinstance(v, (int, float)) or v == 0 or not math.isfinite(v):
        return v
    return round(v, n - 1 - int(math.floor(math.log10(abs(v)))))


def rr(o, n=8):
    if isinstance(o, dict):
        return {k: rr(v, n) for k, v in o.items()}
    if isinstance(o, list):
        return [rr(v, n) for v in o]
    return r(o, n)


def spheres(path):
    with open(path) as fh:
        rows = list(csv.reader(fh))[1:]
    return [[round(float(v), 6) for v in row[:4]] for row in rows if row]


def runtime(log):
    """seconds of the last time stamp in log.txt, None if there is none."""
    last = None
    for line in open(log, encoding='utf-8', errors='replace'):
        m = re.match(r'\[\s*([\d.]+)s\]', line)
        if m:
            last = float(m.group(1))
    return last


def failure(log):
    """the error line of a run that stopped, if the log has one."""
    for line in open(log, encoding='utf-8', errors='replace'):
        if 'Error' in line or 'could not' in line:
            return line.strip()
    return None


def verify(v):
    out = {}
    for mesh, d in v.items():
        key = 'h0' if mesh == 'extrapolated' else mesh
        out[key] = {k: d[k] for k in VKEYS if k in d}
        out[key]['C'] = d['C']
    return out


def case(folder):
    res = json.load(open(os.path.join(folder, 'results.json')))
    cfg = {k: res['config'][k] for k in CFG if k in res['config']}
    for k, v in DEFAULTS.items():            # runs of program version 2 did not record these; these are its values
        cfg.setdefault(k, v)
    rs = spheres(os.path.join(folder, 'random_rve_spheres.csv'))
    ds = spheres(os.path.join(folder, 'isotropic_rve_spheres.csv'))
    log = os.path.join(folder, 'log.txt')
    run = dict(id=os.path.basename(folder), rho=cfg['rho'], config=cfg, n_spheres=len(ds), n_spheres_random=len(rs),
               runtime_s=runtime(log) if os.path.exists(log) else None,
               mlp_baseline=res['cv'].get('mlp_R2') is not None, cv=res['cv'], history=res['history'],
               grid_bias=res.get('grid_bias'),
               samples=[[d['kind'], d['delta_C'], d.get('cn_geo')] for d in res['data']],
               random=dict(verify=verify(res['random']['verify']), spheres=rs),
               designed=dict(kind=res['best'].get('kind'), verify=verify(res['best']['verify']), spheres=ds))
    return rr(run)


def summary(c):
    a, b = c['random']['verify']['h0'], c['designed']['verify']['h0']
    return dict(id=c['id'], rho=c['rho'], n_spheres=c['n_spheres'], runtime_s=c['runtime_s'], tol=c['config']['tol'],
                mlp_baseline=c['mlp_baseline'], physics_R2=c['cv']['physics_R2'],
                random={k: a.get(k) for k in ('delta_C', 'Cn_rms', 'd_iso', 'A_U', 'E_spread', 'K_iso', 'G_iso')},
                designed={k: b.get(k) for k in ('delta_C', 'Cn_rms', 'd_iso', 'A_U', 'E_spread', 'K_iso', 'G_iso')})


def main():
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    shutil.copytree(SRC, OUT)
    open(os.path.join(OUT, '.nojekyll'), 'w').close()
    data = os.path.join(OUT, 'data')
    os.makedirs(os.path.join(data, 'runs'))
    cases, missing = [], []
    for name in sorted(os.listdir(RUNS)):
        folder = os.path.join(RUNS, name)
        if not os.path.isdir(folder):
            continue
        if os.path.exists(os.path.join(folder, 'results.json')):
            c = case(folder)
            cases.append(c)
            with open(os.path.join(data, 'runs', c['id'] + '.json'), 'w') as fh:
                json.dump(c, fh, separators=(',', ':'))
            for which, fn in (('random', 'random_rve_spheres.csv'), ('designed', 'isotropic_rve_spheres.csv')):
                shutil.copy(os.path.join(folder, fn), os.path.join(data, 'runs', f'{c["id"]}_{which}_spheres.csv'))
        elif os.path.exists(os.path.join(folder, 'log.txt')):
            m = re.search(r'rho_([\d.]+)', name)
            missing.append(dict(id=name, rho=float(m.group(1)) if m else None, reason=failure(os.path.join(folder, 'log.txt'))))
    cases.sort(key=lambda c: c['rho'])
    common = {k: cases[0]['config'][k] for k in ('r_min', 'r_max', 'gap', 'Ef', 'nuf', 'Em', 'num', 'N_train', 'N_verify', 'tol')}
    site = dict(common=common, cases=[summary(c) for c in cases], missing=missing)
    with open(os.path.join(data, 'site.json'), 'w') as fh:
        json.dump(site, fh, separators=(',', ':'))

    with open(os.path.join(data, 'summary.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        keys = ['delta_C', 'Cn_rms', 'd_iso', 'A_U', 'E_spread', 'K_iso', 'G_iso']
        w.writerow(['rho', 'n_spheres', 'runtime_s'] + [f'random_{k}' for k in keys] + [f'designed_{k}' for k in keys])
        for s in site['cases']:
            w.writerow([s['rho'], s['n_spheres'], s['runtime_s']] + [s['random'][k] for k in keys] + [s['designed'][k] for k in keys])
    with open(os.path.join(data, 'stiffness.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        idx = [(i, j) for i in range(6) for j in range(i, 6)]
        w.writerow(['rho', 'rve', 'mesh'] + [f'C{VOIGT[i]}{VOIGT[j]}' for i, j in idx])
        for c in cases:
            for which in ('random', 'designed'):
                for mesh, v in c[which]['verify'].items():
                    w.writerow([c['rho'], which, 'extrapolated' if mesh == 'h0' else mesh] + [v['C'][i][j] for i, j in idx])
    print(f'built {len(cases)} runs ({", ".join(str(c["rho"]) for c in cases)}) into {OUT}'
          + (f'; not computed: {", ".join(m["id"] for m in missing)}' if missing else ''))


if __name__ == '__main__':
    main()
