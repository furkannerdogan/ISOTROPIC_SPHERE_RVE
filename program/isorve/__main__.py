"""Command line:  python -m isorve --rho 0.3 [options]

Runs the full pipeline and writes results, sphere lists and figures to --out.

Every input can also come from a JSON file (field names as in pipeline.Config):
    python -m isorve --config my_case.json
Options given on the command line override the file.

    python -m isorve --rho 0.3 --r-min 0.05 --r-max 0.10 --cells-per-radius 3 --gap -1 --dry-run
prints what the run would use (sphere count, meshes, warnings) without running it.
"""
import argparse
import json
import sys
from dataclasses import fields
from .pipeline import Config, Run, resolve, preflight_text


def main():
    p = argparse.ArgumentParser(prog='isorve', description='Design an isotropic random-sphere RVE for a given inclusion volume fraction.')
    d = Config()
    p.add_argument('--config', help='JSON file with any Config fields (command-line options override it)')
    p.add_argument('--rho', type=float, help='inclusion volume fraction, e.g. 0.3 (required here or in --config)')
    for f in fields(Config):
        if f.name in ('rho', 'N_verify'):
            continue
        flag = '--' + f.name.replace('_', '-')
        if isinstance(getattr(d, f.name), bool):
            p.add_argument(flag, action='store_true', default=None)
        else:
            p.add_argument(flag, type=type(getattr(d, f.name)), default=None)
    p.add_argument('--n-verify', type=int, nargs='+', default=None, help='voxels per edge for the final check')
    p.add_argument('--fast', action='store_true', help='small run for a first look (fewer samples, two verification meshes)')
    p.add_argument('--dry-run', action='store_true', help='print the resolved settings and warnings, then stop')
    a = p.parse_args()

    kw = {}
    if a.config:
        with open(a.config) as fh:
            kw.update(json.load(fh))
        if 'N_verify' in kw:
            kw['N_verify'] = tuple(kw['N_verify'])
    for f in fields(Config):
        if f.name == 'N_verify':
            continue
        v = getattr(a, f.name, None)
        if v is not None:
            kw[f.name] = v
    if a.n_verify is not None:
        kw['N_verify'] = tuple(a.n_verify)
    if 'rho' not in kw:
        p.error('--rho is required (on the command line or in --config)')
    if a.fast:
        kw.update(n_random=8, n_targeted=8, n_theory=4, rounds=2, per_round=4, n_verify_levels=2)
        if kw.get('cells_per_radius', 0) <= 0 and 'N_verify' not in kw:
            kw['N_verify'] = (24, 32)
    unknown = set(kw) - {f.name for f in fields(Config)}
    if unknown:
        p.error(f'unknown setting(s): {", ".join(sorted(unknown))}')
    cfg = Config(**kw)

    rcfg, pre = resolve(cfg)
    print(preflight_text(pre))
    print(library_status())
    if a.dry_run:
        return
    run = Run(cfg).run()
    try:
        from .plots import make_all
        make_all(run.cfg.out)
    except Exception as e:             # e.g. matplotlib missing or blocked: the results are already saved
        print(f'figures skipped ({e}); results.json and the CSV files are complete')
    print(f'done: results in {run.cfg.out}')


def library_status():
    from . import fem, surrogate
    lines = ['libraries:']
    lines.append('  pyamg         ' + ('ok (fast AMG solver)' if fem.pyamg is not None else
                 f'not usable, using block-Jacobi instead: same results, about 2x slower ({fem.PYAMG_ERROR[:70]})'))
    lines.append('  scikit-learn  ' + ('ok' if surrogate.MLPRegressor is not None else
                 f'not usable, MLP comparison skipped, design unaffected ({surrogate.SKLEARN_ERROR[:70]})'))
    try:
        from matplotlib import pyplot  # noqa: F401
        lines.append('  matplotlib    ok')
    except Exception as e:
        lines.append(f'  matplotlib    not usable, figures skipped, results still saved ({str(e)[:70]})')
    return '\n'.join(lines)


if __name__ == '__main__':
    sys.exit(main())
