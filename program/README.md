# isorve: isotropic random-sphere RVE

Designs a periodic RVE of non-overlapping spheres (filler) in a matrix whose
homogenized stiffness tensor is isotropic, for a given inclusion volume fraction rho.
Theory and results are explained step by step in the accompanying primer page.

## Install

Python 3.10 or newer:

    pip install numpy scipy pyamg scikit-learn matplotlib

Only numpy and scipy are required (version 3.1). If pyamg, scikit-learn or matplotlib is missing or
blocked (for example by a Windows App Control policy: "DLL load failed ... has blocked this file"),
the program still runs and `--dry-run` reports what it uses instead:

- no pyamg: block-Jacobi preconditioned CG, the same stiffness matrices, about 2x slower FEM;
- no scikit-learn: the MLP comparison baseline is skipped; the design itself does not use it;
- no matplotlib: figures are skipped; results.json and the CSV files are complete.

Run every command from the folder that contains this README.

## Run

Version 3: every number is an input. Check a case first with `--dry-run` (prints sphere count,
meshes, r_min/h, memory, rough run time and warnings), then run it:

    python -m isorve --rho 0.3 --r-min 0.05 --r-max 0.10 --strict-radii \
                     --cells-per-radius 3 --gap -1 --dry-run
    python -m isorve --rho 0.3 --r-min 0.05 --r-max 0.10 --strict-radii \
                     --cells-per-radius 3 --gap -1 --tol 0.005 --out run_rho030

    python -m isorve --config case.json            # any Config fields as JSON; command line overrides

New in version 3:

- `--cells-per-radius k`: mesh rule r_min >= k h for the finest (reported) mesh; training runs on a mesh about
  half as fine (its grid bias is learned and removed), verification meshes span the two. Capped by `--n-max`
  (default 64; about 4.5 GB and 110 s per FEM solve on 2 cores).
- `--strict-radii`: every radius stays inside [r_min, r_max] while rho is still exact.
- `--gap -1`: minimum gap = one voxel of the finest mesh.
- `--kmax 0` (default): spectral cut-off follows the sphere size (12 for the default radii, 14 for 1/20 to 1/10).
- `--tol`: isotropy tolerance on delta_C; the verdict is logged and stored in results.json.
- `--dry-run`, `--config`, a clear error when the gap cannot be met, and `radial_distribution.png`
  (g of the sphere centres, as in Segurado & Llorca 2002) for the random and the designed RVE.
- With default options the run is identical to version 2.

Examples:

    python -m isorve --rho 0.3                 # full run (about 30 min on 2 cores)
    python -m isorve --rho 0.3 --fast          # first look (about 10 min)
    python -m isorve --rho 0.4 --r-min 0.05 --r-max 0.08 --gap 0.02 \
                     --Ef 70 --nuf 0.22 --Em 2.8 --num 0.38 --out run_rho040

Isotropy criterion (default `--criterion cn`):

- `cn`: isotropy is judged by the longitudinal (P-wave) modulus C_n = n⊗n : C : n⊗n over the
  whole unit sphere of directions. The reported parameter is
  `delta_C = C_n,max / C_n,min - 1`. Inside the active-learning loop each RVE is scored by the RMS
  of the geometric part of C_n (mesh bias removed) relative to the mean C_n, and the optimizer
  minimizes the part of the surrogate's prediction that C_n can see.
- `diso`: the previous behaviour, scoring by the full-tensor geometric anisotropy (all 21 constants).

    python -m isorve --rho 0.3 --criterion diso

Check C_n of any stiffness matrix or result file:

    python -m isorve.cn_check run_rho030/results.json --tol 0.005 --plot cn_polar.png

Use the extrapolated (h -> 0) matrices for reporting: the raw FE matrices at 24^3 to 48^3 still
contain the cubic mesh error, which also shows up in C_n.

All options: `python -m isorve --help`. Lengths are in units of the cube edge.
The radius range and gap are soft: radii are rescaled by one common factor so that
rho is exact.

## Pipeline

| Step | Module | What happens |
|---|---|---|
| 1 Input | `pipeline.Config` | rho (required), radius range, gap, phase E and nu, mesh sizes |
| 2 Geometry | `geometry.py` | random sequential addition with periodic minimum-image distances, overlap relaxation, exact rho |
| 3 Spectral design | `spectral.py`, `optimize.py` | move sphere centres so the 4th moment of the spectral density is isotropic in every wavelength band (L-BFGS, analytic gradient) |
| 4 Mesh | `mesh.py` | N^3 voxels; cut voxels become laminate composite voxels with the local interface normal |
| 5 FEA | `fem.py` | periodic BCs, 6 unit load cases, incompatible-mode hexahedra (C3D8I type), AMG-preconditioned CG |
| 6 Isotropy check | `metrics.py`, `surrogate.py` | delta_C and C_n RMS over the whole sphere (reported), d_iso, A^U, E(n); split into grid-cubic (mesh) and geometric parts |
| 7 ML + active learning | `surrogate.py`, `pipeline.py` | physics-informed surrogate fitted to FEM; optimize with it, verify with FEM, refit |
| 8 Verification | `pipeline.Run.verify` | best RVE at 24^3 to 48^3, mesh error extrapolated to h -> 0 |

## Outputs (in `--out`)

- `isotropic_rve_spheres.csv`: x, y, z, radius of every sphere of the designed RVE
- `random_rve_spheres.csv`: random reference RVE
- `results.json`: configuration, surrogate weights, grid bias, history, every FEM stiffness, verification
  (each entry carries delta_C, Cn_rms, Cn_mean, d_iso, A_U, E_spread)
- `dataset.npz`: spectral band moments, anisotropic targets, stiffness of every FEM run
- figures: `polar_E_Cn.png`, `mesh_convergence.png`, `active_learning.png`, `surrogate_parity.png`, `*_rve.png`, `radial_distribution.png`
- `log.txt`

Stiffness matrices are 6x6 Voigt, order 11, 22, 33, 23, 13, 12, engineering shear strain,
in the units of the phase moduli (GPa by default).

## Tests

    python tests/test_isorve.py

## Notes

- "Isotropic" means: C_n is the same in every direction to within the chosen tolerance on
  delta_C, evaluated on the stiffness extrapolated to zero element size.
- C_n uses 15 of the 21 elastic constants. For isotropic spheres in an isotropic matrix this
  captures the anisotropy (in the rho = 0.30 run the hidden part was about 0.05 % of ||C||); for
  other microstructures add d_iso (`--criterion diso`).
- The defaults (E-glass-like filler 72 GPa / 0.22 in an epoxy-like matrix 3 GPa / 0.35) are
  illustrative. Use measured properties for real materials.
- Spheres keep a minimum gap of about one voxel so the matrix ligaments are resolved (`--gap -1` sets exactly one
  voxel of the finest mesh).
- Voids: use a very soft filler (for example `--Ef 0.003 --nuf 0.3`); zero stiffness is rejected.
