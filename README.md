# Isotropic sphere RVE explorer

Random and designed random-sphere representative volume elements (RVEs) of a glass/epoxy composite at six volume
fractions, computed with the program `isorve`: the sphere packings, the effective stiffness C*, the C<sub>n</sub>
isotropy check and every step of the design pipeline.

Page (after GitHub Pages is switched on): `https://<your-user-name>.github.io/isotropic-sphere-rve/`

* `docs/`: the published page and its data files (GitHub Pages: deploy from the `main` branch, folder `/docs`).
* `src/`: the page itself (HTML, CSS, JavaScript, no dependencies; Poppins bundled under its Open Font License).
* `build.py`: writes `docs/` from `src/` and the run folders. Standard library only.
* `runs/`: the raw results of each run (`results.json`, the two sphere files, `log.txt`), as written by `isorve`.
* `program/`: the program `isorve` (version 3.1) with its README and tests.

## Adding or replacing a run

1. Run the program from `program/` (see `program/README.md`), for example
   `python -m isorve --rho 0.40 --gap 0.029 --out runs/rho_0.40`.
2. Copy the run folder into `runs/` (only `results.json`, `log.txt` and the two `*_spheres.csv` files are needed).
3. `python build.py`, then commit and push. A folder that holds only `log.txt` is listed on the page as not computed.

Preview locally: `python -m http.server 8781 --directory docs`, then open http://localhost:8781.

## Conventions

Periodic cube of edge 1; Voigt order 11, 22, 33, 23, 13, 12 with engineering shear strains; stiffness in GPa.
δ<sub>C</sub> = C<sub>n,max</sub>/C<sub>n,min</sub> − 1 over all directions n, with C<sub>n</sub> = **e**ᵀ C* **e** and
**e** = (n₁², n₂², n₃², 2n₂n₃, 2n₁n₃, 2n₁n₂).

Computational Micromechanics Laboratory (CMML), METU Digital Transformation and Innovation Center.
Author: Benginur Altın. Supervisor: Prof. Dr. Hüsnü Dal.
