# Section 5 — Geometric Case Studies and Numerical Validation

Reproducible Python pipeline accompanying Section 5 of *Extrinsic geometry and deviations of projection estimators in doubly asymptotic regimes*.

## Architecture

- `core/spec.py`: Immutable `ManifoldSpec` and `TiltSpectrum` contracts (functional core, no class inheritance).
- `core/bounds.py`: Closed-form analytical bounds from Sections 3 and 4 (Theorems 3.1, 4.1, 4.7; Corollaries 3.2, 4.2, 4.8; Proposition 4.9).
- `core/manifest.py`: Deterministic `SeedSequence` derivation keyed by `(master_seed, task_id)` and JSON reproducibility manifest.
- `core/simulate.py`: Vectorized Monte Carlo engine with BLAS thread pinning and exact bit-for-bit invariance across `--workers 1` and `--workers K`.
- `manifolds/`: Five geometric families (`sphere`, `clifford_torus`, `ellipsoid` with major/minor poles, `stiefel`, `grassmann`).
- `render/`: Decoupled PDF figure and LaTeX `booktabs` table generators reading exclusively from `results/*.npz`.

## Usage

```bash
# 1. Run verification tests (isometries, KKT, closed-form tilt spectra, worker invariance)
PYTHONPATH=. python3 tests/test_manifolds_and_bounds.py

# 2. Fast development run (compute + render)
python3 run_all.py --mode all --profile quick --workers 4

# 3. Full publication run
python3 run_all.py --mode compute --profile paper --workers 8 --seed 20261127
python3 run_all.py --mode render --profile paper
```
