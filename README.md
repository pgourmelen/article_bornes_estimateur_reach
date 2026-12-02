# Section 5 — Geometric Case Studies and Numerical Validation

Reproducible Python pipeline accompanying Section 5 of *Extrinsic geometry and deviations of projection estimators in doubly asymptotic regimes*.

## Architecture

- `core/spec.py`: Immutable `ManifoldSpec` and `TiltSpectrum` contracts (functional core, no class inheritance).
- `core/bounds.py`: Closed-form analytical bounds from Sections 3 and 4, including the exact critical-latitude Beta tail `p_beta_latitude_tail`.
- `core/manifest.py`: Deterministic `SeedSequence` derivation keyed by `(master_seed, task_id)` and JSON reproducibility manifest.
- `core/simulate.py`: Vectorized Monte Carlo engine with BLAS thread pinning and exact bit-for-bit invariance across `--workers 1` and `--workers K`.
- `manifolds/`: Five geometric families (`sphere`, `clifford_torus`, `ellipsoid` with major/minor poles, `stiefel`, `grassmann`).
- `render/`: Decoupled PDF figure (Figures 5.1–5.5) and LaTeX `booktabs` table generators reading exclusively from `results/*.npz`.

## Experiments

- `exp1`: Non-asymptotic CDF bounds (Theorem 3.1 vs Theorem 4.1 with exact Beta tail) -> `fig5_1_non_asymptotic_cdf.pdf`
- `exp2`: Second-order contraction across $\Delta \in (0, 1)$ (3 panels: $\bar{t}=1/2$, Stiefel, Grassmannian) -> `fig5_2_second_order_contraction.pdf`, `tab5_numerical_validation.tex`
- `exp2b`: Dimensional convergence rate across $N$ at fixed small ($\Delta=0.25$) and moderate ($\Delta=0.70$) curvature -> `fig5_3_dimensional_convergence.pdf`
- `exp3`: Equal-energy ($\|p^*\|=1$, matched SNR) cross-manifold comparison -> `fig5_4_equal_energy_snr.pdf`
- `exp4`: Intermediate regime $\Delta \in [1, 1/\sqrt{\bar{t}})$ and spectral frontier $R \gg \tau^{\mathcal{M}}$ -> `fig5_5_beyond_reach_spectral.pdf`

## Usage

```bash
# 1. Run verification tests (isometries, KKT, closed-form tilt spectra, exact Beta tail, worker invariance)
PYTHONPATH=. python3 tests/test_manifolds_and_bounds.py

# 2. Fast verification run (compute + render)
python3 run_all.py --mode all --profile quick --workers 4

# 3. Full publication run
python3 run_all.py --mode compute --profile paper --workers 8 --seed 20261127
python3 run_all.py --mode render --profile paper
```
