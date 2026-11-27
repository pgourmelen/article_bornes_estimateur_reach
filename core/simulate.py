"""Pure-functional Monte Carlo simulation engine with worker-invariant seeds."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import os
from typing import Callable, Sequence
import numpy as np

from core.manifest import derive_seed_sequence
from core.spec import ManifoldSpec, TiltSpectrum


@dataclass(frozen=True)
class MCResult:
    """Summary and raw error samples for a single (manifold, R) run."""

    errors: np.ndarray  # ||p_hat - p*||, shape (n_samples,)
    normalized_errors: np.ndarray  # ||p_hat - p*|| / R, shape (n_samples,)
    medial_clearances: np.ndarray | None  # d_Sigma(y), shape (n_samples,) or None
    critical_lat_clearances: np.ndarray | None  # inf_s d_Sigma(gamma(s)) approx


def sample_unit_sphere(rng: np.random.Generator, n: int, dim: int) -> np.ndarray:
    """Sample n i.i.d. uniform vectors on S^{dim-1}(1) in R^{dim}."""
    z = rng.standard_normal((n, dim))
    norms = np.linalg.norm(z, axis=1, keepdims=True)
    return z / norms


def sample_tangent_invariants(
    spec: ManifoldSpec,
    R: float,
    n_directions: int,
    master_seed: int,
    task_id: str,
) -> TiltSpectrum:
    """Sample u ~ Unif(S^{D-1}(1)) and evaluate exact tilt invariants at p_0(u)."""
    ss = derive_seed_sequence(master_seed, f"{task_id}:tilt")
    rng = np.random.default_rng(ss)
    u = sample_unit_sphere(rng, n_directions, spec.D)
    return spec.tilt_spectrum(u, R)


def _run_batch(
    spec: ManifoldSpec,
    R: float,
    batch_size: int,
    seed_seq: np.random.SeedSequence,
    compute_medial_clearance: bool,
    compute_segment_clearance: bool,
    n_segment_grid: int = 11,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    rng = np.random.default_rng(seed_seq)
    # Sample ambient noise uniformly on S^{N-1}(R) via isotropic Gaussian normalization
    # directly in tangent+normal coordinates so that the bi-spherical structure is exact.
    z_t = rng.standard_normal((batch_size, spec.D))
    z_n = rng.standard_normal((batch_size, spec.Q))
    norm_t2 = np.sum(z_t * z_t, axis=1, keepdims=True)
    norm_n2 = np.sum(z_n * z_n, axis=1, keepdims=True)
    total_norm = np.sqrt(norm_t2 + norm_n2)

    w_t = (R / total_norm) * z_t
    w_n = (R / total_norm) * z_n
    w_ambient = spec.ambient_from_tn(w_t, w_n)
    Y = spec.p_star[None, :] + w_ambient

    P_hat = spec.project(Y)
    errors = np.linalg.norm(P_hat - spec.p_star[None, :], axis=1)

    med_clr = None
    if compute_medial_clearance and spec.medial_clearance is not None:
        med_clr = spec.medial_clearance(Y)

    seg_clr = None
    if compute_segment_clearance and spec.medial_clearance is not None:
        u = z_t / np.sqrt(norm_t2)
        eta0 = z_n / np.sqrt(norm_n2)
        t_bar = spec.t_bar
        s_grid = np.linspace(0.0, 1.0, n_segment_grid)
        min_clr = np.full(batch_size, np.inf, dtype=np.float64)
        for s in s_grid:
            wt_s = (R * np.sqrt(t_bar)) * u
            wn_s = (s * R * np.sqrt(1.0 - t_bar)) * eta0
            gamma_s = spec.p_star[None, :] + spec.ambient_from_tn(wt_s, wn_s)
            min_clr = np.minimum(min_clr, spec.medial_clearance(gamma_s))
        seg_clr = min_clr

    return errors, med_clr, seg_clr


def run_mc_single(
    spec: ManifoldSpec,
    R: float,
    n_samples: int,
    master_seed: int,
    task_id: str,
    batch_size: int = 2000,
    compute_medial_clearance: bool = False,
    compute_segment_clearance: bool = False,
) -> MCResult:
    """Run Monte Carlo simulation for a single (spec, R) in deterministic batches."""
    n_batches = (n_samples + batch_size - 1) // batch_size
    err_list: list[np.ndarray] = []
    med_list: list[np.ndarray] = []
    seg_list: list[np.ndarray] = []

    remaining = n_samples
    for b in range(n_batches):
        cur = min(batch_size, remaining)
        remaining -= cur
        ss = derive_seed_sequence(master_seed, f"{task_id}:batch_{b}")
        errs, mclr, sclr = _run_batch(
            spec,
            R,
            cur,
            ss,
            compute_medial_clearance=compute_medial_clearance,
            compute_segment_clearance=compute_segment_clearance,
        )
        err_list.append(errs)
        if mclr is not None:
            med_list.append(mclr)
        if sclr is not None:
            seg_list.append(sclr)

    errors = np.concatenate(err_list, axis=0)
    med_all = np.concatenate(med_list, axis=0) if med_list else None
    seg_all = np.concatenate(seg_list, axis=0) if seg_list else None
    return MCResult(
        errors=errors,
        normalized_errors=errors / R,
        medial_clearances=med_all,
        critical_lat_clearances=seg_all,
    )


def _worker_init() -> None:
    """Pin BLAS/OpenMP threads to 1 in child processes to avoid oversubscription."""
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"


def _execute_task(task_tuple: tuple[Callable[..., object], tuple[object, ...], dict[str, object]]) -> object:
    fn, args, kwargs = task_tuple
    return fn(*args, **kwargs)


def run_tasks(
    tasks: Sequence[tuple[Callable[..., object], tuple[object, ...], dict[str, object]]],
    workers: int = 1,
) -> list[object]:
    """Execute independent tasks sequentially or via ProcessPoolExecutor.

    Because each task derives its own SeedSequence from (master_seed, task_id),
    results are bit-for-bit identical for workers=1 and workers>1.
    """
    if workers <= 1 or len(tasks) <= 1:
        return [_execute_task(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init) as ex:
        return list(ex.map(_execute_task, tasks))


def empirical_cdf(samples: np.ndarray, d_grid: np.ndarray) -> np.ndarray:
    """Evaluate empirical CDF of samples on sorted or unsorted d_grid."""
    sorted_s = np.sort(samples)
    idx = np.searchsorted(sorted_s, d_grid, side="right")
    return idx / len(sorted_s)
