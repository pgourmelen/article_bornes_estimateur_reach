#!/usr/bin/env python3
"""Reproducible CLI runner for Section 5 experiments and figure/table rendering."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

# Pourquoi la protection de core/simulate.py n'a pas fonctionné
# Sur Linux, ProcessPoolExecutor utilise fork par défaut. 
# Comme run_all.py exécute import numpy as np en tête de fichier, libopenblas.so est déjà chargée et initialisée avec 32 threads dans le processus père avant la création du pool. 
# Définir os.environ["OPENBLAS_NUM_THREADS"] = "1" dans _worker_init() arrive donc trop tard (OpenBLAS ne lit cette variable qu'une fois au chargement), 
# et forker un pool OpenBLAS actif provoque précisément ce verrouillage à 100 % CPU avec très peu d'avancement utile.
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
from scipy.special import betaincinv

from configs import PROFILES, ProfileConfig
from core.bounds import (
    asymptotic_interval_section3,
    beta_bounds_section3,
    clifford_pmed_exp_bound,
    refined_bounds_section4,
    second_order_interval_section4,
)
from core.manifest import write_manifest
from core.simulate import empirical_cdf, run_mc_single, run_tasks, sample_tangent_invariants
from manifolds.clifford_torus import make_clifford_torus
from manifolds.ellipsoid import make_ellipsoid
from manifolds.grassmann import make_grassmann
from manifolds.sphere import make_sphere
from manifolds.stiefel import make_stiefel
from render.figures import render_all_figures
from render.tables import render_table_quantiles


def _mc_quantiles_task(
    spec,
    R: float,
    n_samples: int,
    seed: int,
    task_id: str,
    compute_medial: bool = False,
    compute_seg: bool = False,
):
    res = run_mc_single(
        spec,
        R,
        n_samples,
        master_seed=seed,
        task_id=task_id,
        compute_medial_clearance=compute_medial,
        compute_segment_clearance=compute_seg,
    )
    q05, q50, q95 = np.quantile(res.normalized_errors, [0.05, 0.50, 0.95])
    out = {
        "q05": float(q05),
        "q50": float(q50),
        "q95": float(q95),
        "mean": float(np.mean(res.normalized_errors)),
        "std": float(np.std(res.normalized_errors)),
    }
    if res.medial_clearances is not None:
        out["med_clr_q05"] = float(np.quantile(res.medial_clearances, 0.05))
        out["med_clr_q50"] = float(np.quantile(res.medial_clearances, 0.50))
    if res.critical_lat_clearances is not None:
        out["seg_clr_q05"] = float(np.quantile(res.critical_lat_clearances, 0.05))
        out["p_med_half_tau"] = float(np.mean(res.critical_lat_clearances < 0.5 * spec.reach))
    return out


def run_exp1(cfg: ProfileConfig, results_dir: Path, seed: int, workers: int) -> Path:
    """Exp 1: Non-asymptotic CDF (Thm 3.1 vs Thm 4.1) on Sphere and Ellipsoid poles."""
    N, D = 600, 300
    delta = 0.55
    specs = {
        "sphere": make_sphere(N=N, D=D, radius=1.0),
        "ellip_major": make_ellipsoid(
            N=N, D=D, a_min=0.7, a_max=1.0, pole="major", profile="bimodal"
        ),
        "ellip_minor": make_ellipsoid(
            N=N, D=D, a_min=0.7, a_max=1.0, pole="minor", profile="bimodal"
        ),
    }

    payload: dict[str, object] = {"delta": delta, "N": N, "D": D}
    for key, spec in specs.items():
        R = delta * spec.reach
        res = run_mc_single(spec, R, cfg.exp1_mc, master_seed=seed, task_id=f"exp1:{key}")
        tilt = sample_tangent_invariants(
            spec, R, cfg.exp1_u_dirs, master_seed=seed, task_id=f"exp1:{key}"
        )

        d_min = max(1e-3 * R, float(np.quantile(res.errors, 0.001)) * 0.65)
        d_max = min(0.99 * R, float(np.quantile(res.errors, 0.999)) * 1.35)
        d_grid = np.linspace(d_min, d_max, cfg.exp1_d_points)

        emp = empirical_cdf(res.errors, d_grid)
        s3 = beta_bounds_section3(d_grid, R, spec.reach, spec.D, spec.Q)
        s4_lo, s4_hi = refined_bounds_section4(
            d_grid, R, spec.reach, spec.N, spec.D, spec.Q,
            tilt.p0_norm, tilt.sin_theta_max, tilt.tilt_rank, tilt.kappa_hs2,
            optimize_delta=True,
            tail_mode="beta",
        )
        s4_cheb_lo, s4_cheb_hi = refined_bounds_section4(
            d_grid, R, spec.reach, spec.N, spec.D, spec.Q,
            tilt.p0_norm, tilt.sin_theta_max, tilt.tilt_rank, tilt.kappa_hs2,
            optimize_delta=True,
            tail_mode="chebyshev",
        )

        payload[f"{key}_R"] = R
        payload[f"{key}_d"] = d_grid
        payload[f"{key}_emp"] = emp
        payload[f"{key}_s3_low"] = s3.cdf_low
        payload[f"{key}_s3_high"] = s3.cdf_high
        payload[f"{key}_s4_low"] = s4_lo
        payload[f"{key}_s4_high"] = s4_hi
        payload[f"{key}_s4_cheb_low"] = s4_cheb_lo
        payload[f"{key}_s4_cheb_high"] = s4_cheb_hi
        payload[f"{key}_kappa_hs2_mean"] = float(np.mean(tilt.kappa_hs2))

    out = results_dir / "exp1_non_asymptotic_cdf.npz"
    np.savez_compressed(out, **payload)
    return out


def run_exp2(cfg: ProfileConfig, results_dir: Path, seed: int, workers: int) -> Path:
    """Exp 2: Second-order contraction across Delta in (0, 1) and all 5 manifolds."""
    deltas = np.array(cfg.exp2_deltas, dtype=np.float64)
    deltas_dense = np.linspace(float(deltas[0]), float(deltas[-1]), 250)

    N_hi, D_hi = cfg.exp2_dims_sphere[-1]
    D_t_hi = cfg.exp2_dims_torus[-1]
    m_st, p_st = cfg.exp2_dims_stiefel[-1]
    m_gr, p_gr = cfg.exp2_dims_grass[-1]

    specs = {
        "sphere_hi": make_sphere(N=N_hi, D=D_hi, radius=1.0),
        "torus_hi": make_clifford_torus(D=D_t_hi, radius=1.0),
        "ellip_major": make_ellipsoid(
            N=N_hi, D=D_hi, a_min=0.7, a_max=1.0, pole="major", profile="bimodal"
        ),
        "ellip_minor": make_ellipsoid(
            N=N_hi, D=D_hi, a_min=0.7, a_max=1.0, pole="minor", profile="bimodal"
        ),
        "stiefel_hi": make_stiefel(m=m_st, p=p_st),
        "grass_hi": make_grassmann(m=m_gr, p=p_gr),
    }

    tasks = []
    task_index = []
    for key, spec in specs.items():
        for j, dlt in enumerate(deltas):
            R = float(dlt * spec.reach)
            tasks.append((
                _mc_quantiles_task,
                (spec, R, cfg.exp2_mc, seed, f"exp2:{key}:d{j}"),
                {},
            ))
            task_index.append((key, j))

    results = run_tasks(tasks, workers=workers)

    payload: dict[str, object] = {
        "deltas": deltas,
        "deltas_dense": deltas_dense,
        "sphere_hi_N": N_hi,
        "sphere_hi_D": D_hi,
        "torus_hi_D": D_t_hi,
        "stiefel_hi_m": m_st,
        "stiefel_hi_p": p_st,
        "grass_hi_m": m_gr,
        "grass_hi_p": p_gr,
    }
    for key, spec in specs.items():
        for stat in ("q05", "q50", "q95"):
            payload[f"{key}_{stat}"] = np.empty(len(deltas), dtype=np.float64)
        payload[f"{key}_tbar"] = spec.t_bar
        payload[f"{key}_reach"] = spec.reach
        payload[f"{key}_N"] = spec.N
        payload[f"{key}_D"] = spec.D

    for (key, j), res in zip(task_index, results):
        for stat in ("q05", "q50", "q95"):
            payload[f"{key}_{stat}"][j] = res[stat]

    # Theoretical envelopes on both MC grid (for table) and dense grid (for clean plotting)
    for label, t_val in [
        ("half", 0.5),
        ("stiefel_hi", specs["stiefel_hi"].t_bar),
        ("grass_hi", specs["grass_hi"].t_bar),
    ]:
        s3_lmin = np.array([asymptotic_interval_section3(t_val, float(d))[0] for d in deltas])
        s3_lmax = np.array([asymptotic_interval_section3(t_val, float(d))[1] for d in deltas])
        s4_l0m = np.array([second_order_interval_section4(t_val, float(d))[0] for d in deltas])
        s4_l0p = np.array([second_order_interval_section4(t_val, float(d))[1] for d in deltas])

        s3_lmin_d = np.array([asymptotic_interval_section3(t_val, float(d))[0] for d in deltas_dense])
        s3_lmax_d = np.array([asymptotic_interval_section3(t_val, float(d))[1] for d in deltas_dense])
        s4_l0m_d = np.array([second_order_interval_section4(t_val, float(d))[0] for d in deltas_dense])
        s4_l0p_d = np.array([second_order_interval_section4(t_val, float(d))[1] for d in deltas_dense])

        if label == "half":
            payload["s3_lmin_half"] = s3_lmin
            payload["s3_lmax_half"] = s3_lmax
            payload["s4_l0m_half"] = s4_l0m
            payload["s4_l0p_half"] = s4_l0p
            payload["s3_lmin_half_dense"] = s3_lmin_d
            payload["s3_lmax_half_dense"] = s3_lmax_d
            payload["s4_l0m_half_dense"] = s4_l0m_d
            payload["s4_l0p_half_dense"] = s4_l0p_d
        else:
            payload[f"{label}_s3_lmin"] = s3_lmin
            payload[f"{label}_s3_lmax"] = s3_lmax
            payload[f"{label}_s4_l0m"] = s4_l0m
            payload[f"{label}_s4_l0p"] = s4_l0p
            payload[f"{label}_s3_lmin_dense"] = s3_lmin_d
            payload[f"{label}_s3_lmax_dense"] = s3_lmax_d
            payload[f"{label}_s4_l0m_dense"] = s4_l0m_d
            payload[f"{label}_s4_l0p_dense"] = s4_l0p_d

    out = results_dir / "exp2_second_order_contraction.npz"
    np.savez_compressed(out, **payload)
    return out


def run_exp2b(cfg: ProfileConfig, results_dir: Path, seed: int, workers: int) -> Path:
    """Exp 2b: Dimensional convergence speed across N at fixed small & moderate Delta."""
    deltas = np.array(cfg.exp2b_deltas, dtype=np.float64)
    Ns = np.array(cfg.exp2b_Ns, dtype=np.int64)

    tasks = []
    idx_map = []
    for d_idx, dlt in enumerate(deltas):
        for n_idx, N_val in enumerate(Ns):
            D_val = int(N_val // 2)
            sp_s = make_sphere(N=int(N_val), D=D_val, radius=1.0)
            sp_t = make_clifford_torus(D=D_val, radius=1.0)
            for fam, spec in (("sphere", sp_s), ("torus", sp_t)):
                R = float(dlt * spec.reach)
                tasks.append((
                    _mc_quantiles_task,
                    (spec, R, cfg.exp2b_mc, seed, f"exp2b:{fam}:d{d_idx}:N{N_val}"),
                    {},
                ))
                idx_map.append((fam, d_idx, n_idx))

    results = run_tasks(tasks, workers=workers)

    # Exact flat-subspace Beta(D/2, D/2) 5% and 95% quantiles for sqrt(B)
    flat_q05 = np.array([np.sqrt(betaincinv(0.25 * n, 0.25 * n, 0.05)) for n in Ns], dtype=np.float64)
    flat_q95 = np.array([np.sqrt(betaincinv(0.25 * n, 0.25 * n, 0.95)) for n in Ns], dtype=np.float64)

    payload: dict[str, object] = {
        "deltas": deltas,
        "Ns": Ns,
        "flat_q05": flat_q05,
        "flat_q95": flat_q95,
    }
    for d_idx, dlt in enumerate(deltas):
        lmin, lmax = asymptotic_interval_section3(0.5, float(dlt))
        l0m, l0p = second_order_interval_section4(0.5, float(dlt))
        payload[f"d{d_idx}_s3_lmin"] = lmin
        payload[f"d{d_idx}_s3_lmax"] = lmax
        payload[f"d{d_idx}_s4_l0m"] = l0m
        payload[f"d{d_idx}_s4_l0p"] = l0p
        for fam in ("sphere", "torus"):
            for stat in ("q05", "q50", "q95", "std"):
                payload[f"{fam}_d{d_idx}_{stat}"] = np.empty(len(Ns), dtype=np.float64)

    for (fam, d_idx, n_idx), r in zip(idx_map, results):
        for stat in ("q05", "q50", "q95", "std"):
            payload[f"{fam}_d{d_idx}_{stat}"][n_idx] = r[stat]

    out = results_dir / "exp2b_dimensional_convergence.npz"
    np.savez_compressed(out, **payload)
    return out


def run_exp3(cfg: ProfileConfig, results_dir: Path, seed: int, workers: int) -> Path:
    """Exp 3: Equal-energy (||p*|| = 1, matched SNR) comparison across geometries."""
    snr_db = np.array(cfg.exp3_snr_db, dtype=np.float64)
    snr_lin = 10.0 ** (snr_db / 10.0)
    R_unit_grid = 1.0 / np.sqrt(snr_lin)

    D = cfg.exp3_D
    sp_sphere = make_sphere(N=2 * D, D=D, radius=1.0)
    sp_torus = make_clifford_torus(D=D, radius=1.0 / np.sqrt(D))
    p_st = max(8, int(round(np.sqrt(2 * D))))
    m_st = p_st
    sp_stiefel = make_stiefel(m=m_st, p=p_st)

    specs = {"sphere": sp_sphere, "torus": sp_torus, "stiefel": sp_stiefel}
    tasks = []
    idx_map = []
    for key, spec in specs.items():
        for j, r_u in enumerate(R_unit_grid):
            R_actual = float(r_u * spec.signal_norm)
            tasks.append((
                _mc_quantiles_task,
                (spec, R_actual, cfg.exp3_mc, seed, f"exp3:{key}:s{j}"),
                {},
            ))
            idx_map.append((key, j))

    results = run_tasks(tasks, workers=workers)
    payload: dict[str, object] = {"snr_db": snr_db, "D_ref": D, "stiefel_p": p_st}
    for key, spec in specs.items():
        for stat in ("q05", "q50", "q95"):
            payload[f"{key}_{stat}"] = np.empty(len(snr_db), dtype=np.float64)
        payload[f"{key}_tbar"] = spec.t_bar
        payload[f"{key}_gamma"] = spec.energy_curvature_coupling

    for (key, j), res in zip(idx_map, results):
        for stat in ("q05", "q50", "q95"):
            payload[f"{key}_{stat}"][j] = res[stat]

    out = results_dir / "exp3_equal_energy_snr.npz"
    np.savez_compressed(out, **payload)
    return out


def run_exp4(cfg: ProfileConfig, results_dir: Path, seed: int, workers: int) -> tuple[Path, Path]:
    """Exp 4a (intermediate regime) and Exp 4b (R >> tau^M spectral frontier)."""
    D_4a = cfg.exp2_dims_torus[-1]
    sp_sphere = make_sphere(N=2 * D_4a, D=D_4a, radius=1.0)
    sp_torus = make_clifford_torus(D=D_4a, radius=1.0)
    deltas_a = np.array(cfg.exp4a_deltas, dtype=np.float64)

    tasks_a = []
    idx_a = []
    for key, spec in (("sphere", sp_sphere), ("torus", sp_torus)):
        for j, dlt in enumerate(deltas_a):
            R = float(dlt * spec.reach)
            tasks_a.append((
                _mc_quantiles_task,
                (spec, R, cfg.exp4a_mc, seed, f"exp4a:{key}:d{j}"),
                {"compute_medial": True, "compute_seg": True},
            ))
            idx_a.append((key, j))

    res_a = run_tasks(tasks_a, workers=workers)
    deltas_a_dense = np.linspace(float(deltas_a[0]), float(deltas_a[-1]), 200)
    pay_a: dict[str, object] = {
        "deltas": deltas_a,
        "deltas_dense": deltas_a_dense,
        "D": D_4a,
        "l0_minus": np.array([second_order_interval_section4(0.5, float(d))[0] for d in deltas_a]),
        "l0_plus": np.array([second_order_interval_section4(0.5, float(d))[1] for d in deltas_a]),
        "l0_minus_dense": np.array([second_order_interval_section4(0.5, float(d))[0] for d in deltas_a_dense]),
        "l0_plus_dense": np.array([second_order_interval_section4(0.5, float(d))[1] for d in deltas_a_dense]),
        "torus_pmed_theory": np.array([clifford_pmed_exp_bound(D_4a, float(d)) for d in deltas_a]),
    }
    for key in ("sphere", "torus"):
        for stat in ("q05", "q50", "q95", "med_clr_q05", "seg_clr_q05", "p_med_half_tau"):
            pay_a[f"{key}_{stat}"] = np.empty(len(deltas_a), dtype=np.float64)
    for (key, j), r in zip(idx_a, res_a):
        for stat in ("q05", "q50", "q95", "med_clr_q05", "seg_clr_q05", "p_med_half_tau"):
            pay_a[f"{key}_{stat}"][j] = r[stat]

    out_4a = results_dir / "exp4a_intermediate_regime.npz"
    np.savez_compressed(out_4a, **pay_a)

    # --- 4b: Stiefel & Grassmannian spectral frontier R >> tau^M ---
    ds = np.array(cfg.exp4b_deltas_stiefel, dtype=np.float64)
    dg = np.array(cfg.exp4b_deltas_grass, dtype=np.float64)

    tasks_b = []
    idx_b = []
    st_specs = [make_stiefel(m, p) for m, p in cfg.exp4b_stiefel_mp]
    gr_specs = [make_grassmann(m, p) for m, p in cfg.exp4b_grass_mp]

    for c_idx, spec in enumerate(st_specs):
        for j, dlt in enumerate(ds):
            R = float(dlt * spec.reach)
            tasks_b.append((
                _mc_quantiles_task,
                (spec, R, cfg.exp4b_mc, seed, f"exp4b:st{c_idx}:d{j}"),
                {"compute_medial": True},
            ))
            idx_b.append(("stiefel", c_idx, j))

    for c_idx, spec in enumerate(gr_specs):
        for j, dlt in enumerate(dg):
            R = float(dlt * spec.reach)
            tasks_b.append((
                _mc_quantiles_task,
                (spec, R, cfg.exp4b_mc, seed, f"exp4b:gr{c_idx}:d{j}"),
                {"compute_medial": True},
            ))
            idx_b.append(("grass", c_idx, j))

    res_b = run_tasks(tasks_b, workers=workers)
    pay_b: dict[str, object] = {
        "stiefel_deltas": ds,
        "grass_deltas": dg,
        "n_stiefel_configs": len(st_specs),
        "n_grass_configs": len(gr_specs),
    }
    for c_idx, ((m_v, p_v), spec) in enumerate(zip(cfg.exp4b_stiefel_mp, st_specs)):
        pay_b[f"stiefel_{c_idx}_m"] = m_v
        pay_b[f"stiefel_{c_idx}_p"] = p_v
        pay_b[f"stiefel_{c_idx}_tbar"] = spec.t_bar
        for stat in ("q05", "q50", "q95", "med_clr_q05", "med_clr_q50"):
            pay_b[f"stiefel_{c_idx}_{stat}"] = np.empty(len(ds), dtype=np.float64)

    for c_idx, ((m_v, p_v), spec) in enumerate(zip(cfg.exp4b_grass_mp, gr_specs)):
        pay_b[f"grass_{c_idx}_m"] = m_v
        pay_b[f"grass_{c_idx}_p"] = p_v
        pay_b[f"grass_{c_idx}_tbar"] = spec.t_bar
        for stat in ("q05", "q50", "q95", "med_clr_q05", "med_clr_q50"):
            pay_b[f"grass_{c_idx}_{stat}"] = np.empty(len(dg), dtype=np.float64)

    for (fam, c_idx, j), r in zip(idx_b, res_b):
        for stat in ("q05", "q50", "q95", "med_clr_q05", "med_clr_q50"):
            pay_b[f"{fam}_{c_idx}_{stat}"][j] = r[stat]

    out_4b = results_dir / "exp4b_spectral_frontier.npz"
    np.savez_compressed(out_4b, **pay_b)
    return out_4a, out_4b


def main() -> None:
    parser = argparse.ArgumentParser(description="Section 5 reproducible experiment pipeline.")
    parser.add_argument("--mode", choices=("compute", "render", "all"), default="all")
    parser.add_argument("--profile", choices=tuple(PROFILES.keys()), default="quick")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument(
        "--experiments",
        nargs="+",
        choices=("exp1", "exp2", "exp2b", "exp3", "exp4"),
        default=["exp1", "exp2", "exp2b", "exp3", "exp4"],
    )
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--figures-dir", type=Path, default=Path("figures"))
    parser.add_argument("--tables-dir", type=Path, default=Path("tables"))
    args = parser.parse_args()

    cfg = PROFILES[args.profile]
    t0 = time.perf_counter()

    if args.mode in ("compute", "all"):
        args.results_dir.mkdir(parents=True, exist_ok=True)
        if "exp1" in args.experiments:
            print(f"[exp1] Computing non-asymptotic CDF bounds ({cfg.name})...")
            run_exp1(cfg, args.results_dir, args.seed, args.workers)
        if "exp2" in args.experiments:
            print(f"[exp2] Computing second-order contraction sweeps ({cfg.name})...")
            run_exp2(cfg, args.results_dir, args.seed, args.workers)
        if "exp2b" in args.experiments:
            print(f"[exp2b] Computing dimensional convergence across N ({cfg.name})...")
            run_exp2b(cfg, args.results_dir, args.seed, args.workers)
        if "exp3" in args.experiments:
            print(f"[exp3] Computing equal-energy SNR comparison ({cfg.name})...")
            run_exp3(cfg, args.results_dir, args.seed, args.workers)
        if "exp4" in args.experiments:
            print(f"[exp4] Computing intermediate regime & spectral frontier ({cfg.name})...")
            run_exp4(cfg, args.results_dir, args.seed, args.workers)
        manifest = write_manifest(
            args.results_dir,
            master_seed=args.seed,
            profile=args.profile,
            workers=args.workers,
            experiments=list(args.experiments),
        )
        print(f"[manifest] Wrote {manifest}")

    if args.mode in ("render", "all"):
        figs = render_all_figures(args.results_dir, args.figures_dir)
        tab = render_table_quantiles(args.results_dir, args.tables_dir)
        print(f"[render] Generated {len(figs)} figures in {args.figures_dir}")
        if tab:
            print(f"[render] Generated LaTeX table {tab}")

    print(f"[done] Total elapsed: {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
