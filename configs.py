"""Experiment configurations for Section 5 (quick & paper profiles)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ProfileConfig:
    """Sampling sizes and grids for 'quick' (CI/dev) vs 'paper' (publication)."""

    name: str
    # Exp 1: Non-asymptotic CDF (Theorem 3.1 vs Theorem 4.1)
    exp1_mc: int
    exp1_u_dirs: int
    exp1_d_points: int
    # Exp 2: Second-order contraction across Delta in (0, 1)
    exp2_mc: int
    exp2_deltas: tuple[float, ...]
    exp2_dims_sphere: tuple[tuple[int, int], ...]  # (N, D)
    exp2_dims_torus: tuple[int, ...]               # D (N=2D)
    exp2_dims_stiefel: tuple[tuple[int, int], ...] # (m, p)
    exp2_dims_grass: tuple[tuple[int, int], ...]   # (m, p)
    # Exp 2b: Dimensional convergence across N at fixed small & moderate Delta
    exp2b_mc: int
    exp2b_deltas: tuple[float, float]
    exp2b_Ns: tuple[int, ...]                      # even N with D = N // 2 (t_bar = 1/2)
    # Exp 3: Equal-energy (SNR) comparison across Sphere, Clifford torus, Stiefel
    exp3_mc: int
    exp3_snr_db: tuple[float, ...]
    exp3_D: int  # N = 2*D (t_bar = 1/2)
    # Exp 4a: Intermediate regime Delta in [1, 1/sqrt(t_bar)) on Sphere & Clifford
    exp4a_mc: int
    exp4a_deltas: tuple[float, ...]
    # Exp 4b: Spectral transition R >> tau^M on Stiefel & Grassmannian
    exp4b_mc: int
    exp4b_deltas_stiefel: tuple[float, ...]
    exp4b_deltas_grass: tuple[float, ...]
    exp4b_stiefel_mp: tuple[tuple[int, int], ...]
    exp4b_grass_mp: tuple[tuple[int, int], ...]


PROFILES: dict[str, ProfileConfig] = {
    "quick": ProfileConfig(
        name="quick",
        exp1_mc=2000,
        exp1_u_dirs=120,
        exp1_d_points=45,
        exp2_mc=1000,
        exp2_deltas=(0.15, 0.30, 0.50, 0.70, 0.85),
        exp2_dims_sphere=((100, 50), (400, 200)),
        exp2_dims_torus=(50, 200),
        exp2_dims_stiefel=((12, 4), (24, 8)),
        exp2_dims_grass=((12, 4), (24, 8)),
        exp2b_mc=1500,
        exp2b_deltas=(0.25, 0.70),
        exp2b_Ns=(50, 100, 200, 400, 800, 1600),
        exp3_mc=1000,
        exp3_snr_db=(0.0, 3.0, 6.0, 10.0, 15.0, 20.0),
        exp3_D=64,
        exp4a_mc=1000,
        exp4a_deltas=(0.50, 0.90, 1.05, 1.20, 1.32, 1.38),
        exp4b_mc=400,
        exp4b_deltas_stiefel=(0.2, 0.6, 1.0, 1.5, 2.5, 4.0, 6.0, 9.0),
        exp4b_deltas_grass=(0.2, 0.6, 1.0, 1.5, 2.5, 4.0, 6.0, 9.0),
        exp4b_stiefel_mp=((20, 8), (36, 14)),
        exp4b_grass_mp=((20, 6), (36, 12)),
    ),
    "paper": ProfileConfig(
        name="paper",
        exp1_mc=15000,
        exp1_u_dirs=400,
        exp1_d_points=80,
        exp2_mc=5000,
        exp2_deltas=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
        exp2_dims_sphere=((100, 50), (400, 200), (1600, 800)),
        exp2_dims_torus=(50, 200, 800),
        exp2_dims_stiefel=((16, 6), (32, 12), (48, 18)),
        exp2_dims_grass=((16, 6), (32, 12), (48, 18)),
        exp2b_mc=6000,
        exp2b_deltas=(0.25, 0.70),
        exp2b_Ns=(50, 100, 200, 400, 800, 1600, 3200),
        exp3_mc=4000,
        exp3_snr_db=(-3.0, 0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 13.0, 16.0, 20.0),
        exp3_D=200,
        exp4a_mc=5000,
        exp4a_deltas=(0.4, 0.7, 0.95, 1.05, 1.15, 1.25, 1.32, 1.38),
        exp4b_mc=1500,
        exp4b_deltas_stiefel=(0.2, 0.5, 0.8, 1.0, 1.5, 2.0, 3.0, 4.5, 6.0, 8.0, 11.0, 15.0),
        exp4b_deltas_grass=(0.2, 0.5, 0.8, 1.0, 1.5, 2.0, 3.0, 4.5, 6.0, 8.0, 11.0, 15.0),
        exp4b_stiefel_mp=((24, 10), (48, 20), (72, 30)),
        exp4b_grass_mp=((24, 8), (48, 16), (72, 24)),
    ),
}
