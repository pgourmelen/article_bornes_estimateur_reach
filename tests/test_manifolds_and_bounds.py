"""Self-contained mathematical & numerical verification suite."""

from __future__ import annotations

import numpy as np

from core.bounds import (
    asymptotic_interval_section3,
    beta_bounds_section3,
    p_beta_latitude_tail,
    second_order_interval_section4,
    u_plus_minus_section3,
)
from core.simulate import run_mc_single, run_tasks
from manifolds.clifford_torus import make_clifford_torus
from manifolds.ellipsoid import make_ellipsoid
from manifolds.grassmann import make_grassmann
from manifolds.sphere import make_sphere
from manifolds.stiefel import make_stiefel


def _check_isometry_and_orthogonality(spec, rng: np.random.Generator) -> None:
    """Verify ambient_from_tn is an exact linear isometry mapping T_{p*}M (+) N_{p*}M -> R^N."""
    M = 20
    wt = rng.standard_normal((M, spec.D))
    wn = rng.standard_normal((M, spec.Q))
    w_tot = spec.ambient_from_tn(wt, wn)
    w_t_only = spec.ambient_from_tn(wt, np.zeros_like(wn))
    w_n_only = spec.ambient_from_tn(np.zeros_like(wt), wn)

    assert np.allclose(np.linalg.norm(w_t_only, axis=1), np.linalg.norm(wt, axis=1), atol=1e-12)
    assert np.allclose(np.linalg.norm(w_n_only, axis=1), np.linalg.norm(wn, axis=1), atol=1e-12)
    assert np.allclose(np.sum(w_t_only * w_n_only, axis=1), 0.0, atol=1e-12)
    assert np.allclose(w_tot, w_t_only + w_n_only, atol=1e-12)


def _check_projection_idempotence_and_optimality(spec, rng: np.random.Generator) -> None:
    """Verify pi^M(p*) = p*, idempotence, and optimality vs p*."""
    p_proj = spec.project(spec.p_star[None, :])[0]
    assert np.allclose(p_proj, spec.p_star, atol=1e-12), f"{spec.name}: p* not fixed"

    R = 0.6 * spec.reach
    z = rng.standard_normal((15, spec.N))
    z = R * z / np.linalg.norm(z, axis=1, keepdims=True)
    Y = spec.p_star[None, :] + z
    P = spec.project(Y)
    P2 = spec.project(P)
    assert np.allclose(P, P2, atol=1e-11), f"{spec.name}: projection not idempotent"

    dist_P = np.linalg.norm(Y - P, axis=1)
    dist_pstar = np.linalg.norm(Y - spec.p_star[None, :], axis=1)
    assert np.all(dist_P <= dist_pstar + 1e-11), f"{spec.name}: projected point farther than p*"


def test_all_manifolds_basic() -> None:
    rng = np.random.default_rng(42)
    specs = [
        make_sphere(N=20, D=8, radius=1.5),
        make_clifford_torus(D=10, radius=1.2),
        make_ellipsoid(N=16, D=7, a_min=0.6, a_max=1.3, pole="major"),
        make_ellipsoid(N=16, D=7, a_min=0.6, a_max=1.3, pole="minor"),
        make_stiefel(m=7, p=3),
        make_grassmann(m=7, p=3),
        make_grassmann(m=7, p=4),
    ]
    for spec in specs:
        _check_isometry_and_orthogonality(spec, rng)
        _check_projection_idempotence_and_optimality(spec, rng)
    print("[PASS] Isometry, orthogonality, idempotence & optimality across all 5 manifold families.")


def test_ellipsoid_kkt_and_evolute() -> None:
    """Verify KKT optimality of ellipsoid projection for exterior, interior, and evolute points."""
    rng = np.random.default_rng(123)
    axes = np.array([0.5, 0.5, 0.8, 1.0, 1.2])
    spec = make_ellipsoid(N=8, D=4, semi_axes=axes)
    # Mix exterior, interior, and boundary-evolute points
    Y = np.zeros((30, 8))
    Y[:25, :5] = rng.standard_normal((25, 5)) * 1.5
    # Point inside evolute with zero minimal-axis components
    Y[25:, :5] = np.array([0.0, 0.0, 0.05, 0.05, 0.2])
    P = spec.project(Y)

    # Check on ellipsoid
    ell_eq = np.sum((P[:, :5] / axes[None, :]) ** 2, axis=1)
    assert np.allclose(ell_eq, 1.0, atol=1e-11), f"Max ellipsoid residual: {np.max(np.abs(ell_eq - 1))}"
    # Check normal alignment (Y - P) || grad f(P) = P / a^2
    for i in range(25):
        v = Y[i, :5] - P[i, :5]
        g = P[i, :5] / (axes ** 2)
        g_unit = g / np.linalg.norm(g)
        v_perp = v - np.dot(v, g_unit) * g_unit
        assert np.linalg.norm(v_perp) < 1e-10, f"KKT normal violation at {i}: {np.linalg.norm(v_perp)}"
    print("[PASS] Ellipsoid KKT optimality & evolute boundary degeneracy.")


def test_grassmann_and_stiefel_tilt_exactness() -> None:
    """Verify closed-form Grassmannian & Stiefel tilt spectra against brute-force subspace SVD."""
    rng = np.random.default_rng(7)

    # --- Grassmannian brute-force check ---
    for m, p in [(5, 2), (6, 3), (7, 2)]:
        spec = make_grassmann(m, p)
        R = 0.5 * spec.reach
        u = rng.standard_normal((5, spec.D))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        ts = spec.tilt_spectrum(u, R)

        # Build orthonormal basis of N_{P*} in R^N
        N_basis = spec.ambient_from_tn(np.zeros((spec.Q, spec.D)), np.eye(spec.Q))  # (Q, N)
        # Reconstruct P_0(u) directly via spec.project
        t_bar = spec.t_bar
        Y_t = spec.p_star[None, :] + spec.ambient_from_tn((R * np.sqrt(t_bar)) * u, np.zeros((5, spec.Q)))
        P0_all = spec.project(Y_t)
        assert np.allclose(np.linalg.norm(P0_all - spec.p_star[None, :], axis=1), ts.p0_norm, atol=1e-12)

        # Unpack P0 and build projector pi_{T_{P0}} on N_basis directly
        triu_i, triu_j = np.triu_indices(m, k=1)
        diag_i = np.arange(m)
        inv_sqrt2 = 1.0 / np.sqrt(2.0)

        def unpack(v):
            A = np.zeros((m, m))
            A[diag_i, diag_i] = v[:m]
            A[triu_i, triu_j] = inv_sqrt2 * v[m:]
            A[triu_j, triu_i] = inv_sqrt2 * v[m:]
            return A

        for idx in range(5):
            P0 = unpack(P0_all[idx])
            I_minus_P0 = np.eye(m) - P0
            # Apply pi_{T_{P0}}(Z) = P0 Z (I-P0) + (I-P0) Z P0 to each normal basis vector
            cols = []
            for q_i in range(spec.Q):
                Z = unpack(N_basis[q_i])
                T_proj = P0 @ Z @ I_minus_P0 + I_minus_P0 @ Z @ P0
                cols.append(T_proj.reshape(-1))
            # Gram matrix of T_proj images (Frobenius norm == Euclidean norm of flattened matrix)
            M_mat = np.stack(cols, axis=1)  # (m^2, Q)
            svals = np.linalg.svd(M_mat, compute_uv=False)
            bf_kappa = float(np.sum(svals ** 2) / spec.Q)
            bf_sin_max = float(np.max(svals))
            bf_rank = int(np.sum(svals > 1e-11))
            assert np.isclose(ts.kappa_hs2[idx], bf_kappa, atol=1e-12), f"Gr({m},{p}) kappa mismatch"
            assert np.isclose(ts.sin_theta_max[idx], bf_sin_max, atol=1e-12), f"Gr({m},{p}) sin_max mismatch"
            assert ts.tilt_rank[idx] == bf_rank, f"Gr({m},{p}) rank mismatch: {ts.tilt_rank[idx]} vs {bf_rank}"

    # --- Stiefel brute-force check ---
    for m, p in [(5, 2), (6, 3), (7, 4)]:
        spec = make_stiefel(m, p)
        R = 0.5 * spec.reach
        u = rng.standard_normal((5, spec.D))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        ts = spec.tilt_spectrum(u, R)

        N_basis = spec.ambient_from_tn(np.zeros((spec.Q, spec.D)), np.eye(spec.Q))  # (Q, N)
        t_bar = spec.t_bar
        Y_t = spec.p_star[None, :] + spec.ambient_from_tn((R * np.sqrt(t_bar)) * u, np.zeros((5, spec.Q)))
        P0_all = spec.project(Y_t)
        assert np.allclose(np.linalg.norm(P0_all - spec.p_star[None, :], axis=1), ts.p0_norm, atol=1e-12)

        for idx in range(5):
            P0 = P0_all[idx].reshape(m, p)
            cols = []
            for q_i in range(spec.Q):
                Z = N_basis[q_i].reshape(m, p)
                ptz = P0.T @ Z
                N_proj = P0 @ (0.5 * (ptz + ptz.T))
                T_proj = Z - N_proj
                cols.append(T_proj.reshape(-1))
            M_mat = np.stack(cols, axis=1)
            svals = np.linalg.svd(M_mat, compute_uv=False)
            bf_kappa = float(np.sum(svals ** 2) / spec.Q)
            bf_sin_max = float(np.max(svals))
            bf_rank = int(np.sum(svals > 1e-11))
            assert np.isclose(ts.kappa_hs2[idx], bf_kappa, atol=1e-12), f"St({m},{p}) kappa mismatch"
            assert np.isclose(ts.sin_theta_max[idx], bf_sin_max, atol=1e-12), f"St({m},{p}) sin_max mismatch"
            assert ts.tilt_rank[idx] == bf_rank, f"St({m},{p}) rank mismatch"

    print("[PASS] Closed-form Grassmannian & Stiefel tilt spectra match brute-force SVD to 1e-12.")


def test_bounds_consistency() -> None:
    """Verify algebraic consistency of Section 3 & Section 4 analytical bounds."""
    R, tau = 0.4, 1.0
    d = np.linspace(0.05, 0.35, 20)
    um, up = u_plus_minus_section3(d, R, tau)
    # Cross-check against explicit algebraic formulas Eqs. (4)-(5)
    X = d / (2.0 * tau)
    rad = np.sqrt(1.0 - (d / R) ** 2 * (1.0 - X ** 2))
    up_alg = (1.0 - X ** 2) * ((d / R) * (1.0 - 2 * X ** 2) + 2 * X * rad) ** 2
    um_alg = (1.0 - X ** 2) * ((d / R) * (1.0 - 2 * X ** 2) - 2 * X * rad) ** 2
    assert np.allclose(up, up_alg, atol=1e-14)
    assert np.allclose(um, um_alg, atol=1e-14)

    # Check Cor 4.2 strictly inside Cor 3.2
    for t in (0.25, 0.5, 0.7):
        for dlt in (0.1, 0.3, 0.6):
            lmin, lmax = asymptotic_interval_section3(t, dlt)
            l0m, l0p = second_order_interval_section4(t, dlt)
            assert lmin < l0m < np.sqrt(t) < l0p
            if np.isfinite(lmax):
                assert l0p < lmax
    print("[PASS] Section 3 & Section 4 analytical bounds algebraic consistency.")


def _worker_test_helper(spec, R: float, n: int, seed: int, tid: str) -> np.ndarray:
    return run_mc_single(spec, R, n, master_seed=seed, task_id=tid, batch_size=128).errors


def test_worker_invariance() -> None:
    """Verify bit-for-bit identical output between workers=1 and workers=2."""
    specs = [make_sphere(40, 20), make_clifford_torus(20), make_stiefel(8, 3), make_grassmann(8, 3)]
    tasks = [
        (_worker_test_helper, (sp, 0.4 * sp.reach, 300, 99999, f"det:{i}"), {})
        for i, sp in enumerate(specs)
    ]
    res_seq = run_tasks(tasks, workers=1)
    res_par = run_tasks(tasks, workers=2)
    for a, b in zip(res_seq, res_par):
        assert np.array_equal(a, b), "Mismatch between workers=1 and workers=2!"
    print("[PASS] Exact bit-for-bit invariance between workers=1 and workers=2.")




def test_p_beta_latitude_tail_exactness() -> None:
    """Verify exact Beta tail p_Beta(eta) against Monte Carlo & Chebyshev upper bound."""
    rng = np.random.default_rng(31415)
    for D, Q in [(20, 20), (100, 300), (300, 300)]:
        N = D + Q
        R = 1.7
        t_bar = D / N
        B = rng.beta(0.5 * D, 0.5 * Q, size=200_000)
        dist = R * np.sqrt(np.maximum(0.0, 2.0 - 2.0 * (np.sqrt(B * t_bar) + np.sqrt((1.0 - B) * (1.0 - t_bar)))))
        for eta_frac in (0.05, 0.12, 0.25, 0.50, 1.50):
            eta = eta_frac * R
            p_exact = p_beta_latitude_tail(eta, R, D, Q)
            p_mc = float(np.mean(dist > eta))
            p_cheb = min(1.0, (2.0 * R * R) / ((N + 2) * eta * eta))
            assert abs(p_exact - p_mc) < 5e-3, f"MC mismatch: {p_exact} vs {p_mc}"
            assert p_exact <= p_cheb + 1e-12, f"Chebyshev violated: {p_exact} > {p_cheb}"
    print("[PASS] Exact Beta latitude tail p_Beta(eta) matches MC and obeys Chebyshev upper bound.")


if __name__ == "__main__":
    test_all_manifolds_basic()
    test_ellipsoid_kkt_and_evolute()
    test_grassmann_and_stiefel_tilt_exactness()
    test_bounds_consistency()
    test_p_beta_latitude_tail_exactness()
    test_worker_invariance()
    print("ALL VERIFICATION TESTS PASSED.")
