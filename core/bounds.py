"""Analytical non-asymptotic and doubly asymptotic bounds (Sections 3 and 4)."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.special import betainc


@dataclass(frozen=True)
class Section3CDFResult:
    d: np.ndarray
    d_lim: float
    u_minus: np.ndarray
    u_plus: np.ndarray
    cdf_low: np.ndarray
    cdf_high: np.ndarray


def d_lim_section3(R: float, tau: float) -> float:
    """Grazing incidence threshold d_lim = 2*tau*sin(0.5*arctan(R/tau))."""
    return float(2.0 * tau * np.sin(0.5 * np.arctan(R / tau)))


def u_plus_minus_section3(
    d: np.ndarray | float, R: float, tau: float
) -> tuple[np.ndarray, np.ndarray]:
    """Compute bounding arguments u_-(d), u_+(d) from Theorem 3.1 / Prop. 3.3.

    Uses the exact trigonometric parametrization alpha_{max/min} = gamma +/- 2*beta
    with sin(beta) = d/(2*tau) and sin(gamma) = (d/R)*cos(beta), which coincides
    algebraically with Eqs. (4)-(5) on d <= d_lim and stays numerically stable.
    """
    d_arr = np.asarray(d, dtype=np.float64)
    if R >= tau:
        raise ValueError(f"Section 3 bounds require R < tau, got R={R}, tau={tau}.")
    X = d_arr / (2.0 * tau)
    valid = (d_arr > 0.0) & (d_arr <= R) & (X < 0.5)

    u_minus = np.full_like(d_arr, np.nan, dtype=np.float64)
    u_plus = np.full_like(d_arr, np.nan, dtype=np.float64)

    Xv = X[valid]
    dv = d_arr[valid]
    beta = np.arcsin(Xv)
    sin_gamma = np.clip((dv / R) * np.cos(beta), 0.0, 1.0)
    gamma = np.arcsin(sin_gamma)

    alpha_min = np.clip(gamma - 2.0 * beta, 0.0, 0.5 * np.pi)
    alpha_max = np.clip(gamma + 2.0 * beta, 0.0, 0.5 * np.pi)

    u_minus[valid] = np.sin(alpha_min) ** 2
    u_plus[valid] = np.sin(alpha_max) ** 2
    return u_minus, u_plus


def beta_bounds_section3(
    d: np.ndarray, R: float, tau: float, D: int, Q: int
) -> Section3CDFResult:
    """Evaluate non-asymptotic Beta sandwich bounds of Theorem 3.1."""
    d_arr = np.asarray(d, dtype=np.float64)
    d_lim = d_lim_section3(R, tau)
    u_minus, u_plus = u_plus_minus_section3(d_arr, R, tau)
    # Theorem 3.1 is valid on (0, min(d_max, d_lim)]; above d_lim, u_plus saturates at 1.
    cdf_low = np.where(np.isnan(u_minus), np.nan, betainc(0.5 * D, 0.5 * Q, u_minus))
    cdf_high = np.where(np.isnan(u_plus), np.nan, betainc(0.5 * D, 0.5 * Q, u_plus))
    return Section3CDFResult(
        d=d_arr,
        d_lim=d_lim,
        u_minus=u_minus,
        u_plus=u_plus,
        cdf_low=cdf_low,
        cdf_high=cdf_high,
    )


def asymptotic_interval_section3(
    t: float, delta: float
) -> tuple[float, float]:
    """Solve u_+(R*lambda_min) = t and u_-(R*lambda_max) = t (Corollary 3.2).

    Returns (lambda_min, lambda_max). If t exceeds u_-(R), lambda_max is NaN.
    """
    if not (0.0 < t < 1.0):
        raise ValueError(f"Expected t in (0, 1), got t={t}.")
    if not (0.0 < delta < 1.0):
        raise ValueError(f"Expected delta in (0, 1), got delta={delta}.")

    tau = 1.0
    R = delta
    d_lim = d_lim_section3(R, tau)
    lam_lim = d_lim / R

    def f_min(lam: float) -> float:
        _, up = u_plus_minus_section3(np.array([R * lam]), R, tau)
        return float(up[0]) - t

    def f_max(lam: float) -> float:
        um, _ = u_plus_minus_section3(np.array([R * lam]), R, tau)
        return float(um[0]) - t

    eps = 1e-12
    lam_min = float(brentq(f_min, eps, lam_lim, xtol=1e-12, rtol=1e-12))

    # Check if u_-(R) >= t so a root exists in (0, 1].
    if f_max(1.0 - eps) >= 0.0:
        lam_max = float(brentq(f_max, eps, 1.0 - eps, xtol=1e-12, rtol=1e-12))
    else:
        lam_max = float("nan")
    return lam_min, lam_max


def second_order_interval_section4(
    t: float, delta: float
) -> tuple[float, float]:
    """Explicit second-order endpoints [lambda_0^-, lambda_0^+] (Corollary 4.2 / 4.8).

    Valid for delta * sqrt(t) < 1 (covers both R < tau and intermediate regime).
    """
    if delta <= 0.0:
        raise ValueError(f"Expected delta > 0, got delta={delta}.")
    arg = delta * delta * t
    lam_minus = float(np.sqrt(2.0 * (1.0 - 1.0 / np.sqrt(1.0 + arg))) / delta)
    if arg < 1.0:
        lam_plus = float(np.sqrt(2.0 * (1.0 - np.sqrt(1.0 - arg))) / delta)
    else:
        lam_plus = float("nan")
    return lam_minus, lam_plus


def psi_polar_zone(zeta: np.ndarray, Q: int, k: np.ndarray | int) -> np.ndarray:
    """Polar-zone spherical measure Psi_{Q, k}(zeta) (Eq. 14 in Section 4)."""
    z = np.clip(np.asarray(zeta, dtype=np.float64), 0.0, 1.0)
    k_arr = np.broadcast_to(np.asarray(k, dtype=np.int64), z.shape)
    out = np.empty_like(z, dtype=np.float64)

    mask_zero = k_arr <= 0
    mask_full = k_arr >= Q
    mask_mid = (~mask_zero) & (~mask_full)

    out[mask_zero] = (z[mask_zero] == 0.0).astype(np.float64)
    out[mask_full] = (z[mask_full] <= 1.0).astype(np.float64)
    if np.any(mask_mid):
        km = k_arr[mask_mid]
        zm = z[mask_mid]
        out[mask_mid] = betainc(0.5 * (Q - km), 0.5 * km, 1.0 - zm * zm)
    return out


def directional_filter_phi(
    s: float,
    R: float,
    t_bar: float,
    Q: int,
    p0_norm: np.ndarray,
    sin_theta_max: np.ndarray,
    tilt_rank: np.ndarray,
    kappa_hs2: np.ndarray,
    scale_factor: float,
) -> np.ndarray:
    """Evaluate directional normal tail filter Phi(u; s) (Thm 4.1 or Thm 4.7).

    Parameters
    ----------
    scale_factor : float
        Equals sqrt(1 - t_bar) / (1 - Delta) for Theorem 4.1, or
        C_med(Delta, t_bar, rho) for Theorem 4.7.
    """
    diff = np.abs(s - p0_norm)
    phi = np.ones_like(p0_norm, dtype=np.float64)

    nonzero_diff = diff > 0.0
    zero_rank = (tilt_rank <= 0) & nonzero_diff
    phi[zero_rank] = 0.0

    active = (tilt_rank > 0) & nonzero_diff
    if np.any(active):
        denom_beta = R * scale_factor * sin_theta_max[active]
        zeta = np.where(denom_beta > 0.0, np.minimum(1.0, diff[active] / denom_beta), 1.0)
        psi_val = psi_polar_zone(zeta, Q, tilt_rank[active])
        markov_val = (R * scale_factor) ** 2 * kappa_hs2[active] / (diff[active] ** 2)
        phi[active] = np.minimum(1.0, np.minimum(psi_val, markov_val))
    return phi


def _eval_L_U_mean(
    s: float,
    R: float,
    t_bar: float,
    Q: int,
    p0_norm: np.ndarray,
    sin_theta_max: np.ndarray,
    tilt_rank: np.ndarray,
    kappa_hs2: np.ndarray,
    scale_factor: float,
) -> tuple[float, float]:
    phi = directional_filter_phi(
        s, R, t_bar, Q, p0_norm, sin_theta_max, tilt_rank, kappa_hs2, scale_factor
    )
    L_vals = np.where(s > p0_norm, 1.0 - phi, 0.0)
    U_vals = np.where(s >= p0_norm, 1.0, phi)
    return float(np.mean(L_vals)), float(np.mean(U_vals))


def refined_bounds_section4(
    d_grid: np.ndarray,
    R: float,
    tau: float,
    N: int,
    D: int,
    Q: int,
    p0_norm: np.ndarray,
    sin_theta_max: np.ndarray,
    tilt_rank: np.ndarray,
    kappa_hs2: np.ndarray,
    optimize_delta: bool = True,
    fixed_delta: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate non-asymptotic bounds of Theorem 4.1 on a distance grid.

    When optimize_delta=True, independently maximizes the lower bound and
    minimizes the upper bound over delta in (0, d) for each d in d_grid.
    """
    delta_ratio = R / tau
    if delta_ratio >= 1.0:
        raise ValueError(f"Theorem 4.1 requires R < tau, got Delta={delta_ratio}.")
    t_bar = D / N
    scale = np.sqrt(1.0 - t_bar) / (1.0 - delta_ratio)
    c_p = 2.0 * (R ** 2) / (((1.0 - delta_ratio) ** 2) * (N + 2))

    d_arr = np.asarray(d_grid, dtype=np.float64)
    cdf_low = np.zeros_like(d_arr)
    cdf_high = np.ones_like(d_arr)

    for idx, d in enumerate(d_arr):
        if d <= 0.0:
            cdf_low[idx] = 0.0
            cdf_high[idx] = 0.0
            continue

        def lower_of_delta(dl: float) -> float:
            p_dl = c_p / (dl * dl)
            if p_dl >= 1.0:
                return 0.0
            L_mean, _ = _eval_L_U_mean(
                d - dl, R, t_bar, Q, p0_norm, sin_theta_max, tilt_rank, kappa_hs2, scale
            )
            return max(0.0, L_mean - p_dl)

        def upper_of_delta(dl: float) -> float:
            p_dl = c_p / (dl * dl)
            if p_dl >= 1.0:
                return 1.0
            _, U_mean = _eval_L_U_mean(
                d + dl, R, t_bar, Q, p0_norm, sin_theta_max, tilt_rank, kappa_hs2, scale
            )
            return min(1.0, U_mean + p_dl)

        if not optimize_delta and fixed_delta is not None:
            dl = min(fixed_delta, 0.99 * d)
            cdf_low[idx] = lower_of_delta(dl)
            cdf_high[idx] = upper_of_delta(dl)
        else:
            # Coarse log-grid + local refinement for robustness against non-smoothness
            dl_min = max(1e-6 * R, np.sqrt(c_p) * 1.001)
            if dl_min < d:
                grid = np.geomspace(dl_min, 0.99 * d, 25)
                low_vals = np.array([lower_of_delta(float(g)) for g in grid])
                best_i = int(np.argmax(low_vals))
                a = grid[max(0, best_i - 1)]
                b = grid[min(len(grid) - 1, best_i + 1)]
                res_l = minimize_scalar(
                    lambda x: -lower_of_delta(float(x)), bounds=(a, b), method="bounded"
                )
                cdf_low[idx] = max(float(low_vals[best_i]), float(-res_l.fun))

                high_vals = np.array([upper_of_delta(float(g)) for g in grid])
                best_j = int(np.argmin(high_vals))
                a2 = grid[max(0, best_j - 1)]
                b2 = grid[min(len(grid) - 1, best_j + 1)]
                res_u = minimize_scalar(
                    lambda x: upper_of_delta(float(x)), bounds=(a2, b2), method="bounded"
                )
                cdf_high[idx] = min(float(high_vals[best_j]), float(res_u.fun))
            else:
                cdf_low[idx] = 0.0
                cdf_high[idx] = 1.0
    return cdf_low, cdf_high


def c_med_section4(delta: float, t_bar: float, R: float, rho: float) -> float:
    """Exponential Gronwall amplification constant C_med (Prop. 4.6)."""
    L_rho = 1.0 + R / rho
    return float((np.exp(L_rho * delta * np.sqrt(1.0 - t_bar)) - 1.0) / delta)


def p_lat_bound_section4(delta_margin: float, rho: float, R: float, N: int) -> float:
    """Localized critical-latitude error bound p_lat(delta, rho) (Eq. 27)."""
    term1 = 4.0 / (rho * rho)
    term2 = ((1.0 + 2.0 * R / rho) ** 2) / (delta_margin * delta_margin)
    return float((2.0 * R * R / (N + 2)) * max(term1, term2))


def clifford_pmed_exp_bound(D: int, delta: float) -> float:
    """Exponential decay bound on p_Med(tau/2) for Clifford torus (Prop. 4.9 item 2)."""
    return float((D * delta / np.sqrt(2.0)) * np.exp(-(D - 1.0) / (4.0 * delta * delta)))
