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


def p_beta_latitude_tail(eta: float, R: float, D: int, Q: int) -> float:
    """Exact critical-latitude deviation probability P(||y - y_c|| > eta).

    Since ||y - y_c(u, eta_0)|| = 2 * R * sin(|theta - theta_0| / 2) with
    B = sin^2(theta) ~ Beta(D/2, Q/2) and t_bar = sin^2(theta_0) = D/(D+Q),
    we have the exact closed-form Beta tail:
        p_Beta(eta) = 1 - I(sin^2(theta_+); D/2, Q/2) + I(sin^2(theta_-); D/2, Q/2),
    where theta_+/- = clip(theta_0 +/- 2*arcsin(min(1, eta/(2R))), 0, pi/2).
    """
    if eta <= 0.0:
        return 1.0
    if eta >= np.sqrt(2.0) * R:
        return 0.0
    t_bar = D / (D + Q)
    theta0 = float(np.arcsin(np.sqrt(t_bar)))
    dtheta = float(2.0 * np.arcsin(min(1.0, eta / (2.0 * R))))
    th_lo = max(0.0, theta0 - dtheta)
    th_hi = min(0.5 * np.pi, theta0 + dtheta)

    # Use beta reflection for the upper tail to avoid catastrophic cancellation near 1:
    # 1 - I(sin^2(th_hi); D/2, Q/2) = I(cos^2(th_hi); Q/2, D/2)
    upper_tail = 0.0 if th_hi >= 0.5 * np.pi else float(betainc(0.5 * Q, 0.5 * D, np.cos(th_hi) ** 2))
    lower_tail = 0.0 if th_lo <= 0.0 else float(betainc(0.5 * D, 0.5 * Q, np.sin(th_lo) ** 2))
    return float(min(1.0, max(0.0, upper_tail + lower_tail)))


def psi_polar_zone(zeta: np.ndarray, Q: int, k: np.ndarray | int) -> np.ndarray:
    """Polar-zone spherical measure Psi_{Q, k}(zeta) for zeta in [0, +inf]."""
    z = np.asarray(zeta, dtype=np.float64)
    k_arr = np.broadcast_to(np.asarray(k, dtype=np.int64), z.shape)
    out = np.zeros_like(z, dtype=np.float64)

    # Whenever zeta > 1 (including +inf), Psi_{Q, k}(zeta) = 0 for all k in {0..Q}.
    le1 = z <= 1.0
    if not np.any(le1):
        return out

    mask_zero = le1 & (k_arr <= 0)
    mask_full = le1 & (k_arr >= Q)
    mask_mid = le1 & (k_arr > 0) & (k_arr < Q)

    if np.any(mask_zero):
        out[mask_zero] = (z[mask_zero] == 0.0).astype(np.float64)
    if np.any(mask_full):
        out[mask_full] = 1.0
    if np.any(mask_mid):
        km = k_arr[mask_mid]
        zm = z[mask_mid]
        arg = np.maximum(0.0, 1.0 - zm * zm)
        out[mask_mid] = betainc(0.5 * (Q - km), 0.5 * km, arg)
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
    """Evaluate directional normal tail filter Phi(u; s) (Thm 4.1 or Thm 4.7)."""
    diff = np.abs(s - p0_norm)
    # Convention: whenever s == ||p_0(u)||, zeta = 0 and Phi = 1.
    phi = np.ones_like(p0_norm, dtype=np.float64)

    nonzero_diff = diff > 0.0
    # Convention: whenever k(u) = 0 and s != ||p_0(u)||, zeta = +inf and Phi = 0.
    zero_rank = (tilt_rank <= 0) & nonzero_diff
    phi[zero_rank] = 0.0

    active = (tilt_rank > 0) & nonzero_diff
    if np.any(active):
        denom_beta = R * scale_factor * sin_theta_max[active]
        zeta = np.where(denom_beta > 0.0, diff[active] / denom_beta, np.inf)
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
    tail_mode: str = "beta",
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate non-asymptotic bounds of Theorem 4.1 on a distance grid.

    Parameters
    ----------
    tail_mode : {"beta", "chebyshev"}
        "beta" uses the exact critical-latitude incomplete Beta tail p_Beta((1-Delta)*delta).
        "chebyshev" uses the algebraic Chebyshev upper bound 2*R^2 / ((1-Delta)^2*(N+2)*delta^2).
    """
    delta_ratio = R / tau
    if delta_ratio >= 1.0:
        raise ValueError(f"Theorem 4.1 requires R < tau, got Delta={delta_ratio}.")
    if tail_mode not in ("beta", "chebyshev"):
        raise ValueError(f"tail_mode must be 'beta' or 'chebyshev', got {tail_mode!r}.")

    t_bar = D / N
    scale = np.sqrt(1.0 - t_bar) / (1.0 - delta_ratio)
    c_p = 2.0 * (R ** 2) / (((1.0 - delta_ratio) ** 2) * (N + 2))

    def p_tail(dl: float) -> float:
        if tail_mode == "beta":
            return p_beta_latitude_tail((1.0 - delta_ratio) * dl, R, D, Q)
        return min(1.0, c_p / (dl * dl))

    d_arr = np.asarray(d_grid, dtype=np.float64)
    cdf_low = np.zeros_like(d_arr)
    cdf_high = np.ones_like(d_arr)

    p0_min = float(np.min(p0_norm))
    p0_max = float(np.max(p0_norm))

    for idx, d in enumerate(d_arr):
        if d <= 0.0:
            cdf_low[idx] = 0.0
            cdf_high[idx] = 0.0
            continue

        def lower_of_delta(dl: float) -> float:
            p_dl = p_tail(dl)
            if p_dl >= 1.0:
                return 0.0
            L_mean, _ = _eval_L_U_mean(
                d - dl, R, t_bar, Q, p0_norm, sin_theta_max, tilt_rank, kappa_hs2, scale
            )
            return max(0.0, L_mean - p_dl)

        def upper_of_delta(dl: float) -> float:
            p_dl = p_tail(dl)
            if p_dl >= 1.0:
                return 1.0
            _, U_mean = _eval_L_U_mean(
                d + dl, R, t_bar, Q, p0_norm, sin_theta_max, tilt_rank, kappa_hs2, scale
            )
            return min(1.0, U_mean + p_dl)

        if not optimize_delta and fixed_delta is not None:
            dl = min(fixed_delta, 0.999 * d)
            cdf_low[idx] = lower_of_delta(dl)
            cdf_high[idx] = upper_of_delta(dl)
        else:
            dl_hi = 0.999 * d
            if tail_mode == "chebyshev":
                dl_lo = max(1e-6 * R, np.sqrt(c_p) * 1.001)
                if dl_lo >= dl_hi:
                    cdf_low[idx] = 0.0
                    cdf_high[idx] = 1.0
                    continue
                grid = np.geomspace(dl_lo, dl_hi, 30)
            else:
                # For exact Beta tail, concentrate grid points both globally and near |d - p0|
                dl_lo = 1e-5 * R
                pts = [np.geomspace(dl_lo, dl_hi, 30), np.linspace(dl_lo, dl_hi, 25)]
                for target in (d - p0_max, d - p0_min, p0_min - d, p0_max - d):
                    if dl_lo < target < dl_hi:
                        pts.append(np.linspace(max(dl_lo, 0.5 * target), min(dl_hi, 0.999 * target), 15))
                grid = np.unique(np.concatenate(pts))

            low_vals = np.array([lower_of_delta(float(g)) for g in grid])
            best_i = int(np.argmax(low_vals))
            a = float(grid[max(0, best_i - 1)])
            b = float(grid[min(len(grid) - 1, best_i + 1)])
            if b > a:
                res_l = minimize_scalar(
                    lambda x: -lower_of_delta(float(x)), bounds=(a, b), method="bounded"
                )
                cdf_low[idx] = max(float(low_vals[best_i]), float(-res_l.fun))
            else:
                cdf_low[idx] = float(low_vals[best_i])

            high_vals = np.array([upper_of_delta(float(g)) for g in grid])
            best_j = int(np.argmin(high_vals))
            a2 = float(grid[max(0, best_j - 1)])
            b2 = float(grid[min(len(grid) - 1, best_j + 1)])
            if b2 > a2:
                res_u = minimize_scalar(
                    lambda x: upper_of_delta(float(x)), bounds=(a2, b2), method="bounded"
                )
                cdf_high[idx] = min(float(high_vals[best_j]), float(res_u.fun))
            else:
                cdf_high[idx] = float(high_vals[best_j])

    return cdf_low, cdf_high


def c_med_section4(delta: float, t_bar: float, R: float, rho: float) -> float:
    """Exponential Gronwall amplification constant C_med (Prop. 4.6)."""
    L_rho = 1.0 + R / rho
    return float((np.exp(L_rho * delta * np.sqrt(1.0 - t_bar)) - 1.0) / delta)


def p_lat_bound_section4(
    delta_margin: float,
    rho: float,
    R: float,
    D: int,
    Q: int,
    tail_mode: str = "beta",
) -> float:
    """Localized critical-latitude error bound p_lat(delta, rho) (Thm 4.7)."""
    eta_lat = min(0.5 * rho, delta_margin / (1.0 + 2.0 * R / rho))
    if tail_mode == "beta":
        return p_beta_latitude_tail(eta_lat, R, D, Q)
    N = D + Q
    return float(min(1.0, (2.0 * R * R) / ((N + 2) * eta_lat * eta_lat)))


def clifford_pmed_exp_bound(D: int, delta: float) -> float:
    """Exponential decay bound on p_Med(tau/2) for Clifford torus (Prop. 4.9 item 2)."""
    return float((D * delta / np.sqrt(2.0)) * np.exp(-(D - 1.0) / (4.0 * delta * delta)))
