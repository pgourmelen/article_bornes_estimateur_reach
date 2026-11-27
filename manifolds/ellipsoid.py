"""D-dimensional ellipsoid E(a_0, ..., a_D) embedded in R^{D+1} subset R^N."""

from __future__ import annotations

from functools import partial
import numpy as np
from core.spec import ManifoldSpec, TiltSpectrum


def _project_ellipsoid_batch(
    Z: np.ndarray, a: np.ndarray, tol: float = 1e-13, max_iter: int = 60
) -> np.ndarray:
    """Exact vectorized Euclidean projection onto {x in R^{D+1} : sum (x_j/a_j)^2 = 1}."""
    orig_shape = Z.shape
    Z2 = np.reshape(Z, (-1, a.shape[0])).astype(np.float64, copy=False)
    M, _ = Z2.shape
    a2 = a * a
    a_min2 = float(np.min(a2))
    min_mask = np.isclose(a2, a_min2, rtol=0.0, atol=1e-14 * a_min2)

    z2 = Z2 * Z2
    a2_z2 = a2[None, :] * z2
    g0 = np.sum(z2 / a2[None, :], axis=1) - 1.0

    z_min_norm2 = np.sum(z2[:, min_mask], axis=1)
    non_min = ~min_mask
    if np.any(non_min):
        denom_bdry = a2[non_min] - a_min2
        g_bdry = np.sum(a2_z2[:, non_min] / (denom_bdry[None, :] ** 2), axis=1) - 1.0
    else:
        g_bdry = np.full(M, -1.0)
    at_bdry = (z_min_norm2 <= 1e-30) & (g_bdry <= 0.0)

    X_out = np.zeros_like(Z2)

    if np.any(at_bdry):
        idx_b = np.where(at_bdry)[0]
        if np.any(non_min):
            X_out[np.ix_(idx_b, non_min)] = (
                a2[None, non_min] * Z2[np.ix_(idx_b, non_min)] / (a2[None, non_min] - a_min2)
            )
        rem = np.maximum(
            0.0, 1.0 - np.sum((X_out[idx_b][:, non_min] ** 2) / a2[None, non_min], axis=1)
        )
        first_min = int(np.where(min_mask)[0][0])
        X_out[idx_b, first_min] = np.sqrt(a_min2 * rem)

    reg = ~at_bdry
    if np.any(reg):
        Zr = Z2[reg]
        a2z2_r = a2_z2[reg]
        g0_r = g0[reg]
        zmin_r = z_min_norm2[reg]

        outside = g0_r >= 0.0
        lo = np.where(outside, 0.0, np.sqrt(a_min2 * zmin_r) - a_min2)
        hi = np.where(
            outside,
            np.sqrt(np.maximum(0.0, np.sum(a2z2_r, axis=1))) - a_min2 + 1e-12,
            0.0,
        )
        lo = np.maximum(lo, -a_min2 * (1.0 - 1e-15))
        mu = np.where(outside, 0.5 * hi, 0.5 * (lo + hi))

        for _ in range(max_iter):
            denom = a2[None, :] + mu[:, None]
            inv_d = 1.0 / denom
            inv_d2 = inv_d * inv_d
            g = np.sum(a2z2_r * inv_d2, axis=1) - 1.0
            lo = np.where(g > 0.0, mu, lo)
            hi = np.where(g < 0.0, mu, hi)
            if np.max(np.abs(g)) < tol and np.max(hi - lo) < tol * (1.0 + np.max(np.abs(mu))):
                break
            gp = -2.0 * np.sum(a2z2_r * inv_d2 * inv_d, axis=1)
            step = -g / np.where(gp != 0.0, gp, -1.0)
            mu_new = mu + step
            in_bracket = (mu_new > lo) & (mu_new < hi)
            mu = np.where(in_bracket, mu_new, 0.5 * (lo + hi))

        X_out[reg] = (a2[None, :] * Zr) / (a2[None, :] + mu[:, None])

    return np.reshape(X_out, orig_shape)


def _ellipsoid_project(Y: np.ndarray, *, D: int, axes: np.ndarray) -> np.ndarray:
    out = np.zeros_like(Y, dtype=np.float64)
    out[..., : D + 1] = _project_ellipsoid_batch(Y[..., : D + 1], axes)
    return out


def _ellipsoid_concat_tn(w_t: np.ndarray, w_n: np.ndarray) -> np.ndarray:
    return np.concatenate([w_t, w_n], axis=-1)


def _ellipsoid_tilt_spectrum(
    u: np.ndarray,
    R: float,
    *,
    N: int,
    D: int,
    Q: int,
    axes: np.ndarray,
    inv_a2: np.ndarray,
    p_star_sub: np.ndarray,
) -> TiltSpectrum:
    m = u.shape[0]
    t_bar = D / N
    Y_t = np.zeros((m, D + 1), dtype=np.float64)
    Y_t[:, :D] = (R * np.sqrt(t_bar)) * u
    Y_t[:, D] = axes[D]
    P0 = _project_ellipsoid_batch(Y_t, axes)
    p0_norm = np.linalg.norm(P0 - p_star_sub[None, :], axis=1)

    grad = P0 * inv_a2[None, :]
    grad_norm = np.linalg.norm(grad, axis=1)
    cos_theta = np.clip(np.abs(grad[:, D]) / grad_norm, 0.0, 1.0)
    sin_theta = np.sqrt(np.maximum(0.0, 1.0 - cos_theta * cos_theta))
    rank = (sin_theta > 1e-14).astype(np.int64)
    kappa_hs2 = (sin_theta * sin_theta) / Q
    return TiltSpectrum(
        p0_norm=p0_norm,
        sin_theta_max=sin_theta,
        tilt_rank=rank,
        kappa_hs2=kappa_hs2,
    )


def make_ellipsoid(
    N: int,
    D: int,
    *,
    a_min: float = 0.5,
    a_max: float = 1.0,
    pole: str = "major",
    profile: str = "bimodal",
    semi_axes: np.ndarray | None = None,
) -> ManifoldSpec:
    """Build D-dimensional ellipsoid in R^{D+1} subset R^N at major or minor pole."""
    Q = N - D
    if D < 1 or Q < 1:
        raise ValueError(f"Need D >= 1 and Q = N - D >= 1, got N={N}, D={D}.")
    if pole not in ("major", "minor"):
        raise ValueError(f"pole must be 'major' or 'minor', got {pole!r}.")

    if semi_axes is not None:
        axes = np.asarray(semi_axes, dtype=np.float64).copy()
        if axes.shape != (D + 1,):
            raise ValueError(f"semi_axes must have length D+1={D+1}, got {axes.shape}.")
        a_min = float(np.min(axes))
        a_max = float(np.max(axes))
    else:
        if not (0.0 < a_min <= a_max):
            raise ValueError(f"Require 0 < a_min <= a_max, got {a_min}, {a_max}.")
        if profile == "bimodal":
            n_small = D // 2
            tang_axes = np.concatenate([
                np.full(n_small, a_min, dtype=np.float64),
                np.full(D - n_small, a_max, dtype=np.float64),
            ])
        elif profile == "linear":
            tang_axes = np.linspace(a_min, a_max, D, dtype=np.float64)
        else:
            raise ValueError(f"Unknown profile {profile!r}.")
        pole_axis = a_max if pole == "major" else a_min
        if pole == "major" and not np.any(np.isclose(tang_axes, a_min)):
            tang_axes[0] = a_min
        if pole == "minor" and not np.any(np.isclose(tang_axes, a_max)):
            tang_axes[-1] = a_max
        axes = np.concatenate([tang_axes, np.array([pole_axis], dtype=np.float64)])

    reach = (a_min * a_min) / a_max
    p_star = np.zeros(N, dtype=np.float64)
    p_star[D] = axes[D]
    inv_a2 = 1.0 / (axes * axes)

    return ManifoldSpec(
        name=f"Ellipsoid(N={N},D={D},a_min={a_min:g},a_max={a_max:g},pole={pole})",
        N=N,
        D=D,
        Q=Q,
        reach=reach,
        p_star=p_star,
        project=partial(_ellipsoid_project, D=D, axes=axes),
        ambient_from_tn=_ellipsoid_concat_tn,
        tilt_spectrum=partial(
            _ellipsoid_tilt_spectrum,
            N=N,
            D=D,
            Q=Q,
            axes=axes,
            inv_a2=inv_a2,
            p_star_sub=p_star[: D + 1].copy(),
        ),
        medial_clearance=None,
        meta=(
            ("family", "ellipsoid"),
            ("a_min", a_min),
            ("a_max", a_max),
            ("pole", pole),
            ("profile", profile),
        ),
    )
