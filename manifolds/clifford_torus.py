"""D-dimensional Clifford torus (S^1(tau))^D embedded in R^{2D}."""

from __future__ import annotations

from functools import partial
import numpy as np
from core.spec import ManifoldSpec, TiltSpectrum


def _torus_project(Y: np.ndarray, *, D: int, tau: float) -> np.ndarray:
    xt = Y[..., :D]
    xn = Y[..., D:]
    r = np.hypot(xt, xn)
    safe_r = np.where(r > 0.0, r, 1.0)
    pt = np.where(r > 0.0, tau * xt / safe_r, 0.0)
    pn = np.where(r > 0.0, tau * xn / safe_r, tau)
    return np.concatenate([pt, pn], axis=-1)


def _torus_concat_tn(w_t: np.ndarray, w_n: np.ndarray) -> np.ndarray:
    return np.concatenate([w_t, w_n], axis=-1)


def _torus_tilt_spectrum(u: np.ndarray, R: float, *, tau: float) -> TiltSpectrum:
    delta = R / tau
    z2 = 0.5 * (delta * delta) * (u * u)
    sin2_theta = z2 / (1.0 + z2)
    p0_norm2 = np.sum(2.0 * (tau * tau) * (1.0 - 1.0 / np.sqrt(1.0 + z2)), axis=1)
    sin_th_max = np.sqrt(np.max(sin2_theta, axis=1))
    rank = np.sum(np.abs(u) > 0.0, axis=1).astype(np.int64)
    kappa_hs2 = np.mean(sin2_theta, axis=1)
    return TiltSpectrum(
        p0_norm=np.sqrt(np.maximum(0.0, p0_norm2)),
        sin_theta_max=sin_th_max,
        tilt_rank=rank,
        kappa_hs2=kappa_hs2,
    )


def _torus_medial_clearance(Y: np.ndarray, *, D: int) -> np.ndarray:
    return np.min(np.hypot(Y[..., :D], Y[..., D:]), axis=-1)


def make_clifford_torus(D: int, radius: float = 1.0) -> ManifoldSpec:
    """Build (S^1(radius))^D in R^{2D} (N=2D, Q=D, t_bar=1/2)."""
    if D < 1:
        raise ValueError(f"Need D >= 1, got D={D}.")
    N = 2 * D
    Q = D
    tau = float(radius)
    p_star = np.zeros(N, dtype=np.float64)
    p_star[D:] = tau

    return ManifoldSpec(
        name=f"CliffordTorus(D={D},tau={tau:g})",
        N=N,
        D=D,
        Q=Q,
        reach=tau,
        p_star=p_star,
        project=partial(_torus_project, D=D, tau=tau),
        ambient_from_tn=_torus_concat_tn,
        tilt_spectrum=partial(_torus_tilt_spectrum, tau=tau),
        medial_clearance=partial(_torus_medial_clearance, D=D),
        meta=(("family", "clifford_torus"), ("radius", tau)),
    )
