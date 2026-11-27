"""D-dimensional hypersphere S^D(tau) embedded in R^{D+1} subset R^N."""

from __future__ import annotations

from functools import partial
import numpy as np
from core.spec import ManifoldSpec, TiltSpectrum


def _sphere_project(Y: np.ndarray, *, D: int, tau: float) -> np.ndarray:
    out = np.zeros_like(Y, dtype=np.float64)
    sub = Y[..., : D + 1]
    norms = np.linalg.norm(sub, axis=-1, keepdims=True)
    safe = np.where(norms > 0.0, norms, 1.0)
    proj_sub = tau * (sub / safe)
    zero_mask = norms[..., 0] == 0.0
    if np.any(zero_mask):
        proj_sub[zero_mask] = 0.0
        proj_sub[zero_mask, D] = tau
    out[..., : D + 1] = proj_sub
    return out


def _concat_tn(w_t: np.ndarray, w_n: np.ndarray) -> np.ndarray:
    return np.concatenate([w_t, w_n], axis=-1)


def _sphere_tilt_spectrum(
    u: np.ndarray, R: float, *, N: int, D: int, Q: int, tau: float
) -> TiltSpectrum:
    m = u.shape[0]
    t_bar = D / N
    delta = R / tau
    p0_val = R * np.sqrt(2.0 * (1.0 - 1.0 / np.sqrt(1.0 + delta * delta * t_bar))) / delta
    sin_th = (delta * np.sqrt(t_bar)) / np.sqrt(1.0 + delta * delta * t_bar)
    return TiltSpectrum(
        p0_norm=np.full(m, p0_val, dtype=np.float64),
        sin_theta_max=np.full(m, sin_th, dtype=np.float64),
        tilt_rank=np.ones(m, dtype=np.int64),
        kappa_hs2=np.full(m, (sin_th * sin_th) / Q, dtype=np.float64),
    )


def _sphere_medial_clearance(Y: np.ndarray, *, D: int) -> np.ndarray:
    return np.linalg.norm(Y[..., : D + 1], axis=-1)


def make_sphere(N: int, D: int, radius: float = 1.0) -> ManifoldSpec:
    """Build S^D(radius) in R^N with p* = radius * e_D."""
    Q = N - D
    if D < 1 or Q < 1:
        raise ValueError(f"Need D >= 1 and Q = N - D >= 1, got N={N}, D={D}.")
    tau = float(radius)
    p_star = np.zeros(N, dtype=np.float64)
    p_star[D] = tau

    return ManifoldSpec(
        name=f"Sphere(N={N},D={D},tau={tau:g})",
        N=N,
        D=D,
        Q=Q,
        reach=tau,
        p_star=p_star,
        project=partial(_sphere_project, D=D, tau=tau),
        ambient_from_tn=_concat_tn,
        tilt_spectrum=partial(_sphere_tilt_spectrum, N=N, D=D, Q=Q, tau=tau),
        medial_clearance=partial(_sphere_medial_clearance, D=D),
        meta=(("family", "sphere"), ("radius", tau)),
    )
