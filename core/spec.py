"""Immutable geometric contract for embedded Riemannian submanifolds."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional
import numpy as np


@dataclass(frozen=True)
class TiltSpectrum:
    """Principal normal-tilt invariants at the tangent anchor p_0(u).

    Attributes
    ----------
    p0_norm : np.ndarray, shape (M,)
        Chordal norm ||p_0(u) - p*|| for each tangent direction u.
    sin_theta_max : np.ndarray, shape (M,)
        sin(theta_1(u)), largest principal angle between T_{p_0(u)}M and T_{p*}M.
    tilt_rank : np.ndarray, shape (M,), dtype=int
        Normal tilt rank k(u) = rank(pi_{T_{p_0(u)}M}|_{N_{p*}M}).
    kappa_hs2 : np.ndarray, shape (M,)
        Normalized Hilbert-Schmidt tilt energy (1/Q) * sum_i sin^2(theta_i(u)).
    """

    p0_norm: np.ndarray
    sin_theta_max: np.ndarray
    tilt_rank: np.ndarray
    kappa_hs2: np.ndarray


@dataclass(frozen=True)
class ManifoldSpec:
    """Pure-functional specification of a smooth embedded submanifold M in R^N.

    All ambient vectors are represented in an isometric Euclidean coordinate
    system of shape (..., N), so that standard Euclidean norms equal the
    intrinsic ambient metric (e.g., Frobenius norm on R^{m x p} or Sym(m)).
    """

    name: str
    # Ambient space's dimension
    N: int
    # Manifold's dimension
    D: int
    # Manifold's codimension
    Q: int
    # Manifold's reach (feature size)
    reach: float
    # Chosen reference point (of the manifold)
    p_star: np.ndarray  # shape (N,)
    project: Callable[[np.ndarray], np.ndarray]
    # Maps tangent/normal coordinates u in R^D, eta0 in R^Q to ambient displacement
    # w = y - p* in R^N (both arrays of shape (..., D) and (..., Q)).
    ambient_from_tn: Callable[[np.ndarray, np.ndarray], np.ndarray]
    # Computes exact principal tilt invariants at p_0(u) = pi^M(p* + R*sqrt(t_bar)*u)
    # for a batch of unit tangent coordinates u of shape (M, D).
    tilt_spectrum: Callable[[np.ndarray, float], TiltSpectrum]
    # Optional exact distance to closure of medial axis d_Sigma(y) for y shape (M, N).
    medial_clearance: Optional[Callable[[np.ndarray], np.ndarray]] = None
    # Optional metadata dictionary (e.g., semi-axes, pole, (m, p)).
    meta: tuple[tuple[str, object], ...] = ()

    @property
    def t_bar(self) -> float:
        """Exact dimension ratio D / N."""
        return self.D / self.N

    @property
    def t_beta_mode(self) -> float:
        """Beta mode cutoff (D - 2) / (N - 4) from Section 3."""
        if self.D <= 2 or self.N <= 4:
            return self.t_bar
        return (self.D - 2) / (self.N - 4)

    @property
    def signal_norm(self) -> float:
        """Euclidean norm ||p*|| of the reference signal."""
        return float(np.linalg.norm(self.p_star))

    @property
    def energy_curvature_coupling(self) -> float:
        """Dimensionless coupling factor gamma_M = ||p*|| / tau^M."""
        return self.signal_norm / self.reach
