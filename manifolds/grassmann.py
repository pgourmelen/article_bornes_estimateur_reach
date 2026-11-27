"""Grassmannian manifold Gr(m, p) embedded as rank-p projectors in Sym(m)."""

from __future__ import annotations

from functools import partial
import numpy as np
from core.spec import ManifoldSpec, TiltSpectrum

_SQRT2 = np.sqrt(2.0)
_INV_SQRT2 = 1.0 / _SQRT2


def _pack_sym(
    A: np.ndarray, N: int, diag_i: np.ndarray, triu_i: np.ndarray, triu_j: np.ndarray
) -> np.ndarray:
    batch_shape = A.shape[:-2]
    d_part = A[..., diag_i, diag_i]
    o_part = _SQRT2 * A[..., triu_i, triu_j]
    return np.concatenate([d_part, o_part], axis=-1).reshape(batch_shape + (N,))


def _unpack_sym(
    v: np.ndarray, m: int, diag_i: np.ndarray, triu_i: np.ndarray, triu_j: np.ndarray
) -> np.ndarray:
    batch_shape = v.shape[:-1]
    A = np.zeros(batch_shape + (m, m), dtype=np.float64)
    A[..., diag_i, diag_i] = v[..., :m]
    off = _INV_SQRT2 * v[..., m:]
    A[..., triu_i, triu_j] = off
    A[..., triu_j, triu_i] = off
    return A


def _grassmann_ambient_from_tn(
    w_t: np.ndarray,
    w_n: np.ndarray,
    *,
    m: int,
    p: int,
    q: int,
    N: int,
    diag_i: np.ndarray,
    triu_i: np.ndarray,
    triu_j: np.ndarray,
    s1_i: np.ndarray,
    s1_j: np.ndarray,
    s2_i: np.ndarray,
    s2_j: np.ndarray,
) -> np.ndarray:
    batch_shape = w_t.shape[:-1]
    A = np.zeros(batch_shape + (m, m), dtype=np.float64)
    B = _INV_SQRT2 * w_t.reshape(batch_shape + (p, q))
    A[..., :p, p:] = B
    A[..., p:, :p] = np.swapaxes(B, -1, -2)

    offset = 0
    A[..., np.arange(p), np.arange(p)] = w_n[..., offset : offset + p]
    offset += p
    n_s1_off = p * (p - 1) // 2
    if n_s1_off > 0:
        s1_off = _INV_SQRT2 * w_n[..., offset : offset + n_s1_off]
        A[..., s1_i, s1_j] = s1_off
        A[..., s1_j, s1_i] = s1_off
        offset += n_s1_off
    A[..., p + np.arange(q), p + np.arange(q)] = w_n[..., offset : offset + q]
    offset += q
    n_s2_off = q * (q - 1) // 2
    if n_s2_off > 0:
        s2_off = _INV_SQRT2 * w_n[..., offset : offset + n_s2_off]
        A[..., p + s2_i, p + s2_j] = s2_off
        A[..., p + s2_j, p + s2_i] = s2_off
    return _pack_sym(A, N, diag_i, triu_i, triu_j)


def _grassmann_project(
    Y: np.ndarray, *, m: int, p: int, N: int, diag_i: np.ndarray, triu_i: np.ndarray, triu_j: np.ndarray
) -> np.ndarray:
    batch_shape = Y.shape[:-1]
    Y_mat = _unpack_sym(Y, m, diag_i, triu_i, triu_j).reshape((-1, m, m))
    _, vecs = np.linalg.eigh(Y_mat)
    V_top = vecs[:, :, -p:]
    P_mat = np.matmul(V_top, np.swapaxes(V_top, 1, 2))
    return _pack_sym(P_mat, N, diag_i, triu_i, triu_j).reshape(batch_shape + (N,))


def _grassmann_medial_clearance(
    Y: np.ndarray, *, m: int, p: int, diag_i: np.ndarray, triu_i: np.ndarray, triu_j: np.ndarray
) -> np.ndarray:
    batch_shape = Y.shape[:-1]
    Y_mat = _unpack_sym(Y, m, diag_i, triu_i, triu_j).reshape((-1, m, m))
    evals = np.linalg.eigvalsh(Y_mat)
    gap = evals[:, m - p] - evals[:, m - p - 1]
    return (_INV_SQRT2 * gap).reshape(batch_shape)


def _grassmann_tilt_spectrum(
    u: np.ndarray, R: float, *, m: int, p: int, q: int, r: int, N: int, D: int, Q: int
) -> TiltSpectrum:
    n_dir = u.shape[0]
    t_bar = D / N
    delta = R * _SQRT2
    B = u.reshape((n_dir, p, q))
    sigma = np.linalg.svd(B, compute_uv=False)
    phi = 0.5 * np.arctan(delta * np.sqrt(t_bar) * sigma)
    sin_phi = np.sin(phi)
    sin2_phi = sin_phi * sin_phi

    p0_norm = np.sqrt(np.maximum(0.0, 2.0 * np.sum(sin2_phi, axis=1)))
    S = np.sum(sin2_phi, axis=1)
    sum_sin4 = np.sum(sin2_phi * sin2_phi, axis=1)
    sum_sin2_theta = (m + 2.0) * S - 2.0 * S * S - 2.0 * sum_sin4
    kappa_hs2 = np.maximum(0.0, sum_sin2_theta / Q)
    sin_th_max = np.sin(2.0 * phi[:, 0])

    ranks = np.empty(n_dir, dtype=np.int64)
    tol = 1e-12
    for idx in range(n_dir):
        ph = phi[idx]
        r_nz = int(np.sum(ph > tol))
        if r_nz == 0:
            ranks[idx] = 0
            continue
        rk = r_nz + (m - 2 * r) * r_nz
        for i in range(r):
            for j in range(i + 1, r):
                if np.sin(ph[i] + ph[j]) > tol:
                    rk += 1
                if abs(np.sin(ph[i] - ph[j])) > tol:
                    rk += 1
        ranks[idx] = rk

    return TiltSpectrum(
        p0_norm=p0_norm,
        sin_theta_max=sin_th_max,
        tilt_rank=ranks,
        kappa_hs2=kappa_hs2,
    )


def make_grassmann(m: int, p: int) -> ManifoldSpec:
    """Build Gr(m, p) = {P in Sym(m) : P^2 = P, tr(P) = p} in Sym(m)."""
    if not (1 <= p <= m - 1):
        raise ValueError(f"Need 1 <= p <= m-1, got m={m}, p={p}.")
    N = m * (m + 1) // 2
    D = p * (m - p)
    Q = N - D
    q = m - p
    r = min(p, q)

    triu_i, triu_j = np.triu_indices(m, k=1)
    diag_i = np.arange(m)
    s1_i, s1_j = np.triu_indices(p, k=1)
    s2_i, s2_j = np.triu_indices(q, k=1)

    P_star_mat = np.zeros((m, m), dtype=np.float64)
    P_star_mat[:p, :p] = np.eye(p)
    p_star = _pack_sym(P_star_mat, N, diag_i, triu_i, triu_j)

    return ManifoldSpec(
        name=f"Grassmann(m={m},p={p})",
        N=N,
        D=D,
        Q=Q,
        reach=_INV_SQRT2,
        p_star=p_star,
        project=partial(
            _grassmann_project, m=m, p=p, N=N, diag_i=diag_i, triu_i=triu_i, triu_j=triu_j
        ),
        ambient_from_tn=partial(
            _grassmann_ambient_from_tn,
            m=m,
            p=p,
            q=q,
            N=N,
            diag_i=diag_i,
            triu_i=triu_i,
            triu_j=triu_j,
            s1_i=s1_i,
            s1_j=s1_j,
            s2_i=s2_i,
            s2_j=s2_j,
        ),
        tilt_spectrum=partial(_grassmann_tilt_spectrum, m=m, p=p, q=q, r=r, N=N, D=D, Q=Q),
        medial_clearance=partial(
            _grassmann_medial_clearance, m=m, p=p, diag_i=diag_i, triu_i=triu_i, triu_j=triu_j
        ),
        meta=(("family", "grassmann"), ("m", m), ("p", p)),
    )
