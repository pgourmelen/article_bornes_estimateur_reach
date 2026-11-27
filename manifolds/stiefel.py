"""Stiefel manifold St(m, p) = {X in R^{m x p} : X^T X = I_p}."""

from __future__ import annotations

from functools import partial
import numpy as np
from core.spec import ManifoldSpec, TiltSpectrum

_INV_SQRT2 = 1.0 / np.sqrt(2.0)


def _stiefel_unpack_tangent(
    w_t: np.ndarray, m: int, p: int, triu_i: np.ndarray, triu_j: np.ndarray
) -> np.ndarray:
    n_skew = p * (p - 1) // 2
    n_bot = (m - p) * p
    batch_shape = w_t.shape[:-1]
    M_out = np.zeros(batch_shape + (m, p), dtype=np.float64)
    if n_skew > 0:
        skew_vals = w_t[..., :n_skew] * _INV_SQRT2
        M_out[..., triu_i, triu_j] = skew_vals
        M_out[..., triu_j, triu_i] = -skew_vals
    if n_bot > 0:
        M_out[..., p:, :] = w_t[..., n_skew:].reshape(batch_shape + (m - p, p))
    return M_out


def _stiefel_unpack_normal(
    w_n: np.ndarray, m: int, p: int, diag_i: np.ndarray, triu_i: np.ndarray, triu_j: np.ndarray
) -> np.ndarray:
    n_skew = p * (p - 1) // 2
    batch_shape = w_n.shape[:-1]
    M_out = np.zeros(batch_shape + (m, p), dtype=np.float64)
    M_out[..., diag_i, diag_i] = w_n[..., :p]
    if n_skew > 0:
        sym_off = w_n[..., p:] * _INV_SQRT2
        M_out[..., triu_i, triu_j] = sym_off
        M_out[..., triu_j, triu_i] = sym_off
    return M_out


def _stiefel_ambient_from_tn(
    w_t: np.ndarray,
    w_n: np.ndarray,
    *,
    m: int,
    p: int,
    N: int,
    diag_i: np.ndarray,
    triu_i: np.ndarray,
    triu_j: np.ndarray,
) -> np.ndarray:
    W = _stiefel_unpack_tangent(w_t, m, p, triu_i, triu_j) + _stiefel_unpack_normal(
        w_n, m, p, diag_i, triu_i, triu_j
    )
    return W.reshape(w_t.shape[:-1] + (N,))


def _stiefel_project(Y: np.ndarray, *, m: int, p: int, N: int) -> np.ndarray:
    batch_shape = Y.shape[:-1]
    Y_mat = Y.reshape((-1, m, p))
    U, _, Vt = np.linalg.svd(Y_mat, full_matrices=False)
    P = np.matmul(U, Vt)
    return P.reshape(batch_shape + (N,))


def _stiefel_medial_clearance(Y: np.ndarray, *, m: int, p: int) -> np.ndarray:
    batch_shape = Y.shape[:-1]
    Y_mat = Y.reshape((-1, m, p))
    s = np.linalg.svd(Y_mat, compute_uv=False)
    return s[:, -1].reshape(batch_shape)


def _stiefel_tilt_spectrum(
    u: np.ndarray,
    R: float,
    *,
    m: int,
    p: int,
    N: int,
    D: int,
    Q: int,
    X_star: np.ndarray,
    triu_i: np.ndarray,
    triu_j: np.ndarray,
    sym_basis: np.ndarray,
) -> TiltSpectrum:
    n_dir = u.shape[0]
    t_bar = D / N
    U_mat = _stiefel_unpack_tangent(u, m, p, triu_i, triu_j)
    Y_t = X_star[None, :, :] + (R * np.sqrt(t_bar)) * U_mat
    U_svd, _, Vt_svd = np.linalg.svd(Y_t, full_matrices=False)
    P0 = np.matmul(U_svd, Vt_svd)

    p0_norm = np.linalg.norm((P0 - X_star[None, :, :]).reshape(n_dir, N), axis=1)
    C = P0[:, :p, :]

    c_frob2 = np.sum(C * C, axis=(1, 2))
    c_tr = np.trace(C, axis1=1, axis2=2)
    kappa_hs2 = np.maximum(
        0.0, 1.0 - ((p + 2.0) * c_frob2 + c_tr * c_tr) / (2.0 * p * (p + 1.0))
    )

    sin_th_max = np.empty(n_dir, dtype=np.float64)
    ranks = np.empty(n_dir, dtype=np.int64)
    for idx in range(n_dir):
        Ct = C[idx].T
        CS = np.matmul(Ct[None, :, :], sym_basis)
        M_sym = 0.5 * (CS + np.swapaxes(CS, 1, 2))
        M_flat = M_sym.reshape(Q, p * p)
        G = M_flat @ M_flat.T
        eigvals = np.linalg.eigvalsh(G)
        sin2 = np.clip(1.0 - eigvals, 0.0, 1.0)
        sin_th_max[idx] = float(np.sqrt(np.max(sin2)))
        ranks[idx] = int(np.sum(sin2 > 1e-12))

    return TiltSpectrum(
        p0_norm=p0_norm,
        sin_theta_max=sin_th_max,
        tilt_rank=ranks,
        kappa_hs2=kappa_hs2,
    )


def make_stiefel(m: int, p: int) -> ManifoldSpec:
    """Build St(m, p) embedded isometrically in R^{mp} (Frobenius metric)."""
    if not (1 <= p <= m):
        raise ValueError(f"Need 1 <= p <= m, got m={m}, p={p}.")
    N = m * p
    Q = p * (p + 1) // 2
    D = N - Q

    X_star = np.zeros((m, p), dtype=np.float64)
    X_star[:p, :p] = np.eye(p)
    p_star = X_star.reshape(N)

    triu_i, triu_j = np.triu_indices(p, k=1)
    diag_i = np.arange(p)

    sym_basis = np.zeros((Q, p, p), dtype=np.float64)
    for idx in range(p):
        sym_basis[idx, idx, idx] = 1.0
    for idx, (ii, jj) in enumerate(zip(triu_i, triu_j)):
        sym_basis[p + idx, ii, jj] = _INV_SQRT2
        sym_basis[p + idx, jj, ii] = _INV_SQRT2

    return ManifoldSpec(
        name=f"Stiefel(m={m},p={p})",
        N=N,
        D=D,
        Q=Q,
        reach=1.0,
        p_star=p_star,
        project=partial(_stiefel_project, m=m, p=p, N=N),
        ambient_from_tn=partial(
            _stiefel_ambient_from_tn, m=m, p=p, N=N, diag_i=diag_i, triu_i=triu_i, triu_j=triu_j
        ),
        tilt_spectrum=partial(
            _stiefel_tilt_spectrum,
            m=m,
            p=p,
            N=N,
            D=D,
            Q=Q,
            X_star=X_star,
            triu_i=triu_i,
            triu_j=triu_j,
            sym_basis=sym_basis,
        ),
        medial_clearance=partial(_stiefel_medial_clearance, m=m, p=p),
        meta=(("family", "stiefel"), ("m", m), ("p", p)),
    )
