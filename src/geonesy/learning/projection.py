"""Type C – geometric projection: among all states satisfying the target,
take the one closest to the current latent state.

    B_f(y*, x) = argmin_z D(z, x)   s.t.   f(z) = y*

Observations are never projected – only latent model states.
"""
from __future__ import annotations

import numpy as np


def project_affine(x, A, b, W=None):
    """argmin_z (z-x)^T W (z-x)  s.t.  A z = b   (W SPD, default I).

    z = x - W^{-1} A^T (A W^{-1} A^T)^+ (A x - b); solved with lstsq (no
    explicit inverse)."""
    x, A, b = np.asarray(x, float), np.atleast_2d(A), np.atleast_1d(b)
    if W is None:
        lam, *_ = np.linalg.lstsq(A @ A.T, A @ x - b, rcond=None)
        return x - A.T @ lam
    WiAt = np.linalg.solve(W, A.T)
    lam, *_ = np.linalg.lstsq(A @ WiAt, A @ x - b, rcond=None)
    return x - WiAt @ lam


def project_endpoints(a, b):
    """min |a'-a|^2 + |b'-b|^2  s.t. a' = b'   ->   a' = b' = (a+b)/2."""
    m = (np.asarray(a, float) + np.asarray(b, float)) / 2
    return m, m.copy()


def project_nonlinear(x, c, jac, iters: int = 50, tol: float = 1e-10):
    """Min-change projection onto {z | c(z) = 0} by sequential linearisation:

        z_{k+1} = x - J^T (J J^T)^+ (c(z_k) + J (x - z_k)),   J = jac(z_k)

    (the exact minimiser of |z-x|^2 on the linearised constraint).  Local
    convergence only; returns (z, info)."""
    x = np.asarray(x, float)
    z = x.copy()
    for k in range(iters):
        cz = np.atleast_1d(c(z))
        J = np.atleast_2d(jac(z))
        lam, *_ = np.linalg.lstsq(J @ J.T, cz + J @ (x - z), rcond=None)
        z_new = x - J.T @ lam
        if np.linalg.norm(z_new - z) < tol:
            z = z_new
            break
        z = z_new
    return z, {"iterations": k + 1, "residual": float(np.linalg.norm(np.atleast_1d(c(z)))),
               "change": float(np.linalg.norm(z - x))}


def numeric_jacobian(f, x, h: float = 1e-6):
    x = np.asarray(x, float)
    f0 = np.atleast_1d(f(x))
    J = np.zeros((f0.size, x.size))
    for i in range(x.size):
        e = np.zeros_like(x)
        e[i] = h
        J[:, i] = (np.atleast_1d(f(x + e)) - np.atleast_1d(f(x - e))) / (2 * h)
    return J
