"""Type D – approximate inverses and layer-wise target propagation.

Local linearisation of y = F(x):   delta_x = (J^T J + lam I)^{-1} J^T delta_y
(damped Gauss-Newton / Levenberg-Marquardt), solved with a stable linear
solver.  ``propagate`` sends a top-level target down a chain of layers,
using for every layer the strongest available inverse (A > D) and recording
the type in a ``UsageLog``.  A layer-wise chain of minimum-change steps is
in general NOT the global minimum-change solution (docs/inverse_chain_rule.md
§3); ``global_gn_step`` is the reference it is compared against.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from .inverse import UsageLog
from .projection import numeric_jacobian


def gn_step(J, r, lam: float = 0.0):
    """argmin_d |J d + r|^2 + lam |d|^2  (r = F(x) - y*)."""
    J = np.atleast_2d(J)
    if lam == 0.0:
        d, *_ = np.linalg.lstsq(J, -r, rcond=None)      # = -pinv(J) r  (min-norm)
        return d
    n = J.shape[1]
    A = np.vstack([J, np.sqrt(lam) * np.eye(n)])
    b = np.concatenate([-r, np.zeros(n)])
    d, *_ = np.linalg.lstsq(A, b, rcond=None)           # QR/SVD based, no normal equations
    return d


@dataclass
class LMResult:
    x: np.ndarray
    loss: float
    iterations: int
    converged: bool
    history: list


def levenberg_marquardt(residual: Callable, x0, jac: Optional[Callable] = None, lam0: float = 1e-3,
                        max_iter: int = 200, tol: float = 1e-12, fixed_lam: Optional[float] = None) -> LMResult:
    """Minimise 0.5 |residual(x)|^2.  fixed_lam=0 gives the pure
    pseudo-inverse (undamped Gauss-Newton) iteration without safeguard."""
    x = np.asarray(x0, float).copy()
    jac = jac or (lambda z: numeric_jacobian(residual, z))
    r = residual(x)
    loss = 0.5 * float(r @ r)
    lam = lam0 if fixed_lam is None else fixed_lam
    hist = [loss]
    for it in range(1, max_iter + 1):
        J = jac(x)
        d = gn_step(J, r, lam)
        xn = x + d
        rn = residual(xn)
        ln = 0.5 * float(rn @ rn)
        if fixed_lam is not None:
            x, r, loss = xn, rn, ln
            hist.append(loss)
            if not np.isfinite(loss):
                return LMResult(x, loss, it, False, hist)
            if np.linalg.norm(d) <= tol * (1 + np.linalg.norm(x)) or loss <= tol:
                return LMResult(x, loss, it, True, hist)
            continue
        if np.isfinite(ln) and ln < loss:
            converged = (loss - ln) <= tol * max(1.0, loss)
            x, r, loss = xn, rn, ln
            lam = max(lam / 3, 1e-12)
            hist.append(loss)
            if converged or loss <= tol:
                return LMResult(x, loss, it, True, hist)
        else:
            lam *= 4
            hist.append(loss)
            if lam > 1e12:
                return LMResult(x, loss, it, True, hist)
    return LMResult(x, loss, max_iter, False, hist)


@dataclass
class Layer:
    """h_out = f(h_in).  ``inverse`` (if given) must be an exact inverse."""
    f: Callable
    inverse: Optional[Callable] = None
    jac: Optional[Callable] = None
    name: str = ""


def forward_chain(layers, x):
    hs = [np.asarray(x, float)]
    for L in layers:
        hs.append(np.asarray(L.f(hs[-1]), float))
    return hs


def propagate(layers, x, y_target, lam: float = 1e-6, log: Optional[UsageLog] = None, difference: bool = True):
    """Layer-wise targets t_K = y*, t_{i-1} = B_i(t_i; h_{i-1}).

    exact layers:  t_{i-1} = f_i^{-1}(t_i)
    others:        t_{i-1} = h_{i-1} + (J^T J + lam I)^{-1} J^T (t_i - h_i)
                   (a damped local inverse around the current activation =
                    the 'difference' correction of DTP when difference=True).
    Returns the list of targets [t_0, ..., t_K]."""
    hs = forward_chain(layers, x)
    ts = [None] * len(hs)
    ts[-1] = np.asarray(y_target, float)
    for i in range(len(layers) - 1, -1, -1):
        L = layers[i]
        if L.inverse is not None:
            ts[i] = np.asarray(L.inverse(ts[i + 1]), float)
            if log:
                log.use("A")
        else:
            J = L.jac(hs[i]) if L.jac else numeric_jacobian(L.f, hs[i])
            base = hs[i] if difference else np.zeros_like(hs[i])
            ts[i] = base + gn_step(J, -(ts[i + 1] - hs[i + 1]), lam)
            if log:
                log.use("D")
    return ts


def global_gn_step(layers, x, y_target, lam: float = 1e-6):
    """Reference: one damped GN step on the composed map (global minimum-change
    solution of the linearised problem)."""
    F = lambda z: forward_chain(layers, z)[-1]
    J = numeric_jacobian(F, x)
    return np.asarray(x, float) + gn_step(J, F(x) - np.asarray(y_target, float), lam)


# ---- linear study: (AB)^+ versus B^+ A^+ ---------------------------------------
def pinv_composition_gap(A, B) -> dict:
    """Compare (AB)^+ with B^+ A^+ and report the Greville conditions."""
    P1 = np.linalg.pinv(A @ B)
    P2 = np.linalg.pinv(B) @ np.linalg.pinv(A)
    Ap, Bp = np.linalg.pinv(A), np.linalg.pinv(B)
    # Greville (1966): (AB)^+ = B^+ A^+  iff  R(A^* A B) c R(B)  and  R(B B^* A^*) c R(A^*)
    PB = B @ Bp                      # projector onto R(B)
    PAs = Ap @ A                     # projector onto R(A^*)
    c1 = np.linalg.norm((np.eye(PB.shape[0]) - PB) @ (A.T @ A @ B))
    c2 = np.linalg.norm((np.eye(PAs.shape[0]) - PAs) @ (B @ B.T @ A.T))
    return {"gap": float(np.linalg.norm(P1 - P2)), "greville_1": float(c1), "greville_2": float(c2),
            "greville_holds": bool(c1 < 1e-9 and c2 < 1e-9)}


def layerwise_vs_global(mats: list, y) -> dict:
    """Solve (A_K ... A_1) x = y:  x_g = (prod)^+ y  versus the layer-wise
    chain x_l = A_1^+ ... A_K^+ y.  Reports residuals and norms."""
    prod = mats[0]
    for A in mats[1:]:
        prod = A @ prod
    xg = np.linalg.pinv(prod) @ y
    xl = y
    for A in reversed(mats):
        xl = np.linalg.pinv(A) @ xl
    rg, rl = np.linalg.norm(prod @ xg - y), np.linalg.norm(prod @ xl - y)
    return {"residual_global": float(rg), "residual_layerwise": float(rl), "norm_global": float(np.linalg.norm(xg)),
            "norm_layerwise": float(np.linalg.norm(xl)), "x_gap": float(np.linalg.norm(xg - xl))}


def reachable_propagation(mats: list, y) -> dict:
    """Layer-wise scheme that reproduces the GLOBAL minimum-norm least-squares
    solution (docs/inverse_chain_rule.md, Theorems 3.5 / 3.6):

      * the target of layer i is first projected onto the reachable subspace
        R(A_i ... A_1) (a basis is propagated forward once), and
      * the "minimal change" at each layer is measured in the metric induced
        by the upstream map, i.e. in input coordinates (min-norm coefficient
        vector c with z = (A_{i-1} ... A_1) c).

    Result: residual AND norm equal those of pinv(A_K ... A_1) y.  The price
    is that every layer carries the composed map to the input, so this is an
    exactness demonstration rather than a cheaper algorithm."""
    reach = [np.eye(mats[0].shape[1])]
    for A in mats:
        reach.append(A @ reach[-1])                     # basis (columns) of the reachable set after layer i
    prod = reach[-1]
    t = y
    for i in range(len(mats) - 1, -1, -1):
        R = reach[i + 1]
        t = R @ (np.linalg.pinv(R) @ t)                 # project target onto reachable subspace
        # solve A_i z = t with z restricted to the reachable subspace of the layer input
        Rin = reach[i]
        coef = np.linalg.pinv(mats[i] @ Rin) @ t
        t = Rin @ coef
    return {"x": t, "residual": float(np.linalg.norm(prod @ t - y)), "norm": float(np.linalg.norm(t))}
