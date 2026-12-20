"""Join: partial, arc-length-proportional concatenation.

Semantics (defined on the *flattened* leaf sequence f_1..f_n, lengths L_i,
L = sum L_i, breakpoints b_i = (L_1+..+L_i)/L):

    Join(f_1..f_n)(t) = f_i((t - b_{i-1}) / (b_i - b_{i-1}))   for b_{i-1} <= t < b_i
    Join(...)(0) = f_1(0),   Join(...)(1) = f_n(1)

* Interior breakpoints are right-continuous (belong to the later part).
* Zero-length parts (Dots) occupy a parameter set of measure zero: they are
  only *parametrically* visible when first (t=0) or last (t=1), but they stay
  in ``parts`` / ``leaves`` (structure, provenance, support region).
* If L == 0 (all parts degenerate) every leaf gets an equal share 1/n.
* Radius may jump at breakpoints unless ``require_width`` is set.
* Because semantics are defined on the flattened leaf list, Join is
  associative *exactly* (not just up to reparameterisation).

Domain (ExactJoin): |pos(f(1)) - pos(g(0))| <= tol.  Otherwise JoinError.
Approximate variants never move observations silently:
  ApproximateJoin   – keeps both curves, records the gap (curve has a jump).
  EndpointProjection– returns NEW latent curves (similarity-moved endpoints).
  Bridge            – inserts an explicit Segment covering the gap.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from ..core.backend import backend_of, to_numpy
from ..geometry import generic
from .base import DerivedCurve, JoinError
from .transform import Similarity, Transformed, Translate


class Joined(DerivedCurve):
    def __init__(self, parts: Sequence[Any], gaps: Sequence[float] | None = None, kind: str = "exact"):
        if len(parts) < 1:
            raise JoinError("Join needs at least one part")
        self.parts = tuple(parts)
        self.kind = kind
        self.gaps = tuple(gaps) if gaps is not None else (0.0,) * (len(parts) - 1)
        self._leaves = None
        self._breaks = None

    # -- structure ----------------------------------------------------------
    def leaves(self) -> tuple:
        if self._leaves is None:
            out = []
            for p in self.parts:
                out.extend(p.leaves() if isinstance(p, Joined) else (p,))
            self._leaves = tuple(out)
        return self._leaves

    def breakpoints(self) -> np.ndarray:
        """b_0=0 <= b_1 <= ... <= b_n=1 over the flattened leaves."""
        if self._breaks is None:
            Ls = np.array([generic.length(l) for l in self.leaves()], dtype=float)
            tot = Ls.sum()
            if tot > 0:
                b = np.concatenate([[0.0], np.cumsum(Ls) / tot])
            else:
                b = np.linspace(0.0, 1.0, len(Ls) + 1)
            b[-1] = 1.0
            self._breaks = b
        return self._breaks

    # -- Curve interface ----------------------------------------------------
    def evaluate(self, t):
        B = backend_of(t)
        t = B.asarray(t)
        leaves, b = self.leaves(), self.breakpoints()
        n = len(leaves)
        out = None
        for i, leaf in enumerate(leaves):
            lo, hi = float(b[i]), float(b[i + 1])
            w = hi - lo
            if w > 0:
                local = B.clip((t - lo) / w, 0.0, 1.0)
                mask = (t >= lo) & (t < hi)
            else:
                local = B.zeros_like(t)
                mask = t != t  # all False; zero-length leaf, see below
            if i > 0:
                mask = mask & (t > 0.0)      # t = 0 belongs to the first leaf only
            if i < n - 1:
                mask = mask & (t < 1.0)      # t = 1 belongs to the last leaf only
            if i == 0:
                mask = mask | (t <= 0.0)
                local = B.where(t <= 0.0, B.zeros_like(t), local)
            if i == n - 1:
                mask = mask | (t >= 1.0)
                local = B.where(t >= 1.0, B.ones_like(t), local)
            val = leaf.evaluate(local)
            out = val if out is None else B.where(mask[..., None], val, out)
        return out

    def length(self):
        return float(sum(generic.length(l) for l in self.leaves()))

    def derivative(self, t, order: int = 1):
        """Piecewise derivative (numpy); at breakpoints the right derivative."""
        t = np.asarray(to_numpy(t), dtype=float)
        leaves, b = self.leaves(), self.breakpoints()
        out = np.zeros(t.shape + (2,))
        n = len(leaves)
        for i, leaf in enumerate(leaves):
            lo, hi = b[i], b[i + 1]
            w = hi - lo
            if w <= 0:
                continue
            mask = (t >= lo) & ((t < hi) | ((i == n - 1) & (t <= 1.0)))
            if not np.any(mask):
                continue
            local = np.clip((t - lo) / w, 0, 1)
            d = to_numpy(generic.derivative(leaf, local, order)) / w**order
            out = np.where(mask[..., None], d, out)
        return out

    def canonical_key(self):
        return ("Join", self.kind, tuple(p.canonical_key() for p in self.parts))


# ---------------------------------------------------------------------------
def endpoint_gap(f, g) -> float:
    a, b = to_numpy(f.end()), to_numpy(g.start())
    return float(np.linalg.norm(a[:2] - b[:2]))


def continuity_report(f, g) -> dict:
    """Residuals of optional join conditions (position, width, tangent, curvature)."""
    a, b = to_numpy(f.end()), to_numpy(g.start())
    tf, tg = generic.tangent(f, 1.0), generic.tangent(g, 0.0)
    rep = {
        "position": float(np.linalg.norm(a[:2] - b[:2])),
        "width": float(abs(a[2] - b[2])),
        "tangent": float(abs(tf[0] * tg[1] - tf[1] * tg[0])) if (np.any(tf) and np.any(tg)) else float("nan"),
        "tangent_dot": float(tf @ tg),
    }
    try:
        rep["curvature"] = float(abs(generic.curvature(f, 1.0) - generic.curvature(g, 0.0)))
    except Exception:
        rep["curvature"] = float("nan")
    return rep


def join(*curves, tol: float = 1e-9, require_width: bool = False,
         require_tangent: bool = False, require_curvature: bool = False, cont_tol: float = 1e-6) -> Joined:
    """ExactJoin.  ``tol`` is an absolute float-rounding guard in ink units."""
    if len(curves) < 2:
        raise JoinError("join needs >= 2 curves")
    for f, g in zip(curves[:-1], curves[1:]):
        rep = continuity_report(f, g)
        if not rep["position"] <= tol:
            raise JoinError(f"endpoint gap {rep['position']:.3g} > tol {tol:.3g}; "
                            "use approximate_join / endpoint_projection / bridge explicitly")
        if require_width and rep["width"] > cont_tol:
            raise JoinError(f"width discontinuity {rep['width']:.3g}")
        if require_tangent and not (rep["tangent"] <= cont_tol and rep["tangent_dot"] > 0):
            raise JoinError(f"tangent discontinuity {rep['tangent']:.3g}")
        if require_curvature and not rep["curvature"] <= cont_tol:
            raise JoinError(f"curvature discontinuity {rep['curvature']:.3g}")
    return Joined(curves)


def approximate_join(*curves, eps: float) -> Joined:
    """Concatenate with recorded gaps <= eps.  Nothing is moved; the result
    has jump discontinuities of the recorded sizes at the breakpoints and its
    length excludes the gaps."""
    gaps = [endpoint_gap(f, g) for f, g in zip(curves[:-1], curves[1:])]
    if any(not g <= eps for g in gaps):
        raise JoinError(f"gap {max(gaps):.3g} exceeds eps {eps:.3g}")
    return Joined(curves, gaps=gaps, kind="approx")


def endpoint_projection(f, g):
    """Min-change projection of the two endpoints onto {a' = b'}: a'=b'=(a+b)/2.

    Returns (f', g', info).  f', g' are NEW latent curves obtained by the
    unique orientation-preserving similarity that keeps the far endpoint fixed
    and moves the near endpoint to the midpoint (generic in the curve type).
    Curves whose two endpoints coincide (closed / zero chord) are translated
    instead.  The originals are untouched."""
    fs, fe = to_numpy(f.start())[:2], to_numpy(f.end())[:2]
    gs, ge = to_numpy(g.start())[:2], to_numpy(g.end())[:2]
    m = (fe + gs) / 2

    def move(c, fixed, old, new):
        if np.linalg.norm(old - fixed) < 1e-12 or np.linalg.norm(new - fixed) < 1e-12:
            d = new - old
            return Transformed(Translate(d[0], d[1]), c)
        return Transformed(Similarity.from_two_points(fixed, old, fixed, new), c)

    f2 = move(f, fs, fe, m) if np.linalg.norm(fe - m) > 0 else f
    g2 = move(g, ge, gs, m) if np.linalg.norm(gs - m) > 0 else g
    info = {"gap": float(np.linalg.norm(fe - gs)), "midpoint": m, "type": "geometric_projection"}
    return f2, g2, info


def bridge(f, g) -> Joined:
    """Join(f, Segment(f(1), g(0)), g) with linearly interpolated radius.
    The bridge segment is an explicit hypothesised object, not observed ink."""
    from ..geometry.radius import LinearRadius
    from ..geometry.segment import Segment
    a, b = to_numpy(f.end()), to_numpy(g.start())
    seg = Segment(a[:2], b[:2], LinearRadius(a[2], b[2], "default"))
    return Joined((f, seg, g), kind="bridge")
