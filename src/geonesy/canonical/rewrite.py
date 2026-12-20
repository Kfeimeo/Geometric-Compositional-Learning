"""Conditional rewrite rules with an explicit equivalence level.

Levels (coarser includes finer):
  param  – equal as parametric functions [0,1] -> R^2 x R>=0   (congruence for
           every curve operator: Rev, Slice, Join, Xform)
  path   – equal as oriented paths (up to monotone reparameterisation).
           Congruence for Rev, Join, Xform, Region; NOT for Slice (Slice reads
           the parameter).  Path rules are therefore disabled below a Slice.
  region – equal support regions S(f).  Congruence only for region operators.

``EXACT_TOL`` guards float rounding in *conditions* (e.g. collinearity); it is
not a similarity threshold.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from ..core.expression import LEAF_OPS, Expr, Join, Rev, Slice, Xform, _pt, from_curve, to_curve
from ..geometry import Arc, Bezier, Dot, Segment, concat_radius, radius_from_key
from ..geometry.radius import ConstantRadius
from ..operators.transform import Similarity, _wrap

EXACT_TOL = 1e-12
GEOM_LEAVES = ("Dot", "Seg", "Arc", "Bez")
f_ = float.fromhex


@dataclass(frozen=True)
class Rule:
    name: str
    level: str
    fn: Callable[[Expr], Optional[Expr]]


def _close(a, b, scale=1.0):
    return bool(np.all(np.abs(np.asarray(a) - np.asarray(b)) <= EXACT_TOL * max(1.0, scale)))


# ---- algebraic rules -------------------------------------------------------
def r_rev_rev(e):
    if e.op == "Rev" and e.args[0].op == "Rev":
        return e.args[0].args[0]


def r_join_flatten(e):
    if e.op == "Join":
        if len(e.args) == 1:
            return e.args[0]
        if any(a.op == "Join" for a in e.args):
            parts = []
            for a in e.args:
                parts.extend(a.args if a.op == "Join" else (a,))
            return Join(*parts)


def r_rev_join(e):
    if e.op == "Rev" and e.args[0].op == "Join":
        return Join(*[Rev(a) for a in reversed(e.args[0].args)])


def r_slice_full(e):
    if e.op == "Slice" and f_(e.params[0]) == 0.0 and f_(e.params[1]) == 1.0:
        return e.args[0]


def r_slice_slice(e):
    if e.op == "Slice" and e.args[0].op == "Slice":
        c, d = f_(e.params[0]), f_(e.params[1])
        a, b = f_(e.args[0].params[0]), f_(e.args[0].params[1])
        return Slice(e.args[0].args[0], a + (b - a) * c, a + (b - a) * d)


def r_slice_rev(e):
    # Slice(Rev f, a, b) = Rev(Slice(f, 1-b, 1-a))
    if e.op == "Slice" and e.args[0].op == "Rev":
        a, b = f_(e.params[0]), f_(e.params[1])
        return Rev(Slice(e.args[0].args[0], 1.0 - b, 1.0 - a))


def r_xform_compose(e):
    if e.op == "Xform" and e.args[0].op == "Xform":
        T1, T2 = Similarity.from_key(e.params), Similarity.from_key(e.args[0].params)
        return Xform(T1.compose(T2), e.args[0].args[0])


def r_xform_identity(e):
    if e.op == "Xform" and Similarity.from_key(e.params).is_identity():
        return e.args[0]


def r_xform_join(e):
    # valid because similarities scale all lengths uniformly (alpha preserved)
    if e.op == "Xform" and e.args[0].op == "Join":
        T = Similarity.from_key(e.params)
        return Join(*[Xform(T, a) for a in e.args[0].args])


def r_rev_xform(e):
    if e.op == "Rev" and e.args[0].op == "Xform":
        return Expr("Xform", (Rev(e.args[0].args[0]),), e.args[0].params)


def r_slice_xform(e):
    if e.op == "Slice" and e.args[0].op == "Xform":
        return Expr("Xform", (Expr("Slice", (e.args[0].args[0],), e.params),), e.args[0].params)


# ---- leaf push-downs (exact closed-form) ----------------------------------
def _rev_leaf(c):
    if isinstance(c, Dot):
        return Dot(c.p, c.radius.reverse())
    if isinstance(c, Segment):
        return Segment(c.B, c.A, c.radius.reverse())
    if isinstance(c, Arc):
        return Arc(c.C, c.R, c.theta0 + c.dtheta, -c.dtheta, c.radius.reverse())
    if isinstance(c, Bezier):
        return Bezier(c.P[::-1].copy(), c.radius.reverse())


def _slice_leaf(c, a, b):
    if a == b:
        v = c.evaluate(a)
        return Dot(v[:2], ConstantRadius(float(v[2]), c.radius.status))
    r = c.radius.slice(a, b)
    if isinstance(c, Dot):
        return Dot(c.p, r)
    if isinstance(c, Segment):
        return Segment(c.A + (c.B - c.A) * a, c.A + (c.B - c.A) * b, r)
    if isinstance(c, Arc):
        return Arc(c.C, c.R, c.theta0 + a * c.dtheta, (b - a) * c.dtheta, r)
    if isinstance(c, Bezier):
        return c.restricted(a, b)


def _xform_leaf(T: Similarity, c):
    r = c.radius.scale(T.s)
    ap = T.apply_points
    if isinstance(c, Dot):
        return Dot(ap(c.p), r)
    if isinstance(c, Segment):
        return Segment(ap(c.A), ap(c.B), r)
    if isinstance(c, Arc):
        th0 = (-c.theta0 if T.reflect else c.theta0) + T.theta
        return Arc(ap(c.C), T.s * c.R, th0, -c.dtheta if T.reflect else c.dtheta, r)
    if isinstance(c, Bezier):
        return Bezier(ap(c.P), r)


def r_rev_leaf(e):
    if e.op == "Rev" and e.args[0].op in GEOM_LEAVES:
        return from_curve(_rev_leaf(to_curve(e.args[0])))


def r_slice_leaf(e):
    if e.op == "Slice" and e.args[0].op in GEOM_LEAVES:
        return from_curve(_slice_leaf(to_curve(e.args[0]), f_(e.params[0]), f_(e.params[1])))


def r_xform_leaf(e):
    if e.op == "Xform" and e.args[0].op in GEOM_LEAVES:
        return from_curve(_xform_leaf(Similarity.from_key(e.params), to_curve(e.args[0])))


# ---- geometric simplification ---------------------------------------------
def r_degenerate(e):
    """Seg(A,A), Arc(R=0 or dth=0), Bez(all equal) -> Dot;  Bezier degree
    reduction when the curve is an exact degree elevation."""
    if e.op == "Seg" and e.params[0] == e.params[1]:
        return Expr("Dot", (), (e.params[0], e.params[2]))
    if e.op == "Arc" and (f_(e.params[1]) == 0.0 or f_(e.params[3]) == 0.0):
        c = to_curve(e)
        return from_curve(Dot(c.evaluate(0.0)[:2], c.radius))
    if e.op == "Bez":
        c = to_curve(e)
        P = c.P
        scale = float(np.abs(P).max())
        if _close(P, P[0], scale):
            return from_curve(Dot(P[0], c.radius))
        n = len(P) - 1
        if n == 1:
            return from_curve(Segment(P[0], P[1], c.radius))
        # try exact degree reduction n -> n-1 (forward and backward recursions agree)
        Q = np.zeros((n, 2))
        Q[0] = P[0]
        for i in range(1, n):
            Q[i] = (n * P[i] - i * Q[i - 1]) / (n - i)
        if _close(Q[n - 1], P[n], scale):
            return from_curve(Bezier(Q, c.radius))


def _seg_mergeable(a, b):
    A, B = _pt(a.params[0]), _pt(a.params[1])
    B2, C = _pt(b.params[0]), _pt(b.params[1])
    scale = max(np.abs(A).max(), np.abs(C).max(), 1.0)
    if not _close(B, B2, scale):
        return None
    u, v = B - A, C - B
    lu, lv = np.linalg.norm(u), np.linalg.norm(v)
    if lu == 0 or lv == 0:
        return None
    if abs(u[0] * v[1] - u[1] * v[0]) > EXACT_TOL * lu * lv or u @ v <= 0:
        return None
    alpha = lu / (lu + lv)
    r = concat_radius(radius_from_key(a.params[2]), radius_from_key(b.params[2]), alpha)
    return from_curve(Segment(A, C, r))


def _arc_mergeable(a, b):
    ca, cb = to_curve(a), to_curve(b)
    scale = max(np.abs(ca.C).max(), ca.R, 1.0)
    if not (_close(ca.C, cb.C, scale) and _close(ca.R, cb.R, scale)):
        return None
    if ca.dtheta * cb.dtheta <= 0:
        return None
    if abs(_wrap(ca.theta0 + ca.dtheta - cb.theta0)) > EXACT_TOL * 10:
        return None
    alpha = abs(ca.dtheta) / (abs(ca.dtheta) + abs(cb.dtheta))
    return from_curve(Arc(ca.C, ca.R, ca.theta0, ca.dtheta + cb.dtheta, concat_radius(ca.radius, cb.radius, alpha)))


def _merge_adjacent(e, test):
    if e.op != "Join":
        return None
    for i in range(len(e.args) - 1):
        m = test(e.args[i], e.args[i + 1])
        if m is not None:
            return Join(*e.args[:i], m, *e.args[i + 2:])


def r_seg_merge(e):
    return _merge_adjacent(e, lambda a, b: _seg_mergeable(a, b) if a.op == b.op == "Seg" else None)


def r_arc_merge(e):
    return _merge_adjacent(e, lambda a, b: _arc_mergeable(a, b) if a.op == b.op == "Arc" else None)


def r_join_drop_dot(e):
    """Drop an *interior* zero-length part when its disk is covered by the
    neighbouring endpoint radius (so parametric function AND support agree)."""
    if e.op != "Join" or len(e.args) < 3:
        return None
    for i in range(1, len(e.args) - 1):
        a = e.args[i]
        if a.op == "Dot":
            d = to_curve(a)
            rmax = float(np.max(d.radius(np.linspace(0, 1, 17))))
            rn = float(to_curve(e.args[i - 1]).evaluate(1.0)[2])
            if rmax <= rn:
                return Join(*e.args[:i], *e.args[i + 1:])


def r_adjacent_slices(e):
    """PATH level: Join(.., Slice(f,a,b), Slice(f,b,c), ..) ~ Slice(f,a,c)."""
    def test(x, y):
        if x.op == y.op == "Slice" and x.args[0] is y.args[0] and x.params[1] == y.params[0]:
            return Slice(x.args[0], f_(x.params[0]), f_(y.params[1]))
    return _merge_adjacent(e, test)


def _bez_mergeable(a, b):
    """PATH level: two Beziers that are consecutive de Casteljau pieces of one
    parent curve (split at u) -> the parent.  The parent is reconstructed by
    exact polynomial extrapolation of the left piece and verified against the
    right piece (EXACT_TOL-scaled float guard)."""
    from ..geometry.radius import bernstein_slice
    ca, cb = to_curve(a), to_curve(b)
    P, Q = ca.P, cb.P
    if len(P) != len(Q) or len(P) < 3:
        return None
    scale = max(float(np.abs(P).max()), float(np.abs(Q).max()), 1.0)
    if not _close(P[-1], Q[0], scale):
        return None
    l1, l2 = np.linalg.norm(P[-1] - P[-2]), np.linalg.norm(Q[1] - Q[0])
    if l1 == 0 or l2 == 0:
        return None
    u = l1 / (l1 + l2)
    parent = np.array(bernstein_slice([P[i] for i in range(len(P))], 0.0, 1.0 / u))
    right = np.array(bernstein_slice([parent[i] for i in range(len(parent))], u, 1.0))
    if not np.all(np.abs(right - Q) <= 1e3 * EXACT_TOL * scale):
        return None
    return from_curve(Bezier(parent, concat_radius(ca.radius, cb.radius, u)))


def r_bez_merge(e):
    return _merge_adjacent(e, lambda a, b: _bez_mergeable(a, b) if a.op == b.op == "Bez" else None)


def r_region_orient(e):
    """REGION level: S(f) = S(Rev f); pick the orientation with the smaller id."""
    if e.op == "Region" and e.args[0].op != "Join":
        from .normalizer import normalize
        x = e.args[0]
        y = normalize(Rev(x), "param")[0]
        if y.id < x.id:
            return Expr("Region", (y,))


# ---- region rules -----------------------------------------------------------
def _flat_sorted(e, op):
    if e.op != op:
        return None
    parts = []
    for a in e.args:
        parts.extend(a.args if a.op == op else (a,))
    uniq = sorted(set(parts))
    if len(uniq) == 1:
        return uniq[0]
    new = Expr(op, tuple(uniq))
    return None if new is e else new


def r_union_acI(e):
    return _flat_sorted(e, "Union")


def r_inter_acI(e):
    return _flat_sorted(e, "Inter")


def r_region_rev(e):
    if e.op == "Region" and e.args[0].op == "Rev":
        return Expr("Region", (e.args[0].args[0],))


def r_region_join(e):
    if e.op == "Region" and e.args[0].op == "Join":
        return Expr("Union", tuple(Expr("Region", (a,)) for a in e.args[0].args))


def r_group_sort(e):
    if e.op in ("UGroup", "MGroup"):
        parts = sorted(set(e.args)) if e.op == "UGroup" else sorted(e.args)
        new = Expr(e.op, tuple(parts))
        return None if new is e else new


ALGEBRAIC = [
    Rule("rev-rev", "param", r_rev_rev),
    Rule("join-flatten", "param", r_join_flatten),
    Rule("rev-join", "param", r_rev_join),
    Rule("slice-full", "param", r_slice_full),
    Rule("slice-slice", "param", r_slice_slice),
    Rule("slice-rev", "param", r_slice_rev),
    Rule("xform-compose", "param", r_xform_compose),
    Rule("xform-identity", "param", r_xform_identity),
    Rule("xform-join", "param", r_xform_join),
    Rule("rev-xform", "param", r_rev_xform),
    Rule("slice-xform", "param", r_slice_xform),
    Rule("union-ACI", "region", r_union_acI),
    Rule("inter-ACI", "region", r_inter_acI),
    Rule("group-sort", "param", r_group_sort),
]
GEOMETRIC = [
    Rule("rev-leaf", "param", r_rev_leaf),
    Rule("slice-leaf", "param", r_slice_leaf),
    Rule("xform-leaf", "param", r_xform_leaf),
    Rule("degenerate", "param", r_degenerate),
    Rule("seg-merge", "param", r_seg_merge),
    Rule("arc-merge", "param", r_arc_merge),
    Rule("join-drop-dot", "param", r_join_drop_dot),
    Rule("adjacent-slices", "path", r_adjacent_slices),
    Rule("bez-merge", "path", r_bez_merge),
    Rule("region-orient", "region", r_region_orient),
    Rule("region-rev", "region", r_region_rev),
    Rule("region-join", "region", r_region_join),
]
ALL_RULES = ALGEBRAIC + GEOMETRIC
LEVELS = {"param": 0, "path": 1, "region": 2}
