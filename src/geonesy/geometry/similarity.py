"""Geometric similarity modules; each invariance is an explicit switch.

D(f,g) = w_pos D_position + w_shape D_centerline + w_angle D_orientation
       + w_width D_radius + w_topo D_topology
Rotation invariance is OFF by default (6 vs 9).  Width terms are skipped
automatically (and reported) when either radius status is "unknown".
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.backend import to_numpy
from . import generic
from .arclength import arc_length_param


def chamfer(P, Q) -> float:
    """Symmetric Chamfer distance between point sets (mean of both directions)."""
    P, Q = np.asarray(P, float), np.asarray(Q, float)
    D = np.linalg.norm(P[:, None] - Q[None], axis=-1)
    return float(0.5 * (D.min(1).mean() + D.min(0).mean()))


def _al_samples(c, n):
    return to_numpy(arc_length_param(c).evaluate(np.linspace(0, 1, n)))


def normalise_points(P, translation=True, scale=True):
    P = np.asarray(P, float).copy()
    if translation:
        P -= P.mean(0)
    if scale:
        s = np.sqrt((P ** 2).sum(1).mean())
        if s > 0:
            P /= s
    return P


def aligned_curve_distance(f, g, n=32, translation=True, scale=True, reversal=False, rotation=False) -> float:
    """RMS distance between arc-length-aligned samples after the requested
    normalisations.  rotation=True solves the optimal rotation (Procrustes)."""
    A = normalise_points(_al_samples(f, n)[:, :2], translation, scale)
    best = np.inf
    for rev in ((False, True) if reversal else (False,)):
        B = normalise_points(_al_samples(g, n)[:, :2], translation, scale)
        if rev:
            B = B[::-1]
        if rotation:
            H = B.T @ A
            U, _, Vt = np.linalg.svd(H)
            Rm = U @ np.diag([1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
            B = B @ Rm
        best = min(best, float(np.sqrt(((A - B) ** 2).sum(1).mean())))
    return best


def orientation_distance(f, g, n=32, reversal=False) -> float:
    """Mean angle (rad) between arc-length-aligned unit tangents."""
    ts = np.linspace(0.02, 0.98, n)
    a = generic.tangent(arc_length_param(f), ts)
    b = generic.tangent(arc_length_param(g), ts)
    def d(x, y):
        return float(np.mean(np.arccos(np.clip((x * y).sum(1), -1, 1))))
    return min(d(a, b), d(a, -b[::-1])) if reversal else d(a, b)


def endpoint_distance(f, g, reversal=False) -> float:
    a0, a1 = to_numpy(f.start())[:2], to_numpy(f.end())[:2]
    b0, b1 = to_numpy(g.start())[:2], to_numpy(g.end())[:2]
    d = np.linalg.norm(a0 - b0) + np.linalg.norm(a1 - b1)
    if reversal:
        d = min(d, np.linalg.norm(a0 - b1) + np.linalg.norm(a1 - b0))
    return float(d / 2)


def width_profile_distance(f, g, n=32):
    """RMS difference of arc-length-aligned radius profiles; None if a width is unknown."""
    for c in (f, g):
        st = getattr(getattr(c, "radius", None), "status", "default")
        if st == "unknown":
            return None
    return float(np.sqrt(np.mean((_al_samples(f, n)[:, 2] - _al_samples(g, n)[:, 2]) ** 2)))


def parameter_distance(f, g):
    """Euclidean distance in parameter space; defined only for same-type
    primitives (returns None otherwise)."""
    ka, kb = f.canonical_key(), g.canonical_key()
    if ka[0] != kb[0]:
        return None
    def flat(k):
        out = []
        for x in k[1:-1]:
            if isinstance(x, tuple):
                out.extend(flat((None,) + x + (None,)))
            elif isinstance(x, str):
                out.append(float.fromhex(x))
        return out
    a, b = np.array(flat(ka)), np.array(flat(kb))
    return float(np.linalg.norm(a - b)) if a.shape == b.shape else None


def topology_signature(curves, n=33) -> tuple:
    """(n_components, n_closed, n_crossings, n_endpoint_contacts) of a set of curves."""
    from ..predicates.curves import Closed, EndpointTouch, Intersect
    cl, it, et = Closed(), Intersect(), EndpointTouch()
    ncl = sum(cl.holds(c) for c in curves if generic.length(c) > 0)
    cross = touch = 0
    for i in range(len(curves)):
        for j in range(i + 1, len(curves)):
            cross += len(it.crossings(curves[i], curves[j], n))
            touch += int(et.holds(curves[i], curves[j]))
    return (len(curves), int(ncl), cross, touch)


def topological_distance(A, B) -> float:
    return float(np.abs(np.array(topology_signature(A)) - np.array(topology_signature(B))).sum())


def reconstruction_coverage(curves, points, tol: float) -> dict:
    """Fraction of observed points within ``tol`` of some curve (recall) and
    fraction of curve samples within ``tol`` of some observation (precision)."""
    P = np.asarray(points, float)
    S = np.concatenate([_al_samples(c, 33)[:, :2] for c in curves])
    D = np.linalg.norm(P[:, None] - S[None], axis=-1)
    return {"recall": float((D.min(1) <= tol).mean()), "precision": float((D.min(0) <= tol).mean())}


def graph_matching_distance(A, B, n=16) -> float:
    """Assignment (Hungarian) cost between two sets of curves using the
    aligned curve distance (no normalisation) + unmatched penalty 1 each."""
    from scipy.optimize import linear_sum_assignment
    if not A or not B:
        return float(len(A) + len(B))
    C = np.array([[aligned_curve_distance(a, b, n, False, False, reversal=True) for b in B] for a in A])
    r, c = linear_sum_assignment(C)
    return float(C[r, c].sum() + abs(len(A) - len(B)))


@dataclass
class SimilarityWeights:
    w_pos: float = 1.0
    w_shape: float = 1.0
    w_angle: float = 0.5
    w_width: float = 0.0
    w_topo: float = 0.0


def combined_distance(f, g, w: SimilarityWeights = SimilarityWeights(), reversal=False, rotation=False) -> dict:
    parts = {
        "position": float(np.linalg.norm(_al_samples(f, 16)[:, :2].mean(0) - _al_samples(g, 16)[:, :2].mean(0))),
        "shape": aligned_curve_distance(f, g, reversal=reversal, rotation=rotation),
        "angle": orientation_distance(f, g, reversal=reversal),
    }
    wd = width_profile_distance(f, g) if w.w_width else None
    parts["width"] = wd if wd is not None else 0.0
    parts["topology"] = topological_distance([f], [g]) if w.w_topo else 0.0
    parts["total"] = (w.w_pos * parts["position"] + w.w_shape * parts["shape"] + w.w_angle * parts["angle"]
                      + w.w_width * parts["width"] + w.w_topo * parts["topology"])
    parts["width_used"] = wd is not None
    return parts
