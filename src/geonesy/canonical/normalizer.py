"""Canonicalisation N by terminating conditional rewriting (innermost).

N(e) is computed as a sequence of local rewrite steps on the whole term so
that the history is replayable (``Provenance.restore``).  Guarantees that are
*tested* (tests/test_canonical.py): idempotence, semantic preservation at
the chosen level, equality of normal forms for expressions related by the
implemented rules.  No claim of completeness for arbitrary curve equality.
"""
from __future__ import annotations

import math
from typing import Iterable, Optional

import numpy as np

from ..core.expression import Expr, Join, Rev, to_curve
from ..core.provenance import Provenance, Step
from .rewrite import ALGEBRAIC, ALL_RULES, GEOMETRIC, LEVELS, Rule


def _find_redex(e: Expr, rules, maxlevel: int, under_slice: bool, normal: set, path=()):
    """Innermost-leftmost redex -> (path, rule, replacement) or None."""
    key = (e.id, under_slice)
    if key in normal:
        return None
    child_under = under_slice or e.op == "Slice"
    for i, a in enumerate(e.args):
        hit = _find_redex(a, rules, maxlevel, child_under, normal, path + (i,))
        if hit:
            return hit
    for r in rules:
        lv = LEVELS[r.level]
        if lv > maxlevel:
            continue
        if lv >= 1 and r.level == "path" and under_slice:
            continue  # path equivalence is not a congruence for Slice
        new = r.fn(e)
        if new is not None and new is not e:
            return path, r, new
    normal.add(key)
    return None


def normalize(e: Expr, level: str = "param", rules: Optional[Iterable[Rule]] = None,
              max_steps: int = 100000) -> tuple[Expr, Provenance]:
    # Strategy: two phases.  Phase 1 applies the purely algebraic rules to a
    # fixpoint (so that e.g. T^-1 o T is composed -- and cancels exactly --
    # BEFORE either transform is pushed into leaf parameters, which would
    # round twice).  Phase 2 applies all rules.  Both phases share one history.
    phases = [list(ALGEBRAIC), list(ALL_RULES)] if rules is None else [list(rules)]
    maxlevel = LEVELS[level]
    prov = Provenance()
    cur = e
    steps = 0
    for prules in phases:
        normal: set = set()
        while True:
            hit = _find_redex(cur, prules, maxlevel, False, normal)
            if hit is None:
                break
            path, rule, new = hit
            prov.steps.append(Step(rule.name, rule.level, path, cur.at(path), new))
            cur = cur.replace_at(path, new)
            steps += 1
            if steps > max_steps:
                raise RuntimeError("normalisation did not terminate within max_steps")
    return cur, prov


def N(e: Expr, level: str = "param") -> Expr:
    return normalize(e, level)[0]


def N_algebraic(e: Expr, level: str = "param") -> Expr:
    return normalize(e, level, ALGEBRAIC)[0]


# ---- orientation / closed-curve canonicalisation (unoriented path level) ---
def canonical_unoriented(e: Expr, level: str = "param") -> tuple[Expr, Provenance]:
    """Deterministic direction choice for direction-agnostic semantics.
    ``prov.reversed_flag`` keeps the information for oriented composition."""
    a, pa = normalize(e, level)
    b, pb = normalize(Rev(e), level)
    if b.id < a.id:
        pb.reversed_flag = True
        pb.steps.insert(0, Step("orient-reverse", "unoriented", (), e, Rev(e)))
        return b, pb
    return a, pa


def is_closed(e: Expr, tol: float = 1e-9) -> bool:
    c = to_curve(e)
    return bool(np.linalg.norm(np.asarray(c.start())[:2] - np.asarray(c.end())[:2]) <= tol) and c.length() > 0


def canonical_closed(e: Expr, level: str = "param", allow_reverse: bool = True) -> tuple[Expr, Provenance]:
    """Closed curves: quotient by start point (cyclic rotation of the part
    sequence) and optionally by traversal direction; a full circle becomes
    Arc(C, R, theta0=0, dtheta=+2pi).  Start points *inside* a primitive are
    not searched (only part boundaries) – documented incompleteness."""
    from ..core.expression import from_curve
    from ..geometry import Arc
    base, prov = normalize(e, level)
    if not is_closed(base):
        return base, prov
    if base.op == "Arc":
        c = to_curve(base)
        if abs(abs(c.dtheta) - 2 * math.pi) <= 1e-12:
            out = from_curve(Arc(c.C, c.R, 0.0, 2 * math.pi, c.radius if c.radius.key()[0] == "const" else c.radius))
            if c.radius.key()[0] == "const":
                prov.steps.append(Step("full-circle", "closed", (), base, out))
                return out, prov
        return base, prov
    if base.op != "Join":
        return base, prov
    cands = []
    parts = base.args
    n = len(parts)
    for rev in ((False, True) if allow_reverse else (False,)):
        seq = [N(Rev(p), level) for p in reversed(parts)] if rev else list(parts)
        for k in range(n):
            cand = N(Join(*(seq[k:] + seq[:k])), level)
            cands.append((cand.id, k, rev, cand))
    cid, k, rev, best = min(cands, key=lambda c: (c[0], c[1], c[2]))
    if best is not base:
        prov.steps.append(Step("closed-rotate", "closed", (), base, best))
        prov.rotation, prov.reversed_flag = k, rev
    return best, prov


# ---- explicitly approximate operations (never used by exact N) -------------
def quantize(e: Expr, eps: float) -> Expr:
    """Tolerance clustering of float parameters to a grid of pitch eps.
    APPROXIMATE: the result is not equivalent to e; use only for similarity
    bucketing, never to merge exact equivalence classes."""
    from ..core.backend import fkey

    def q(p):
        if isinstance(p, tuple):
            return tuple(q(x) for x in p)
        if isinstance(p, str):
            try:
                return fkey(round(float.fromhex(p) / eps) * eps)
            except ValueError:
                return p
        return p
    return Expr(e.op, tuple(quantize(a, eps) for a in e.args), q(e.params))


def approx_simplify(points: np.ndarray, eps: float, fit_fn) -> tuple:
    """N_eps(f) = argmin Complexity(g) s.t. Distance(f, g) <= eps, where the
    distance is always measured against the ORIGINAL observation ``points``.
    ``fit_fn(points, lam)`` -> list of candidates sorted by complexity having
    attributes (.complexity, .max_err).  Returns the simplest feasible one."""
    feas = [c for c in fit_fn(points) if c.max_err <= eps]
    return min(feas, key=lambda c: c.complexity) if feas else None
