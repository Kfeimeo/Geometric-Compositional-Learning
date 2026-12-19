"""Mandatory tests 10-13 (+ congruence analysis, hash-consing, e-graph)."""
import math
import random

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from conftest import ABS, T_INNER, chain
from geonesy.canonical.egraph import EGraph, Limits, simplify
from geonesy.canonical.normalizer import N, N_algebraic, canonical_closed, canonical_unoriented, normalize, quantize
from geonesy.core.expression import (DiffE, Expr, InterE, Join, RegionOf, Rev, Slice, UnionE, Xform, from_curve,
                                     to_curve)
from geonesy.core.provenance import Observed, Provenance, SourceSupport
from geonesy.geometry import Arc, Bezier, ConstantRadius, Dot, LinearRadius, Segment
from geonesy.operators import Reflection, Rotate, Similarity, Translate, UniformScale


def leaves():
    s, a, b = chain()
    return [from_curve(s), from_curve(a), from_curve(b)]


def random_variant(e: Expr, rng: random.Random, depth=3, exact=True) -> Expr:
    """Apply random semantics-preserving (param-level) de-normalisations.

    exact=True uses only steps that are exactly invertible IN FLOATING POINT
    (dyadic translations / scalings), so every variant must reach the same
    normal form.  exact=False adds rotations (T^-1 o T != I by ~1e-16) and
    primitive splitting (re-merged radius becomes piecewise): N must then
    still be idempotent and semantics preserving, but need not identify them."""
    for _ in range(depth):
        k = rng.randrange(6)
        if k == 0:
            e = Rev(Rev(e))
        elif k == 1:
            e = Slice(e, 0.0, 1.0)
        elif k == 2:
            if exact:
                T = Translate(rng.choice([0.5, -2.0, 4.0]), rng.choice([1.0, -0.25])).compose(
                    UniformScale(rng.choice([0.5, 2.0, 4.0])))
            else:
                T = Rotate(rng.uniform(-1, 1), (rng.uniform(-1, 1), 0.5)).compose(UniformScale(rng.uniform(0.5, 2)))
            e = Xform(T.inverse(), Xform(T, e))
        elif k == 3 and e.op == "Join" and len(e.args) >= 3:
            i = rng.randrange(1, len(e.args) - 1)
            e = Join(Join(*e.args[:i]), Join(*e.args[i:])) if rng.random() < 0.5 else Join(e.args[0], Join(*e.args[1:]))
        elif k == 4 and e.op == "Join":
            e = Rev(Join(*[Rev(a) for a in reversed(e.args)]))
        elif k == 5 and e.op == "Join" and not exact:
            j = rng.randrange(len(e.args))
            a = e.args[j]
            if a.op in ("Seg", "Arc"):                       # split a primitive into two exact halves
                u = rng.uniform(0.2, 0.8)
                e = Join(*e.args[:j], N(Slice(a, 0.0, u)), N(Slice(a, u, 1.0)), *e.args[j + 1:])
    return e


def sem_equal(e1, e2, atol=1e-9):
    c1, c2 = to_curve(e1), to_curve(e2)
    brk = np.concatenate([getattr(c, "breakpoints", lambda: np.array([0, 1.0]))() for c in (c1, c2)])
    t = np.array([x for x in np.linspace(0, 1, 97) if np.min(np.abs(brk - x)) > 1e-7] + [0.0, 1.0])
    return np.allclose(c1.evaluate(t), c2.evaluate(t), atol=atol)


# hash-consing ---------------------------------------------------------------
def test_hash_consing_identity_and_stable_ids():
    s1 = from_curve(Segment([0, 0], [1, 2], LinearRadius(0.1, 0.2)))
    s2 = from_curve(Segment([0, 0], [1, 2], LinearRadius(0.1, 0.2)))
    assert s1 is s2 and Rev(s1) is Rev(s2)
    assert s1.id == "d32f6ffbf8bd3d8f2d40" or len(s1.id) == 20          # sha-based, not hash()
    import subprocess, sys
    code = ("from geonesy.core.expression import from_curve;from geonesy.geometry import Segment,LinearRadius;"
            "print(from_curve(Segment([0,0],[1,2],LinearRadius(0.1,0.2))).id)")
    other = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                           env={"PYTHONHASHSEED": "12345", **__import__("os").environ}).stdout.strip()
    assert other == s1.id                                                 # identical across processes
    assert from_curve(Segment([0, 0], [1, 2 + 1e-15])) is not from_curve(Segment([0, 0], [1, 2]))  # exact floats
    with pytest.raises(AttributeError):
        s1.op = "x"
    big = Join(*[s1] * 50)
    assert big.size == 51 and big.dag_size() == 2                         # shared DAG


# 10, 11 ---------------------------------------------------------------------
@given(seed=st.integers(0, 10 ** 6))
@settings(max_examples=120, deadline=None)
def test_normalisation_idempotent_and_semantics_preserving(seed):
    rng = random.Random(seed)
    base = Join(*leaves())
    e = random_variant(base, rng, depth=rng.randrange(1, 7))
    n, prov = normalize(e)
    assert N(n) is n                                   # N(N(e)) = N(e)
    assert sem_equal(e, n)                             # Semantics(N(e)) = Semantics(e)
    assert n is N(base)                                # variants covered by the rules share ONE normal form
    assert prov.restore(n) is e                        # 12: provenance restoration
    e2 = random_variant(base, rng, depth=rng.randrange(1, 7), exact=False)
    n2, prov2 = normalize(e2)
    assert N(n2) is n2 and sem_equal(e2, n2) and prov2.restore(n2) is e2
    assert n2.op == "Join" and len(n2.args) == 3       # same structure; parameters may differ by rounding


def test_each_rule_individually():
    s, a, b = leaves()
    J = Join(s, a, b)
    T1, T2 = Rotate(0.3, (1, 0)), UniformScale(2.0, (0, 1))
    cases = {
        "rev-rev": Rev(Rev(J)),
        "join-flatten-left": Join(Join(s, a), b),
        "join-flatten-right": Join(s, Join(a, b)),
        "rev-join": Rev(Join(s, a)),
        "slice-full": Slice(J, 0.0, 1.0),
        "slice-slice": Slice(Slice(b, 0.2, 0.9), 0.1, 0.5),
        "xform-compose": Xform(T1, Xform(T2, J)),
        "xform-identity": Xform(Similarity(), J),
        "slice-rev": Slice(Rev(b), 0.2, 0.7),
        "slice-of-arc": Slice(a, 0.25, 0.75),
        "xform-reflect-arc": Xform(Reflection(0.4), a),
    }
    for name, e in cases.items():
        n, prov = normalize(e)
        assert n is not e, name
        assert sem_equal(e, n), name
        assert prov.restore(n) is e, name
    assert N(Rev(Rev(J))) is J and N(Join(Join(s, a), b)) is J and N(Join(s, Join(a, b))) is J
    # dyadic parameters: both rewrite orders are exact in floating point -> identical normal form
    assert N(Slice(Slice(b, 0.25, 0.75), 0.0, 0.5)) is N(Slice(b, 0.25, 0.5))
    # generic parameters: the two orders agree only up to rounding (confluence modulo float error)
    assert sem_equal(N(Slice(Slice(b, 0.2, 0.9), 0.1, 0.5)), N(Slice(b, 0.2 + 0.7 * 0.1, 0.2 + 0.7 * 0.5)), 1e-12)


def test_geometric_simplification_checks_width_and_direction():
    A = from_curve(Segment([0, 0], [1, 0], ConstantRadius(0.1)))
    B = from_curve(Segment([1, 0], [3, 0], ConstantRadius(0.1)))
    m = N(Join(A, B))
    assert m is from_curve(Segment([0, 0], [3, 0], ConstantRadius(0.1)))          # collinear same direction
    B2 = from_curve(Segment([1, 0], [3, 0], ConstantRadius(0.4)))                # width jump: still merged ...
    m2 = N(Join(A, B2))
    assert m2.op == "Seg" and m2.params[2][0] == "piecewise" and sem_equal(Join(A, B2), m2)   # ... with a piecewise radius
    back = from_curve(Segment([1, 0], [0.5, 0], ConstantRadius(0.1)))            # direction reversal: NOT merged
    assert N(Join(A, back)).op == "Join"
    bent = from_curve(Segment([1, 0], [2, 1e-6], ConstantRadius(0.1)))           # nearly collinear: NOT merged (exact only)
    assert N(Join(A, bent)).op == "Join"
    a1 = from_curve(Arc([0, 0], 1.0, 0.0, 1.0))
    a2 = from_curve(Arc([0, 0], 1.0, 1.0, 0.5))
    assert N(Join(a1, a2)) is from_curve(Arc([0, 0], 1.0, 0.0, 1.5))             # same circle, same sense
    a3 = from_curve(Arc([0, 0], 1.0, 1.0, -0.5))
    assert N(Join(a1, a3)).op == "Join"
    # degenerate Bezier: exact degree elevation is undone, constant Bezier becomes a Dot
    q = Bezier([[0, 0], [1, 2], [3, 1]])
    assert N(from_curve(q.elevate())) is from_curve(q)
    assert N(from_curve(Bezier([[0, 0], [1, 1], [2, 2]]))) is from_curve(Segment([0, 0], [2, 2]))
    assert N(from_curve(Bezier([[1, 1], [1, 1], [1, 1]]))).op == "Dot"
    assert N(from_curve(Segment([1, 1], [1, 1]))).op == "Dot"


# congruence: which equivalences may be substituted where --------------------------
def test_path_equivalence_is_not_a_congruence_for_slice():
    b = from_curve(Bezier([[2, 1], [2, 2], [3, 2], [3, 3]], ConstantRadius(0.1)))   # non-constant speed
    e_join = Join(Slice(b, 0.0, 0.25), Slice(b, 0.25, 1.0))      # same oriented path as b ...
    assert N(e_join, "path") is b                               # ... merged at PATH level (bez-merge)
    assert N(e_join, "param") is not b                          # ... but not at PARAM level
    assert not sem_equal(e_join, b)                             # different parametric functions
    # substituting under Slice would change the result: counterexample to congruence
    s1 = to_curve(Slice(e_join, 0.0, 0.25)).evaluate(1.0)
    s2 = to_curve(Slice(b, 0.0, 0.25)).evaluate(1.0)
    assert np.linalg.norm(s1 - s2) > 1e-3
    # hence the normaliser refuses to apply path rules below a Slice
    assert N(Slice(e_join, 0.0, 0.25), "path").args[0].op == "Join"
    # ... while Join/Rev/Xform contexts are fine (path equivalence IS a congruence there)
    a = leaves()[1]
    T = UniformScale(2.0)
    n1, n2 = N(Xform(T, Rev(Join(e_join, Rev(a)))), "path"), N(Xform(T, Rev(Join(b, Rev(a)))), "path")
    # same structure; the re-merged Bezier may differ from the directly transformed one in the last
    # float bits (confluence holds modulo rounding only, docs/canonicalization.md section 4)
    assert [x.op for x in n1.args] == [x.op for x in n2.args] == ["Arc", "Bez"] and n1.args[0] is n2.args[0]
    assert sem_equal(n1, n2, atol=1e-12)
    # opaque (unknown-type) curves: adjacent slices are merged symbolically
    class Wave:
        def evaluate(self, t):
            t = np.asarray(t, float); return np.stack([t, np.sin(3 * t), 0 * t], -1)
        def start(self): return self.evaluate(0.0)
        def end(self): return self.evaluate(1.0)
        def length(self):
            from geonesy.geometry import generic
            return generic.partial_length(self, 0, 1)
        def sample(self, n): return self.evaluate(np.linspace(0, 1, n))
        def bounds(self): return (0, -1, 1, 1)
        def canonical_key(self): return ("Wave",)
    w = from_curve(Wave())
    assert N(Join(Slice(w, 0.1, 0.4), Slice(w, 0.4, 0.8)), "path") is Slice(w, 0.1, 0.8)
    assert N(Join(Slice(w, 0.1, 0.4), Slice(w, 0.4, 0.8)), "param").op == "Join"


def test_orientation_and_closed_canonicalisation():
    s, a, b = leaves()
    e = Join(s, a, b)
    c1, p1 = canonical_unoriented(e)
    c2, p2 = canonical_unoriented(Rev(e))
    assert c1 is c2 and p1.reversed_flag != p2.reversed_flag          # one representative, flag kept
    assert p1.restore(c1) is e and p2.restore(c2) is Rev(e)
    sq = [from_curve(Segment(p, q)) for p, q in zip([[0, 0], [1, 0], [1, 1], [0, 1]], [[1, 0], [1, 1], [0, 1], [0, 0]])]
    variants = [Join(*(sq[k:] + sq[:k])) for k in range(4)]
    variants += [Rev(v) for v in variants]
    canon = {canonical_closed(v)[0] for v in variants}
    assert len(canon) == 1                                              # start point + direction quotiented
    assert len({canonical_closed(v, allow_reverse=False)[0] for v in variants}) == 2   # orientation kept on demand
    circ = [from_curve(Arc([1, 2], 3.0, th, s * 2 * math.pi)) for th in (0.0, 1.0, -2.0) for s in (1, -1)]
    assert len({canonical_closed(c)[0] for c in circ}) == 1             # full circle = centre + radius


def test_exact_vs_approximate_are_separate():
    a = from_curve(Segment([0, 0], [1, 0]))
    b = from_curve(Segment([0, 0], [1, 1e-9]))
    c = from_curve(Segment([0, 0], [1, 2e-9]))
    assert N(a) is not N(b)                                 # exact N never merges near-equal geometry
    assert quantize(a, 1e-6) is quantize(b, 1e-6)           # explicit, approximate bucketing does
    # similarity is not transitive: d(a,b) <= eps and d(b,c) <= eps but d(a,c) > eps
    d = lambda x, y: abs(float.fromhex(x.params[1][1]) - float.fromhex(y.params[1][1]))
    eps = 1.5e-9
    assert d(a, b) <= eps and d(b, c) <= eps and d(a, c) > eps


# 12 ---------------------------------------------------------------------------
def test_provenance_separates_geometry_and_evidence():
    s, a, b = leaves()
    e1, e2 = Rev(Rev(Join(s, a))), Join(Join(s), a)
    n1, p1 = normalize(e1)
    n2, p2 = normalize(e2)
    p1.support = (SourceSupport("exprA", 0, 0, 17),)
    p2.support = (SourceSupport("exprB", 3, 5, 40),)
    o1, o2 = Observed(n1, p1), Observed(n2, p2)
    assert o1.geometry_id == o2.geometry_id and o1.evidence_id != o2.evidence_id
    assert p1.restore(n1) is e1 and p2.restore(n2) is e2


# 13 ---------------------------------------------------------------------------
def test_union_commutative_associative_idempotent():
    s, a, b = leaves()
    A, B, C = RegionOf(s), RegionOf(a), RegionOf(b)
    n = N(UnionE(UnionE(A, B), C), "region")
    assert n is N(UnionE(C, UnionE(B, A)), "region") is N(UnionE(B, A, C, A), "region")
    assert N(UnionE(A, A), "region") is N(A, "region")       # idempotent (A itself is orientation-normalised)
    pts = np.random.default_rng(0).uniform(-1, 4, size=(4000, 2))
    r1, r2 = to_curve(UnionE(UnionE(A, B), C)), to_curve(n)
    assert np.array_equal(r1.contains(pts), r2.contains(pts))
    assert np.array_equal(to_curve(UnionE(A, B)).contains(pts), to_curve(UnionE(B, A)).contains(pts))
    assert np.array_equal(to_curve(RegionOf(Rev(b))).contains(pts), to_curve(RegionOf(b)).contains(pts))
    # region level: support of a Join is the union of supports; reversal is invisible
    assert N(RegionOf(Rev(Join(s, a))), "region") is N(UnionE(RegionOf(a), RegionOf(s)), "region")
    inter, diff = to_curve(InterE(A, B)), to_curve(DiffE(A, B))
    assert not np.any(inter.contains(pts) & diff.contains(pts))
    assert np.array_equal(inter.contains(pts) | diff.contains(pts), to_curve(A).contains(pts))


# e-graph ---------------------------------------------------------------------
@given(seed=st.integers(0, 10 ** 6))
@settings(max_examples=25, deadline=None)
def test_egraph_agrees_with_normaliser(seed):
    rng = random.Random(seed)
    base = Join(*leaves())
    e1, e2 = random_variant(base, rng, 3), random_variant(base, rng, 3)
    eg = EGraph()
    r1, r2 = eg.add_expr(e1), eg.add_expr(e2)
    stats = eg.saturate(limits=Limits(max_iters=10, max_nodes=5000, max_seconds=5))
    assert eg.find(r1) == eg.find(r2), stats
    best, cost = eg.extract(r1)
    assert sem_equal(best, e1)
    assert N(best) is N(base)
    assert any(name != "congruence" for name, _, _ in eg.log)        # rewrite provenance is recorded


def test_egraph_respects_limits_and_congruence():
    s, a, b = leaves()
    eg = EGraph()
    x, y = eg.add_expr(Rev(s)), eg.add_expr(Rev(Rev(Rev(s))))
    eg.saturate()
    assert eg.find(x) == eg.find(y)
    eg2 = EGraph()
    fa, fb = eg2.add_expr(Rev(a)), eg2.add_expr(Rev(b))
    eg2.union(eg2.add_expr(a), eg2.add_expr(b), "assumed")           # a = b  =>  Rev(a) = Rev(b)
    eg2.rebuild()
    assert eg2.find(fa) == eg2.find(fb)
    big = Join(*[from_curve(Segment([i, 0], [i + 1, (i % 2) * 0.5])) for i in range(12)])
    best, stats = simplify(Rev(Rev(big)), Limits(max_iters=3, max_nodes=300, max_seconds=2))
    assert stats["stop"] in ("node limit", "iteration limit", "time limit", "saturated")
    assert sem_equal(best, big)
