"""Mandatory tests 1-9, 21 (+ primitives, radius, arc length, torch path)."""
import math

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from conftest import ABS, NUM, T_INNER, chain
from geonesy.core.interfaces import Curve
from geonesy.geometry import (Arc, BernsteinRadius, Bezier, ConstantRadius, Dot, LinearRadius, PiecewiseRadius,
                              Segment, UnknownRadius, generic)
from geonesy.geometry.arclength import arc_length_param, resample_polyline
from geonesy.operators import (JoinError, Joined, Reflection, Rotate, Similarity, Translate, UniformScale,
                               approximate_join, bridge, endpoint_projection, join, reverse, slice_curve, transform)

coord = st.floats(-5, 5, allow_nan=False, allow_infinity=False)
unit = st.floats(0, 1, allow_nan=False)


def all_prims():
    return [Dot([0.3, -1.0], ConstantRadius(0.1)), *chain()]


# 1 ---------------------------------------------------------------------------
def test_endpoints():
    s = Segment([0, 1], [2, 3])
    assert np.allclose(s.evaluate(0.0)[:2], [0, 1], atol=0) and np.allclose(s.evaluate(1.0)[:2], [2, 3], atol=0)
    a = Arc([0, 0], 2.0, 0.0, math.pi)
    assert np.allclose(a.start()[:2], [2, 0], atol=ABS) and np.allclose(a.end()[:2], [-2, 0], atol=ABS)
    b = Bezier([[0, 0], [1, 2], [3, 1]])
    assert np.array_equal(b.start()[:2], [0, 0]) and np.array_equal(b.end()[:2], [3, 1])
    d = Dot([1, 1], ConstantRadius(0.5))
    assert np.array_equal(d.start(), d.end()) and d.length() == 0.0
    for c in all_prims():
        assert isinstance(c, Curve)
        assert c.evaluate(0.5).shape == (3,) and c.evaluate(np.zeros((4, 2))).shape == (4, 2, 3)
        assert np.array_equal(c.sample(5)[0], c.start())


# 2 ---------------------------------------------------------------------------
def test_rev_rev_is_identity_object_and_function():
    for c in all_prims():
        assert reverse(reverse(c)) is c
        r = reverse(c)
        assert np.allclose(r.evaluate(T_INNER), c.evaluate(1 - T_INNER), atol=0)
        assert np.array_equal(r.start(), c.end())


# 3, 4 ------------------------------------------------------------------------
def test_join_endpoints_and_length(prims):
    s, a, b = prims
    j = join(s, a, b)
    assert np.array_equal(j.evaluate(0.0), s.evaluate(0.0))
    assert np.array_equal(j.evaluate(1.0), b.evaluate(1.0))
    assert j.length() == pytest.approx(s.length() + a.length() + b.length(), abs=ABS)
    assert isinstance(j, Curve)                      # closure: result is a Curve again
    assert isinstance(join(j, Segment([3, 3], [4, 3])), Curve)


def test_join_is_partial(prims):
    s, a, b = prims
    with pytest.raises(JoinError):
        join(s, b)
    assert join(s, a).length() > 0                   # s.end == a.start: defined


def test_join_continuity_options():
    s1, s2 = Segment([0, 0], [1, 0], ConstantRadius(0.1)), Segment([1, 0], [1, 1], ConstantRadius(0.3))
    join(s1, s2)                                                   # position only: fine
    with pytest.raises(JoinError):
        join(s1, s2, require_width=True)
    with pytest.raises(JoinError):
        join(s1, s2, require_tangent=True)
    a = Arc([1, 1], 1.0, -math.pi / 2, math.pi / 2, ConstantRadius(0.1))
    join(s1, a, require_tangent=True, require_width=True)          # G1 + width
    with pytest.raises(JoinError):
        join(s1, a, require_curvature=True)                        # curvature 0 vs 1


# 5 ---------------------------------------------------------------------------
def test_join_associativity(prims):
    s, a, b = prims
    left, right = join(join(s, a), b), join(s, join(a, b))
    t = np.linspace(0, 1, 201)
    assert np.array_equal(left.evaluate(t), right.evaluate(t))    # exact, including breakpoints
    assert left.length() == right.length()


def test_join_zero_length_semantics(prims):
    s, a, b = prims
    d0 = Dot(s.start()[:2], ConstantRadius(0.7))
    dm = Dot(s.end()[:2], ConstantRadius(0.7))
    j = join(d0, s, dm, a)
    assert np.array_equal(j.evaluate(0.0), d0.evaluate(0.0))       # first zero-length part visible at t=0
    assert j.length() == pytest.approx(s.length() + a.length())
    t = T_INNER
    assert np.array_equal(j.evaluate(t), join(s, a).evaluate(t))   # interior dot is parametrically invisible
    assert len(j.leaves()) == 4                                    # ... but kept in the structure
    assert np.array_equal(join(join(d0, s), join(dm, a)).evaluate(t), j.evaluate(t))
    dd = join(Dot([0, 0]), Dot([0, 0]))                            # all-degenerate join
    assert dd.length() == 0.0 and np.array_equal(dd.evaluate(0.5)[:2], [0, 0])


# 6 ---------------------------------------------------------------------------
def test_rev_join(prims):
    s, a, b = prims
    lhs = reverse(join(s, a, b))
    rhs = join(reverse(b), reverse(a), reverse(s))
    brk = rhs.breakpoints()
    t = np.array([x for x in T_INNER if np.min(np.abs(brk - x)) > 1e-9])   # away from breakpoints
    assert np.allclose(lhs.evaluate(t), rhs.evaluate(t), atol=ABS)
    assert lhs.length() == pytest.approx(rhs.length(), abs=ABS)


# 7 ---------------------------------------------------------------------------
@given(a=unit, b=unit, c=unit, d=unit)
@settings(max_examples=60, deadline=None)
def test_slice_composition(a, b, c, d):
    a, b = sorted((a, b))
    c, d = sorted((c, d))
    for f in chain():
        lhs = slice_curve(slice_curve(f, a, b), c, d)
        rhs = slice_curve(f, a + (b - a) * c, a + (b - a) * d)
        assert np.allclose(lhs.evaluate(T_INNER), rhs.evaluate(T_INNER), atol=1e-12)


def test_slice_basics(prims):
    for f in prims:
        assert np.array_equal(slice_curve(f, 0, 1).evaluate(T_INNER), f.evaluate(T_INNER))
        l, r = generic.split(f, 0.3)
        assert l.length() + r.length() == pytest.approx(f.length(), abs=NUM)
        assert slice_curve(f, 0.4, 0.4).length() == 0.0
    with pytest.raises(ValueError):
        slice_curve(prims[0], 0.6, 0.2)


# 8 ---------------------------------------------------------------------------
def test_arc_length_parameterisation(prims):
    s, a, b = prims
    for f in (s, a, b, join(s, a, b)):
        g = arc_length_param(f)
        assert g.length() == pytest.approx(f.length(), rel=NUM)
        ts = np.linspace(0, 1, 101)
        assert np.allclose(g.evaluate(0.0), f.evaluate(0.0), atol=NUM) and np.allclose(g.evaluate(1.0), f.evaluate(1.0), atol=NUM)
        # constant speed: arc length from 0 to t equals t * L
        for t in (0.25, 0.5, 0.9):
            u = float(g.t_of_s(t))
            fine = f.evaluate(np.linspace(0.0, u, 40001))[:, :2]      # kink-robust reference
            assert np.linalg.norm(np.diff(fine, axis=0), axis=1).sum() == pytest.approx(t * f.length(), abs=5e-5)
        # radius travels with the centerline (same original parameter)
        u = g.t_of_s(ts)
        assert np.allclose(g.evaluate(ts)[:, 2], f.evaluate(u)[:, 2], atol=1e-12)
    assert arc_length_param(Dot([1, 2])).evaluate(0.3)[0] == 1.0     # zero length: identity convention


def test_length_invariants(prims):
    s, a, b = prims
    T = Rotate(0.7, (1, 2)).compose(UniformScale(2.5)).compose(Translate(3, -1))
    for f in prims:
        assert reverse(f).length() == pytest.approx(f.length(), abs=ABS)
        assert transform(T, f).length() == pytest.approx(2.5 * f.length(), rel=1e-9)
    assert a.length() == pytest.approx(math.pi / 2)
    assert b.length() == pytest.approx(generic.partial_length(b, 0, 1, panels=256), rel=1e-9)


def test_resample_polyline_handles_repeats():
    P = np.array([[0, 0], [0, 0], [1, 0], [1, 0], [1, 1.0]])
    Q, u = resample_polyline(P, 9)
    d = np.linalg.norm(np.diff(Q, axis=0), axis=1)
    assert np.allclose(d, 0.25) and u[0] == 0 and u[-1] == pytest.approx(4)
    assert np.all(np.diff(u) >= 0)                                 # provenance map is monotone


# 9 ---------------------------------------------------------------------------
@given(r0=st.floats(0, 3), r1=st.floats(0, 3), r2=st.floats(0, 3), t=unit, a=unit, b=unit)
@settings(max_examples=80, deadline=None)
def test_radius_nonnegative(r0, r1, r2, t, a, b):
    a, b = sorted((a, b))
    rs = [ConstantRadius(r0), LinearRadius(r0, r1), BernsteinRadius((r0, r1, r2)),
          PiecewiseRadius((0, 0.4, 1), (LinearRadius(r0, r1), ConstantRadius(r2)))]
    for r in rs:
        assert r(t) >= 0 and np.all(r(np.linspace(0, 1, 33)) >= 0)
        # Rev turns a right-continuous jump into a left-continuous one: at the (finitely many)
        # jump points the two sides legitimately differ (docs/mathematics.md section 2).
        if not (isinstance(r, PiecewiseRadius) and abs((1 - t) - 0.4) < 1e-9):
            assert r.reverse()(t) == pytest.approx(r(1 - t), abs=1e-12)
        assert r.scale(-2.0)(t) == pytest.approx(2 * r(t), abs=1e-12)
        if b > a:
            assert r.slice(a, b)(t) == pytest.approx(r(a + (b - a) * t), abs=1e-9)


def test_radius_validation_and_status():
    with pytest.raises(ValueError):
        ConstantRadius(-0.1)
    with pytest.raises(ValueError):
        BernsteinRadius((0.1, -0.2))
    assert UnknownRadius().status == "unknown"
    assert not PiecewiseRadius((0, .5, 1), (ConstantRadius(1), ConstantRadius(2))).is_continuous()


# transforms ------------------------------------------------------------------
def test_similarity_group_laws(prims):
    T1 = Rotate(0.4, (1, 1)).compose(UniformScale(1.7))
    T2 = Translate(2, -3).compose(Reflection(0.3))
    P = np.random.default_rng(0).normal(size=(7, 2))
    assert np.allclose(T1.compose(T2).apply_points(P), T1.apply_points(T2.apply_points(P)), atol=1e-12)
    assert np.allclose(T2.inverse().apply_points(T2.apply_points(P)), P, atol=1e-12)
    assert T1.compose(T1.inverse()).is_identity(1e-12)
    f = prims[2]
    g = transform(T1, f)
    assert np.allclose(g.evaluate(T_INNER)[:, 2], 1.7 * f.evaluate(T_INNER)[:, 2])      # r' = |s| r
    R = Reflection(0.3)
    assert np.allclose(R.compose(R).apply_points(P), P, atol=1e-12)                    # involution
    with pytest.raises(ValueError):
        Similarity(0.0)


# approximate joins ---------------------------------------------------------------
def test_gap_handling_never_moves_observations():
    f, g = Segment([0, 0], [1, 0]), Segment([1.1, 0.0], [2, 1])
    keys = (f.canonical_key(), g.canonical_key())
    with pytest.raises(JoinError):
        join(f, g)
    aj = approximate_join(f, g, eps=0.2)
    assert aj.gaps == pytest.approx((0.1,)) and aj.kind == "approx"
    f2, g2, info = endpoint_projection(f, g)
    assert np.allclose(f2.end()[:2], [1.05, 0]) and np.allclose(g2.start()[:2], [1.05, 0])
    assert np.allclose(f2.start()[:2], f.start()[:2]) and np.allclose(g2.end()[:2], g.end()[:2])
    join(f2, g2, tol=1e-9)
    br = bridge(f, g)
    assert br.length() == pytest.approx(f.length() + 0.1 + g.length())
    assert (f.canonical_key(), g.canonical_key()) == keys                # originals untouched


# autograd path --------------------------------------------------------------------
def test_torch_path_and_finite_difference_gradient():
    torch = pytest.importorskip("torch")
    P = torch.tensor([[0., 0.], [1., 2.], [3., 1.], [4., 0.]], dtype=torch.float64, requires_grad=True)
    t = torch.tensor([0.2, 0.5, 0.9], dtype=torch.float64, requires_grad=True)
    s, a = Segment([-1, 0], [0, 0]), None
    j = Joined((s, Bezier(P, LinearRadius(0.1, 0.3))))
    out = j.evaluate(t)
    loss = (out ** 2).sum()
    loss.backward()
    def f(pflat):
        return float((Joined((s, Bezier(pflat.reshape(4, 2), LinearRadius(0.1, 0.3)))).evaluate(t.detach().numpy()) ** 2).sum())
    from geonesy.learning.normalized_gradient import finite_difference_grad
    # breakpoints depend on the Bezier length -> keep it fixed for the FD check by using the same breakpoints
    Pn = P.detach().numpy().ravel()
    br = j.breakpoints()
    def f_fixed(pflat):
        jj = Joined((s, Bezier(pflat.reshape(4, 2), LinearRadius(0.1, 0.3))))
        jj._breaks = br
        return float((jj.evaluate(t.detach().numpy()) ** 2).sum())
    g_fd = finite_difference_grad(f_fixed, Pn)
    assert np.allclose(P.grad.numpy().ravel(), g_fd, atol=1e-6)
    assert t.grad is not None and torch.all(torch.isfinite(t.grad))


# 21 ---------------------------------------------------------------------------
class SinusoidalCurve:
    """A primitive type unknown to the library.  It does NOT inherit from any
    geonesy class; it only implements the mandatory Curve protocol."""

    def __init__(self, x0, x1, amp, k):
        self.x0, self.x1, self.amp, self.k = x0, x1, amp, k

    def evaluate(self, t):
        t = np.asarray(t, float)
        x = self.x0 + (self.x1 - self.x0) * t
        return np.stack([x, self.amp * np.sin(self.k * x), 0.05 + 0.0 * t], axis=-1)

    def start(self): return self.evaluate(0.0)
    def end(self): return self.evaluate(1.0)
    def length(self): return generic.partial_length(self, 0.0, 1.0)
    def sample(self, n): return self.evaluate(np.linspace(0, 1, n))
    def bounds(self): return generic.bounds_by_sampling(self)
    def canonical_key(self): return ("Sinusoid", self.x0, self.x1, self.amp, self.k)


def test_unknown_primitive_generic_composition():
    w = SinusoidalCurve(0.0, 2 * math.pi, 1.0, 1.0)
    assert isinstance(w, Curve)
    seg = Segment(w.end()[:2], w.end()[:2] + np.array([1.0, 0.0]))
    arc = Arc(w.start()[:2] + np.array([0, 1.0]), 1.0, math.pi / 2, math.pi)   # ends at w.start
    j = join(arc, w, seg)                                   # Join
    assert isinstance(j, Curve)
    assert j.length() == pytest.approx(arc.length() + w.length() + 1.0, rel=1e-8)
    assert np.allclose(j.start(), arc.start()) and np.allclose(j.end(), seg.end())
    assert reverse(reverse(w)) is w                          # Reverse
    assert np.allclose(reverse(w).evaluate(T_INNER), w.evaluate(1 - T_INNER))
    sl = slice_curve(slice_curve(w, 0.2, 0.8), 0.5, 1.0)     # Slice o Slice
    assert np.allclose(sl.evaluate(T_INNER), slice_curve(w, 0.5, 0.8).evaluate(T_INNER))
    T = Rotate(0.3).compose(UniformScale(2.0))
    assert transform(T, w).length() == pytest.approx(2 * w.length(), rel=1e-8)   # Transform
    left, right = join(join(arc, w), seg), join(arc, join(w, seg))             # associativity
    assert np.array_equal(left.evaluate(T_INNER), right.evaluate(T_INNER))
    al = arc_length_param(w)                                  # arc-length canonicalisation
    pts = al.evaluate(np.linspace(0, 1, 65))[:, :2]
    d = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    assert d.std() / d.mean() < 5e-3
    # expression layer + canonicalisation treat it as an opaque leaf
    from geonesy.canonical.normalizer import N
    from geonesy.core.expression import Join, Rev, from_curve, to_curve
    e = Rev(Rev(Join(Join(from_curve(arc), from_curve(w)), from_curve(seg))))
    n = N(e)
    assert n.op == "Join" and len(n.args) == 3 and n.args[1].op == "Opaque"
    assert np.allclose(to_curve(n).evaluate(T_INNER), j.evaluate(T_INNER), atol=ABS)
    # region + predicates work too
    from geonesy.operators import StrokeRegion
    from geonesy.predicates import EndpointTouch
    assert StrokeRegion(w).contains(np.array([[math.pi / 2, 1.0], [math.pi / 2, 3.0]])).tolist() == [True, False]
    assert EndpointTouch().holds(w, seg)
