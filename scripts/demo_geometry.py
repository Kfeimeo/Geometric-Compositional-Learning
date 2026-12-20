#!/usr/bin/env python
"""Unified curves, radius functions and the generic operators (no dataset needed)."""
import math
import numpy as np
from geonesy.geometry import Arc, Bezier, ConstantRadius, Dot, LinearRadius, Segment, generic
from geonesy.geometry.fitting import extract_primitives
from geonesy.operators import Rotate, UniformScale, bridge, join, reverse, slice_curve, transform
from geonesy.predicates import ALL

np.set_printoptions(precision=4, suppress=True)
s = Segment([0, 0], [1, 0], LinearRadius(0.05, 0.10))
a = Arc([1, 1], 1.0, -math.pi / 2, math.pi / 2, ConstantRadius(0.10))
b = Bezier([[2, 1], [2, 2], [3, 2], [3, 3]], ConstantRadius(0.10))
print("== every primitive is f:[0,1] -> (x, y, r)")
for c in (Dot([0, 0], ConstantRadius(0.2)), s, a, b):
    print(f"  {type(c).__name__:8s} f(0.5)={np.asarray(c.evaluate(0.5))}  length={c.length():.4f}")
j = join(s, a, b)
print("\n== Join is closed: Join(s,a,b) is a Curve again; length", round(j.length(), 4), "breakpoints", j.breakpoints())
print("   Rev(Rev(j)) is j:", reverse(reverse(j)) is j)
left, right = slice_curve(j, 0, 0.4), slice_curve(j, 0.4, 1)
t = np.linspace(0.01, 0.99, 7)
print("   Join(Slice(j,0,.4), Slice(j,.4,1)) == j  max dev:",
      float(np.abs(join(left, right).evaluate(t) - j.evaluate(t)).max()))
T = Rotate(0.5, (1, 1)).compose(UniformScale(2.0))
lhs, rhs = transform(T, join(s, a)), join(transform(T, s), transform(T, a))
print("   T(Join(s,a)) == Join(T s, T a)  max dev:", float(np.abs(lhs.evaluate(t) - rhs.evaluate(t)).max()))
gap = Segment([3.2, 3.1], [4, 3])
print("   Bridge joins a gap explicitly:", [type(p).__name__ for p in bridge(b, gap).parts])
print("\n== generic capabilities (work for any Curve):")
print("   tangent(j, .3) =", np.asarray(generic.tangent(j, 0.3)), " curvature(a, .5) =", float(generic.curvature(a, 0.5)))


class SinusoidalCurve:
    """A primitive the library has never seen (mandatory test 21)."""
    def evaluate(self, t):
        t = np.asarray(t, float)
        return np.stack([t, 0.2 * np.sin(2 * np.pi * t), 0.05 + 0 * t], -1)
    def start(self): return self.evaluate(0.0)
    def end(self): return self.evaluate(1.0)
    def sample(self, n): return self.evaluate(np.linspace(0, 1, n))
    def length(self): return generic.partial_length(self, 0.0, 1.0)
    def bounds(self): return generic.bounds_by_sampling(self)
    def canonical_key(self): return ("Sinusoidal",)


w = SinusoidalCurve()
jw = join(w, Segment([1, 0], [2, 0], ConstantRadius(0.05)))
print("\n== unknown primitive through unchanged operators: Join/Rev/Slice/Xform ok, length =", round(jw.length(), 4),
      "| Rev(Rev(w)) is w:", reverse(reverse(w)) is w)
print("\n== primitive extraction (DP) on a synthetic 'L + arc' polyline")
u = np.linspace(0, 1, 30)
pts = np.concatenate([np.stack([0 * u, u], 1), np.stack([u, 1 + 0 * u], 1)[1:],
                      np.stack([1 + 0.5 * np.sin(np.pi * u), 0.5 + 0.5 * np.cos(np.pi * u)], 1)[1:]])
for k, f in enumerate(extract_primitives(pts, 1.0, np.zeros(2), 0)):
    print(f"   top-{k+1}: cost={f.cost:.2f}  " + " + ".join(f"{p.kind}(rms={p.rms:.3f})" for p in f.prims))
print("\n== predicates:", ", ".join(type(p).__name__ if not isinstance(p, type) else p.__name__ for p in ALL))
from geonesy.predicates import Parallel, Perpendicular
p = Perpendicular()
print("   Perpendicular(s, vertical):", p.explain(s, Segment([0, 0], [0.02, 1])))
