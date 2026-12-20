#!/usr/bin/env python
"""Canonicalisation: rewriting with provenance, hash-consing and the e-graph."""
import math
import numpy as np
from geonesy.canonical.egraph import EGraph, simplify
from geonesy.canonical.normalizer import N, N_algebraic, canonical_unoriented, normalize
from geonesy.core.expression import Join, RegionOf, Rev, Slice, Xform, from_curve, to_curve
from geonesy.geometry import Arc, ConstantRadius, Segment
from geonesy.operators import Translate, UniformScale

r = ConstantRadius(0.1)
s1, s2 = from_curve(Segment([0, 0], [1, 0], r)), from_curve(Segment([1, 0], [3, 0], r))
a = from_curve(Arc([3, 1], 1.0, -math.pi / 2, math.pi / 2, r))
T = Translate(2.0, -1.0).compose(UniformScale(2.0))
e = Xform(T.inverse(), Xform(T, Rev(Rev(Join(Join(s1, s2), Slice(a, 0.0, 1.0))))))
print("input            :", e)
n_alg = N_algebraic(e)
print("algebraic N      :", n_alg)
n, prov = normalize(e)
print("alg+geometric N  :", n, "   (collinear segments merged)")
print("rules fired      :", prov.rules_used())
print("idempotent       :", N(n) is n)
print("Restore(N(e),Prov) is e :", prov.restore(n) is e)
t = np.linspace(0.01, 0.99, 9)
print("semantic deviation      :", float(np.abs(to_curve(e).evaluate(t) - to_curve(n).evaluate(t)).max()))
print("hash-consing: N(variant) is N(original):", N(Join(s1, Join(s2, a))) is n)
u, pu = canonical_unoriented(Rev(e))
print("unoriented canonical form identifies e and Rev(e):", u is canonical_unoriented(e)[0], "| reversed flag:", pu.reversed_flag)
print("\nequivalence levels: path-level merge is disabled under Slice (not a congruence):")
print("  N(Slice(Join(s1,s2), .2, .9), level='path') =", N(Slice(Join(s1, s2), 0.25, 0.75), "path"))
print("region level forgets orientation: ", N(RegionOf(Rev(s1)), "region") is N(RegionOf(s1), "region"))
best, stats = simplify(e)
print("\ne-graph: ", {k: stats[k] for k in ("iterations", "stop", "classes", "nodes")})
print("e-graph extraction equals normal form:", best is n)
eg = EGraph(); ra, rb = eg.add_expr(e), eg.add_expr(Join(s1, Join(s2, a))); eg.saturate()
print("e-graph proves the two spellings equal:", eg.find(ra) == eg.find(rb))
