#!/usr/bin/env python
"""Inverse operators: exact chain, set-valued preimages, projections, pinv counter-example."""
import numpy as np
from geonesy.learning.inverse import SimilarityOp, UsageLog, exact_inverse_chain
from geonesy.learning.normalized_gradient import minimize, steepest_direction
from geonesy.learning.preimage import AffineMap, AffineSet, Compose, FiniteMap, FiniteSet, Square, Interval
from geonesy.learning.projection import project_affine
from geonesy.learning.target_propagation import layerwise_vs_global, pinv_composition_gap, reachable_propagation
from geonesy.operators import Rotate, Translate, UniformScale

np.set_printoptions(precision=4, suppress=True)
rng = np.random.default_rng(0)
print("== Type A: exact inverse chain (g∘f)^-1 = f^-1∘g^-1")
X = rng.normal(size=(4, 2))
ops = [SimilarityOp(Rotate(0.7, (1, 2))), SimilarityOp(UniformScale(0.3)), SimilarityOp(Translate(4, -5))]
Y = X
for op in ops:
    Y = op.forward(Y)
print("   reconstruction error:", float(np.abs(exact_inverse_chain(ops, Y) - X).max()))
print("\n== Type B: set-valued preimage, (g∘f)^-1(T) = f^-1(g^-1(T))")
f = FiniteMap({0: 5, 1: 5, 2: 6, 3: 7}); g = FiniteMap({5: 1, 6: 1, 7: 0})
print("   finite:", sorted(Compose(g, f).preimage(FiniteSet(frozenset({1}))).items), "==", sorted(f.preimage(g.preimage(FiniteSet(frozenset({1})))).items))
A = AffineMap(np.array([[1.0, 1.0, 0.0]]), np.zeros(1))
S = A.preimage(AffineSet(np.eye(1), [2.0]))
print("   affine preimage of {2} under x+y: dim =", S.dim, " particular element:", S.x0)
print("   square preimage of [1,4]:", Square().preimage(Interval(1, 4)))
print("\n== Type C: projection onto a constraint set (x+y=2), min change from (3,3):",
      project_affine(np.array([3.0, 3.0]), np.array([[1.0, 1.0]]), np.array([2.0])))
print("\n== Type D: pseudo-inverses do not compose")
A_, B_ = np.array([[1.0, 1.0]]), np.array([[1.0, 0.0], [0.0, 2.0]])
print("   ", pinv_composition_gap(A_, B_))
mats = [rng.normal(size=(3, 6)), rng.normal(size=(6, 3)), rng.normal(size=(4, 6))]
y = rng.normal(size=4)
print("   layer-wise vs global:", layerwise_vs_global(mats, y))
print("   reachable-subspace propagation residual:", reachable_propagation(mats, y)["residual"])
print("\n== norm-constrained steepest directions for g = (3, -1, 0.5)")
g_ = np.array([3.0, -1.0, 0.5])
for nm in ("l2", "l1", "linf"):
    print(f"   {nm:5s}", steepest_direction(g_, nm))
r = minimize(lambda x: float(((x - 1) ** 2 * np.array([1, 100])).sum()), lambda x: 2 * (x - 1) * np.array([1, 100]),
             np.zeros(2), norm="l2")
print("   normalised GD + line search on an ill-conditioned quadratic:", r.x, r.iterations, r.reason)
