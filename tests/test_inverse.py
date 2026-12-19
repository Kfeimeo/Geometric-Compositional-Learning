"""Mandatory tests 14-18 (+ projection, target propagation, optimisers)."""
import math

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from conftest import chain, T_INNER
from geonesy.learning.inverse import GroupOp, JoinOp, ReverseOp, SimilarityOp, UsageLog, exact_inverse_chain
from geonesy.learning.normalized_gradient import (finite_difference_grad, minimize, norm_value, retract,
                                                  steepest_direction, tangent_project)
from geonesy.learning.preimage import (AffineMap, AffineSet, Compose, ConstraintSystem, FiniteMap, FiniteSet,
                                       Interval, ScalarAffine, Square, UnionSet)
from geonesy.learning.projection import numeric_jacobian, project_affine, project_endpoints, project_nonlinear
from geonesy.learning.target_propagation import (Layer, forward_chain, global_gn_step, gn_step, layerwise_vs_global,
                                                 levenberg_marquardt, pinv_composition_gap, propagate,
                                                 reachable_propagation)
from geonesy.operators import Reflection, Rotate, Translate, UniformScale


# 14 ---------------------------------------------------------------------------
def test_exact_inverse_and_inverse_chain_rule():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(9, 2))
    ops = [SimilarityOp(Rotate(0.7, (1, 2))), SimilarityOp(UniformScale(0.3, (0, 1))),
           SimilarityOp(Reflection(1.1)), SimilarityOp(Translate(4, -5))]
    Y = X
    for op in ops:
        Y = op.forward(Y)
    assert np.allclose(exact_inverse_chain(ops, Y), X, atol=1e-12)          # (g o f)^-1 = f^-1 o g^-1
    wrong = Y
    for op in ops:                                                           # wrong order is NOT the inverse
        wrong = op.inverse(wrong)
    assert not np.allclose(wrong, X, atol=1e-3)
    s, a, b = chain()
    jo, ro, go = JoinOp(), ReverseOp(), GroupOp()
    j = jo.forward((s, a, b))
    assert jo.inverse(j) == (s, a, b)                                        # Join with split record
    assert ro.inverse(ro.forward(j)) is j
    assert go.inverse(go.forward([s, a])) == (s, a)
    curve_op = SimilarityOp(Rotate(0.4))
    back = curve_op.inverse(curve_op.forward(b))
    assert np.allclose(back.evaluate(T_INNER), b.evaluate(T_INNER), atol=1e-12)
    parts = jo.target_split(j.evaluate(np.linspace(0, 1, 101))[:, :2], j)
    assert len(parts) == 3 and sum(len(p) for p in parts) >= 101


# 15 ---------------------------------------------------------------------------
@given(st.lists(st.integers(0, 5), min_size=6, max_size=6), st.lists(st.integers(0, 4), min_size=6, max_size=6),
       st.frozensets(st.integers(0, 4)))
@settings(max_examples=200, deadline=None)
def test_set_valued_preimage_composition_finite(ftab, gtab, T):
    """B_{g o f}(T) = B_f(B_g(T)) for arbitrary (non-injective, non-surjective) maps."""
    f = FiniteMap(dict(enumerate(ftab)))
    g = FiniteMap(dict(enumerate(gtab)))
    lhs = FiniteSet(frozenset(x for x in f.table if g(f(x)) in T))
    rhs = Compose(g, f).preimage(FiniteSet(T))
    assert lhs.items == rhs.items == f.preimage(g.preimage(FiniteSet(T))).items


def test_set_valued_preimage_composition_affine_and_nonlinear():
    rng = np.random.default_rng(1)
    f = AffineMap(rng.normal(size=(3, 5)), rng.normal(size=3))       # not injective
    g = AffineMap(rng.normal(size=(2, 3)), rng.normal(size=2))
    T = AffineSet(rng.normal(size=(1, 2)), [0.7])
    direct = AffineSet(T.A @ g.M @ f.M, T.b - T.A @ (g.M @ f.c + g.c))
    comp = f.preimage(g.preimage(T))
    assert comp.same_as(direct) and comp.dim == 4
    for _ in range(20):                                             # membership agrees pointwise
        x = comp.x0 + comp.Z @ rng.normal(size=comp.dim)
        assert T.contains(g(f(x)))
    # rank-deficient g: target outside the range -> empty preimage, composition still exact
    g0 = AffineMap(np.array([[1.0, 0, 0], [1.0, 0, 0]]), np.zeros(2))
    assert f.preimage(g0.preimage(AffineSet(np.eye(2), [1.0, 2.0]))).empty
    # x -> (2x - 1)^2 : non-injective scalar chain, interval targets
    sq, aff = Square(), ScalarAffine(2.0, -1.0)
    pre = Compose(sq, aff).preimage(Interval(1.0, 4.0))
    assert isinstance(pre, UnionSet) and len(pre.parts) == 2
    for x in np.linspace(-2, 3, 501):
        assert pre.contains(x) == (1.0 <= (2 * x - 1) ** 2 <= 4.0)
    assert len(Compose(sq, aff).preimage(Interval(-3.0, -1.0)).parts) == 0
    # generic (non-affine) map falls back to an exact implicit constraint set
    h = Compose(sq, AffineMap(np.array([[1.0, 1.0]]), [0.0]))
    cs = h.preimage(Interval(0.0, 1.0))
    assert cs.contains(np.array([0.3, 0.4])) and not cs.contains(np.array([2.0, 1.0]))


def test_shared_variable_dag_needs_joint_solve():
    """y1 = x + z, y2 = x - z with targets y1 = 1, y2 = 0: the joint preimage is a
    single point; independent per-edge preimages keep a spurious 1-D freedom each."""
    cs = ConstraintSystem().var("x", 1).var("z", 1)
    cs.add({"x": [[1.0]], "z": [[1.0]]}, [0.0], target_b=[1.0])
    cs.add({"x": [[1.0]], "z": [[-1.0]]}, [0.0], target_b=[0.0])
    joint = cs.joint()
    assert joint.dim == 0 and np.allclose(joint.x0, [0.5, 0.5])
    ind = cs.independent()
    assert all(s.dim == 1 for s in ind)
    naive = np.array([ind[0].project([0, 0])[0], ind[1].project([0, 0])[1]])   # mix marginals independently
    assert not joint.contains(naive)
    # multi-input operator: Join endpoint constraint a_end = b_start as a preimage in the product space
    cs2 = ConstraintSystem().var("a_end", 2).var("b_start", 2)
    cs2.add({"a_end": np.eye(2), "b_start": -np.eye(2)}, np.zeros(2))
    S = cs2.joint()
    z = S.project(np.array([1.0, 0.0, 1.2, 0.4]))
    assert np.allclose(z[:2], z[2:]) and np.allclose(z[:2], [1.1, 0.2])        # = midpoint projection (Type C)


# 16 ---------------------------------------------------------------------------
def test_pseudoinverse_does_not_compose():
    A = np.array([[1.0, 1.0]])
    B = np.array([[1.0, 0.0], [0.0, 0.0]])
    lhs, rhs = np.linalg.pinv(A @ B), np.linalg.pinv(B) @ np.linalg.pinv(A)
    assert np.allclose(lhs, [[1.0], [0.0]]) and np.allclose(rhs, [[0.5], [0.0]])
    assert not np.allclose(lhs, rhs)
    rep = pinv_composition_gap(A, B)
    assert rep["gap"] == pytest.approx(0.5) and not rep["greville_holds"]
    rng = np.random.default_rng(0)
    # sufficient conditions: A with orthonormal columns, or B with orthonormal rows, or both full rank the right way
    Q = np.linalg.qr(rng.normal(size=(4, 3)))[0]
    assert pinv_composition_gap(Q, rng.normal(size=(3, 3)) @ np.diag([1, 1, 0]))["gap"] < 1e-9
    F, G = rng.normal(size=(4, 2)), rng.normal(size=(2, 5))                # full column rank x full row rank
    assert pinv_composition_gap(F, G)["gap"] < 1e-9
    for _ in range(20):                                                    # Greville's conditions decide it
        A_, B_ = rng.normal(size=(3, 3)) @ np.diag([1, 1, 0]), rng.normal(size=(3, 3))
        r = pinv_composition_gap(A_, B_)
        assert (r["gap"] < 1e-8) == r["greville_holds"]
    # layer-wise min-norm chain is not the global least-squares solution; reachable-set propagation is
    mats = [rng.normal(size=(4, 4)) @ np.diag([1, 1, 1, 0]) @ rng.normal(size=(4, 4)) for _ in range(3)]
    y = rng.normal(size=4)
    r = layerwise_vs_global(mats, y)
    assert r["residual_layerwise"] > r["residual_global"] + 1e-6
    rp = reachable_propagation(mats, y)
    assert rp["residual"] == pytest.approx(r["residual_global"], abs=1e-9)
    assert rp["norm"] == pytest.approx(r["norm_global"], abs=1e-9)


# 17 ---------------------------------------------------------------------------
@given(st.lists(st.floats(-10, 10), min_size=4, max_size=4), st.integers(0, 10 ** 6))
@settings(max_examples=100, deadline=None)
def test_norm_constraints(g, seed):
    g = np.array(g)
    rng = np.random.default_rng(seed)
    L = rng.normal(size=(4, 4))
    M = L @ L.T + 0.5 * np.eye(4)
    if np.max(np.abs(g)) <= 1e-9:
        for nm in ("l2", "l1", "linf"):
            assert not np.any(steepest_direction(g * 0, nm))            # zero gradient -> zero step
        return
    for nm in ("l2", "l1", "linf", "weighted"):
        d = steepest_direction(g, nm, M)
        assert norm_value(d, nm, M) == pytest.approx(1.0, abs=1e-9)     # ||d|| = 1 in the chosen norm
        assert g @ d < 0                                                 # descent direction
        for _ in range(20):                                              # optimality among unit vectors
            v = rng.normal(size=4)
            v = v / norm_value(v, nm, M)
            assert g @ d <= g @ v + 1e-9
    assert np.count_nonzero(steepest_direction(g, "l1")) == 1
    assert set(np.unique(np.abs(steepest_direction(g, "linf")))) <= {0.0, 1.0}


def test_l1_tie_and_weighted_equals_normalised_gauss_newton():
    assert steepest_direction(np.array([2.0, -2.0, 1.0]), "l1").tolist() == [-1.0, 0.0, 0.0]   # first maximal index
    rng = np.random.default_rng(3)
    J, r, lam = rng.normal(size=(6, 3)), rng.normal(size=6), 0.1
    g = J.T @ r
    M = J.T @ J + lam * np.eye(3)
    d = steepest_direction(g, "weighted", M)
    gn = gn_step(J, r, lam)                                    # (J^T J + lam I)^-1 (-J^T r)
    assert np.allclose(d, gn / math.sqrt(gn @ M @ gn), atol=1e-10)
    # five different "norm = 1" statements are different things
    theta = np.array([3.0, 4.0])
    assert np.linalg.norm(theta) != 1 and np.linalg.norm(g) != 1 and np.linalg.norm(d) != 1 and d @ M @ d == pytest.approx(1)


def test_sphere_constraint_and_scaling():
    target = np.array([0.6, 0.8])
    f = lambda u: float(1 - u @ target)
    grad = lambda u: -target
    res = minimize(f, grad, np.array([1.0, 0.0]), "l2", sphere=True, eta0=0.2)
    assert np.linalg.norm(res.x) == pytest.approx(1.0, abs=1e-12) and np.allclose(res.x, target, atol=1e-5)
    u = np.array([0.0, 1.0])
    assert tangent_project(u, np.array([1.0, 5.0])) @ u == pytest.approx(0.0)
    # badly scaled quadratic: per-parameter scales (dimension normalisation) restore conditioning
    sc = np.array([1.0, 1e-3])
    q = lambda x: float((x[0] - 1) ** 2 + ((x[1] - 2e-3) / 1e-3) ** 2)
    gq = lambda x: np.array([2 * (x[0] - 1), 2 * (x[1] - 2e-3) / 1e-6])
    a = minimize(q, gq, np.zeros(2), "l2", max_iter=300)
    b = minimize(q, gq, np.zeros(2), "l2", max_iter=300, scales=sc)
    assert b.f < 1e-10 and b.iterations < a.iterations
    tr = minimize(q, gq, np.zeros(2), "l2", scales=sc, trust_region=0.05, max_iter=400)
    assert np.all(np.abs(np.diff(tr.history)) >= 0) and tr.f < 1e-8


# 18 ---------------------------------------------------------------------------
def test_gradient_finite_difference():
    torch = pytest.importorskip("torch")
    from geonesy.geometry import Arc, Bezier, Segment
    from geonesy.operators import Joined, Reversed, Sliced, Transformed
    rng = np.random.default_rng(0)
    Y = rng.normal(size=(7, 2))
    t = np.linspace(0.05, 0.95, 7)
    T = Rotate(0.3, (0.5, 0.5)).compose(UniformScale(1.5))

    def build(p, lib):
        A, B = p[0:2], p[2:4]
        C, R, th0, dth = p[4:6], p[6], p[7], p[8]
        P = p[9:17].reshape(4, 2)
        curves = [Segment(A, B), Arc(C, R, th0, dth), Bezier(P)]
        outs = [Transformed(T, Reversed(Sliced(c, 0.1, 0.9))).evaluate(lib(t))[..., :2] for c in curves]
        return sum(((o - lib(Y)) ** 2).sum() for o in outs)

    p0 = np.concatenate([rng.normal(size=6), [1.3, 0.2, 2.0], rng.normal(size=8)])
    pt = torch.tensor(p0, dtype=torch.float64, requires_grad=True)
    loss = build(pt, lambda a: torch.tensor(a, dtype=torch.float64))
    loss.backward()
    fd = finite_difference_grad(lambda p: float(build(p, lambda a: a)), p0, h=1e-6)
    assert np.allclose(pt.grad.numpy(), fd, rtol=1e-6, atol=1e-6)


# projections / approximate inverses ------------------------------------------------
def test_projections():
    a, b = project_endpoints([0, 0], [2, 4])
    assert np.allclose(a, [1, 2]) and np.allclose(b, [1, 2])
    rng = np.random.default_rng(0)
    A, bb, x = rng.normal(size=(2, 5)), rng.normal(size=2), rng.normal(size=5)
    z = project_affine(x, A, bb)
    assert np.allclose(A @ z, bb) and np.allclose((x - z) @ AffineSet(A, bb).Z, 0, atol=1e-9)   # orthogonal to the set
    W = np.diag([1, 10, 100, 1, 1.0])
    zw = project_affine(x, A, bb, W)
    assert np.allclose(A @ zw, bb) and (zw - x) @ W @ (zw - x) <= (z - x) @ W @ (z - x) + 1e-12
    # nonlinear: project a point onto the unit circle
    z2, info = project_nonlinear(np.array([3.0, 4.0]), lambda p: p @ p - 1.0, lambda p: 2 * p[None, :])
    assert np.allclose(z2, [0.6, 0.8], atol=1e-8) and info["residual"] < 1e-9


def test_layerwise_min_change_is_not_global_min_change():
    """Chain of two linear layers: layer-wise damped steps reach the target but
    with a different (larger) input change than the global minimum-change step."""
    A1 = np.array([[1.0, 0.0, 0.0], [0.0, 0.1, 0.0]])
    A2 = np.array([[1.0, 1.0]])
    layers = [Layer(lambda h: A1 @ h, jac=lambda h: A1), Layer(lambda h: A2 @ h, jac=lambda h: A2)]
    x, y = np.zeros(3), np.array([1.0])
    log = UsageLog()
    ts = propagate(layers, x, y, lam=0.0, log=log)
    xg = global_gn_step(layers, x, y, lam=0.0)
    assert np.allclose(forward_chain(layers, ts[0])[-1], y) and np.allclose(forward_chain(layers, xg)[-1], y)
    assert np.linalg.norm(ts[0] - x) > np.linalg.norm(xg - x) + 1e-3
    assert log.counts["D"] == 2
    # with an exactly invertible layer the exact inverse is used and logged
    R = np.array([[0.0, -1.0], [1.0, 0.0]])
    layers2 = [Layer(lambda h: R @ h, inverse=lambda t: R.T @ t), Layer(lambda h: A2 @ h, jac=lambda h: A2)]
    log2 = UsageLog()
    ts2 = propagate(layers2, np.zeros(2), y, lam=0.0, log=log2)
    assert log2.counts == {"D": 1, "A": 1} and np.allclose(forward_chain(layers2, ts2[0])[-1], y)
    assert log2.fractions()["exact inverse"] == 0.5


def test_levenberg_marquardt_and_pinv_iteration():
    rng = np.random.default_rng(0)
    ts = np.linspace(0, 1, 30)
    true = np.array([1.5, -0.7, 0.4])
    model = lambda p: p[0] * np.exp(p[1] * ts) + p[2]
    y = model(true)
    res = levenberg_marquardt(lambda p: model(p) - y, np.array([1.0, 0.0, 0.0]))
    assert res.converged and np.allclose(res.x, true, atol=1e-6)
    res0 = levenberg_marquardt(lambda p: model(p) - y, np.array([1.0, 0.0, 0.0]), fixed_lam=0.0, max_iter=50)
    assert np.isfinite(res0.loss)
