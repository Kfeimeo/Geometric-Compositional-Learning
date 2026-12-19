"""Level A/B invariance: the Slice operator, the perturbation library and the measured v0.1 sensitivity."""
import numpy as np
import pytest

from geonesy.recognition.features import FEATURE_NAMES, symbol_features
from geonesy.v02 import geom as G, perturb as P
from v02_helpers import arc, bez, expr, fixture_summary, seg

PRIMS = [seg((0, 0), (2, 1)), arc((0, 0), 1.3, 0.4, 4.1), arc((1, 1), 0.7, 2.0, -5.5),
         bez([(0, 0), (1, 2), (2, -2), (3, 0)]), bez([(0, 0), (0.2, 1), (1.5, 1.2), (1, 0)])]


@pytest.mark.parametrize("p", PRIMS, ids=lambda p: ["dot", "seg", "arc", "bez"][p.kind])
@pytest.mark.parametrize("cut", [0.13, 0.5, 0.77])
def test_slice_additivity(p, cut):
    a, b = G.slice_prim(p, 0, cut), G.slice_prim(p, cut, 1)
    N, Na, Nb = (G.prim_nodes(q.kind, q.params) for q in (p, a, b))
    assert np.allclose(a.pts[-1], b.pts[0], atol=1e-12)                     # C0 at the cut
    assert abs(N.length - Na.length - Nb.length) < 1e-7 * (1 + N.length)
    assert abs(N.absturn - Na.absturn - Nb.absturn) < 1e-9
    assert abs(N.tvx - Na.tvx - Nb.tvx) < 1e-9 and abs(N.tvy - Na.tvy - Nb.tvy) < 1e-9
    g = lambda M: (M.w * np.cos(3 * M.X[:, 0] + M.X[:, 1]) * np.cos(2 * M.phi)).sum()
    assert abs(g(N) - g(Na) - g(Nb)) < 1e-6
    assert np.allclose(Na.tout[1], -Nb.tout[0], atol=1e-9)                  # tangent continuous: no corner at the cut


@pytest.mark.parametrize("p", PRIMS[1:], ids=lambda p: ["dot", "seg", "arc", "bez"][p.kind])
def test_slice_is_restriction(p):
    q = G.slice_prim(p, 0.2, 0.9)
    u = np.linspace(0, 1, 7)
    assert np.allclose(G.ev(q.kind, q.params, u)[0], G.ev(p.kind, p.params, 0.2 + 0.7 * u)[0], atol=1e-12)


def test_reverse_is_involution_and_same_points():
    for p in PRIMS:
        r = G.reverse_prim(p)
        assert np.allclose(G.dense(r.kind, r.params)[::-1], G.dense(p.kind, p.params), atol=1e-12)
        rr = G.reverse_prim(r)
        assert np.allclose(rr.pts, p.pts) and rr.turning == p.turning


def test_exact_variants_keep_geometry_and_provenance():
    es = fixture_summary()
    rng = np.random.default_rng(0)
    n = len(es.strokes)
    for v in (P.sub_prims(es, 5, "random", rng), P.sub_prims(es, 10, "arclen"), P.split_strokes(es, 3), P.reverse(es, "all"),
              P.permute(es, "global", rng), P.substitute(es, "seg2bez"), P.duplicate(es, rng)):
        assert v.exact
        assert P.geometry_error(es, v.es)["hausdorff"] < 1e-3, v.name          # discretisation floor of the metric
        assert {i for m in v.members for i in m} == set(range(n)), v.name     # every original stroke is accounted for
        assert len(v.members) == len(v.es.strokes)
    v = P.split_strokes(es, 3)
    assert v.map_group((0,)) == tuple(i for i, m in enumerate(v.members) if m == (0,))


def test_permutation_is_exact_at_raw_level():
    """fits are per stroke and the unit is order-free -> permuting raw strokes == permuting summaries."""
    from geonesy.data.inkml import read_ink
    from v02_helpers import ROOT
    ink = read_ink(ROOT / "tests/fixtures/sample.inkml")
    es = fixture_summary()
    perm = list(range(len(ink.strokes)))[::-1]
    v = P.raw_variant(ink, "permute", perm=perm)
    assert abs(v.es.unit - es.unit) < 1e-12
    for new, old in enumerate(perm):
        assert np.allclose(v.es.strokes[new].prims[0].pts, es.strokes[old].prims[0].pts)


def test_v01_features_are_sensitive():
    """Regression guard for the diagnostic finding: the v0.1 vector depends on the segmentation."""
    es = fixture_summary()
    idx = tuple(range(min(2, len(es.strokes))))
    f0 = symbol_features(es, idx)
    v = P.split_strokes(es, 2)
    f1 = symbol_features(v.es, v.map_group(idx))
    changed = {n for n, a, b in zip(FEATURE_NAMES, f0, f1) if abs(a - b) > 1e-6}
    assert any(n.startswith("n_strokes") for n in changed)
    v = P.reverse(es, "all")
    f2 = symbol_features(v.es, v.map_group(idx))
    assert any(n.startswith("dir8") and abs(a - b) > 1e-6 for n, a, b in zip(FEATURE_NAMES, f0, f2))


def test_negative_control_changes_geometry():
    es = expr([seg((0, 0), (1, 0))], [seg((0.5, -0.5), (0.5, 0.5))])
    v = P.control(es, "del_plus_bar", [("+", (0, 1), "a")])
    assert v is not None and not v.exact and len(v.es.strokes) == 1
    assert P.control(es, "del_eq_bar", [("+", (0, 1), "a")]) is None
