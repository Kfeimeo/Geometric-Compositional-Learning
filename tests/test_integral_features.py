"""Stage II features: strict invariance of the integral block, canonical topology, region block."""
import numpy as np
import pytest

from geonesy.v02 import features2 as F2, geom as G, perturb as P
from v02_helpers import arc, bez, dot, expr, fixture_summary, real_summaries, seg


def _variants(es, rng):
    return [P.sub_prims(es, 3, "random", rng), P.sub_prims(es, 10, "uniform"), P.split_strokes(es, 2), P.split_strokes(es, 3),
            P.reverse(es, "all"), P.reverse(es, "random", rng), P.permute(es, "global", rng), P.substitute(es, "seg2bez")]


def test_integral_block_strictly_invariant_fixture():
    es = fixture_summary()
    rng = np.random.default_rng(1)
    groups = [(i,) for i in range(len(es.strokes))] + [tuple(range(len(es.strokes)))]
    for v in _variants(es, rng):
        for g in groups:
            a = F2.features_all(es, g, "I")[F2.SLICES["I"]]
            b = F2.features_all(v.es, v.map_group(g), "I")[F2.SLICES["I"]]
            assert np.abs(a - b).max() < 1e-5, (v.name, F2.I_NAMES[int(np.argmax(np.abs(a - b)))])


def test_integral_block_strictly_invariant_real():
    rng = np.random.default_rng(2)
    worst = 0.0
    for es in real_summaries(12):
        n = len(es.strokes)
        groups = [tuple(range(i, min(i + k, n))) for i in range(0, n, 3) for k in (1, 2, 3)]
        for v in _variants(es, rng):
            for g in groups:
                d = np.abs(F2.features_all(es, g, "I") - F2.features_all(v.es, v.map_group(g), "I")).max()
                worst = max(worst, d)
    assert worst < 1e-3, worst            # near-cusp Beziers limit the quadrature; typical change < 1e-6


def test_real_corner_counts_artificial_cut_does_not():
    L = expr([seg((0, 0), (1, 0)), seg((1, 0), (1, 1))])                    # one 90 degree corner
    f = dict(zip(F2.I_NAMES, F2.features_all(L, (0,), "I")[F2.SLICES["I"]]))
    assert abs(f["abs_turning/2pi"] - 0.25) < 1e-9
    v = P.sub_prims(L, 4, "uniform")
    f2 = dict(zip(F2.I_NAMES, F2.features_all(v.es, (0,), "I")[F2.SLICES["I"]]))
    assert abs(f2["abs_turning/2pi"] - 0.25) < 1e-9
    v = P.split_strokes(L, 2)                                               # the corner is now BETWEEN two strokes
    f3 = dict(zip(F2.I_NAMES, F2.features_all(v.es, (0, 1), "I")[F2.SLICES["I"]]))
    assert abs(f3["abs_turning/2pi"] - 0.25) < 1e-9


def _topo(es, idx, tol=0.03):
    N = F2._collect(es, idx)
    _, ctx = F2.integral_block(N)
    g = F2.stroke_graph(F2.ctx_paths(ctx), tol, len(ctx[3]), merge=False)
    return tuple(g[k] for k in ("components", "cycle_rank", "endpoints", "junctions", "crossings"))


SHAPES = {
    "circle": (expr([arc((0, 0), 1, 0.3, 2 * np.pi)]), (1, 1, 0, 0, 0)),
    "plus": (expr([seg((-1, 0), (1, 0))], [seg((0, -1), (0, 1))]), (1, 0, 4, 1, 1)),
    "T": (expr([seg((-1, 0), (1, 0))], [seg((0, 0), (0, 1))]), (1, 0, 3, 1, 0)),
    "eight": (expr([arc((0, 1), 1, -np.pi / 2, 2 * np.pi)], [arc((0, -1), 1, np.pi / 2, 2 * np.pi)]), (1, 2, 0, 1, 1)),
    "equal": (expr([seg((0, 0), (1, 0))], [seg((0, 0.4), (1, 0.4))]), (2, 0, 4, 0, 0)),
    "i": (expr([seg((0, 0), (0, 1))], [dot((0, -0.4))]), (2, 0, 2, 0, 0)),
}


@pytest.mark.parametrize("name", list(SHAPES))
def test_topology_counts_and_invariance(name):
    es, want = SHAPES[name]
    idx = tuple(range(len(es.strokes)))
    assert _topo(es, idx) == want
    rng = np.random.default_rng(3)
    for v in (P.sub_prims(es, 3, "random", rng), P.sub_prims(es, 7, "uniform"), P.split_strokes(es, 3), P.reverse(es, "all"),
              P.permute(es, "global", rng)):
        assert _topo(v.es, v.map_group(idx)) == want, v.name


def test_degree_two_vertices_are_dissolved():
    polys = [np.array([[0, 0], [0.5, 0]]), np.array([[1, 0], [0.5, 0]]), np.array([[1, 0], [1, 1.0]])]
    paths = F2.canonical_paths([np.linspace(p[0], p[1], 9) for p in polys])
    assert len(paths) == 1
    assert np.allclose(sorted([tuple(paths[0][0]), tuple(paths[0][-1])]), [(0, 0), (1, 1)])


def test_region_block_holes():
    f = dict(zip(F2.R_NAMES, F2.features_all(SHAPES["circle"][0], (0,), "R")[F2.SLICES["R"]]))
    assert abs(f["n_holes"] - 1 / 3) < 1e-9 and f["hole_area"] > 0.2
    f = dict(zip(F2.R_NAMES, F2.features_all(SHAPES["plus"][0], (0, 1), "R")[F2.SLICES["R"]]))
    assert f["n_holes"] == 0 and abs(f["n_blobs"] - 0.25) < 1e-9


def test_feature_names_and_blocks_consistent():
    assert len(F2.ALL_NAMES) == sum(len(v) for v in F2.BLOCKS.values()) == len(set(F2.ALL_NAMES))
    x = F2.features_all(fixture_summary(), (0,))
    assert x.shape == (len(F2.ALL_NAMES),) and np.isfinite(x).all()
