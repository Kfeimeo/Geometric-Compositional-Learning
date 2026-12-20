"""Corner canonicalisation (hypothesis C): split at turning points, optional smooth re-join."""
import numpy as np

from geonesy.v02 import geom as G
from geonesy.v02 import perturb as P
from geonesy.v02.canon import canonical, corner_canonical, parse, _tan, _ang
from v02_helpers import seg, arc, expr, real_summaries


def _keyset(es):
    """Order- and direction-free description of the pieces."""
    out = []
    for s in es.strokes:
        pts = np.concatenate([G.dense(p.kind, p.params, 9) for p in s.prims])
        a, b = np.round(pts[0], 3), np.round(pts[-1], 3)
        out.append(tuple(sorted([tuple(a), tuple(b)])))
    return sorted(out)


def test_parse():
    assert parse("corner45") == (45.0, False, False, False)
    assert parse("corner30+join") == (30.0, True, False, False)
    assert parse("corner45+join+dir+xorder") == (45.0, True, True, True)


def test_split_at_corner_not_at_smooth_joint():
    L = expr([seg((0, 0), (1, 0)), seg((1, 0), (1, 1))])          # 90 degree corner
    v = corner_canonical(L)
    assert len(v.es.strokes) == 2 and [tuple(m) for m in v.members] == [(0,), (0,)]
    S = expr([seg((0, 0), (1, 0)), seg((1, 0), (2, 0.1))])        # ~6 degrees: stays one piece
    assert len(corner_canonical(S).es.strokes) == 1


def test_pieces_are_smooth_and_geometry_preserved():
    for es in real_summaries(15):
        v = corner_canonical(es, angle=45.0)
        assert sum(len(s.prims) for s in v.es.strokes) == sum(len(s.prims) for s in es.strokes)
        for s in v.es.strokes:
            for a, b in zip(s.prims, s.prims[1:]):
                if a.kind != G.DOT and b.kind != G.DOT:
                    assert _ang(_tan(a, 1), _tan(b, 0)) <= 45.0 + 1e-6
        key = lambda e: sorted(tuple(np.round(G.dense(p.kind, p.params, 5), 9).ravel()) for s in e.strokes for p in s.prims)
        assert key(es) == key(v.es)                      # primitives are never re-fitted
        assert {i for m in v.members for i in m} == set(range(len(es.strokes)))


def test_join_undoes_a_pen_lift_on_a_smooth_curve():
    whole = expr([seg((0, 0), (1, 0)), seg((1, 0), (2, 0))])
    lifted = expr([seg((0, 0), (1, 0))], [seg((2, 0), (1, 0))])    # two strokes, second written backwards
    a, b = canonical(whole, "corner45+join"), canonical(lifted, "corner45+join")
    assert len(a.es.strokes) == len(b.es.strokes) == 1
    assert b.info["n_join"] == 1 and tuple(b.members[0]) == (0, 1)
    assert _keyset(a.es) == _keyset(b.es)


def test_join_does_not_cross_a_corner_or_a_gap():
    corner = expr([seg((0, 0), (1, 0))], [seg((1, 0), (1, 1))])
    gap = expr([seg((0, 0), (1, 0))], [seg((1.5, 0), (2.5, 0))])
    assert len(canonical(corner, "corner45+join").es.strokes) == 2
    assert len(canonical(gap, "corner45+join").es.strokes) == 2


def test_piece_set_invariant_to_reversal_and_permutation():
    rng = np.random.default_rng(0)
    for es in real_summaries(15):
        ref = _keyset(canonical(es, "corner45+join").es)
        assert _keyset(canonical(P.reverse(es, "all").es, "corner45+join").es) == ref
        assert _keyset(canonical(P.permute(es, "global", rng).es, "corner45+join").es) == ref


def test_piece_set_mostly_invariant_to_stroke_splitting():
    ss = real_summaries(25)
    same = sum(_keyset(canonical(P.split_strokes(es, 2).es, "corner45+join").es) == _keyset(canonical(es, "corner45+join").es) for es in ss)
    assert same >= 0.8 * len(ss)          # exact when the cut is not next to another stroke end


def _seq(es):
    return [np.round(np.concatenate([G.dense(p.kind, p.params, 5) for p in s.prims]), 6).tolist() for s in es.strokes]


def test_full_canonical_form_is_identical_under_reversal_and_permutation():
    """with +dir+xorder the ORDERED, DIRECTED piece list no longer depends on writing direction or order
    (closed loops keep the writer's start point, so only open pieces are compared point by point)."""
    rng = np.random.default_rng(1)
    spec, same, n = "corner45+join+dir+xorder", 0, 0
    for es in real_summaries(15):
        a = canonical(es, spec).es
        for v in (P.reverse(es, "all"), P.permute(es, "global", rng)):
            b = canonical(v.es, spec).es
            assert len(a.strokes) == len(b.strokes)
            n += 1; same += _seq(a) == _seq(b)
    assert same == n


def test_dir_makes_piece_order_within_a_stroke_independent_of_writing_direction():
    spec = "corner45+join+dir"
    for es in real_summaries(15):
        a, b = canonical(es, spec).es, canonical(P.reverse(es, "all").es, spec).es
        assert _seq(a) == _seq(b)
