"""K-best exact cover search: optimality on small instances, equivalence with the v0.1 DP, constraints."""
import itertools

import numpy as np
import pytest

from geonesy.v02.latent import SearchConfig, kbest_covers
from v02_helpers import real_summaries, v01


def _brute(n, cands, scores, unexplained):
    best = []

    def rec(mask, j, sc, used, un):
        while j < n and (mask >> j) & 1:
            j += 1
        if j == n:
            best.append((sc, tuple(sorted(used)), tuple(un))); return
        rec(mask | (1 << j), j + 1, sc + unexplained, used, un + [j])
        for c, S in enumerate(cands):
            m = sum(1 << i for i in S)
            if S[0] == j and not (m & mask):
                rec(mask | m, j + 1, sc + scores[c], used + [c], un)
    rec(0, 0, 0.0, [], [])
    return sorted(best, key=lambda b: -b[0])


@pytest.mark.parametrize("seed", range(6))
def test_kbest_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    n = 7
    cands = [(i,) for i in range(n)] + [tuple(sorted(c)) for k in (2, 3) for c in itertools.combinations(range(n), k) if rng.random() < 0.25]
    scores = rng.normal(-2, 2, len(cands))
    want = _brute(n, cands, scores, -5.0)
    got, _ = kbest_covers(n, [True] * n, cands, scores, SearchConfig(top_k=5, beam=10 ** 6, unexplained=-5.0))
    assert np.allclose([g[0] for g in got], [w[0] for w in want[:5]])
    assert tuple(sorted(got[0][1])) == want[0][1] and tuple(got[0][2]) == want[0][2]
    for s, used, un in got:                                         # every result is an exact cover with the stated score
        cover = sorted(i for c in used for i in cands[c]) + list(un)
        assert sorted(cover) == list(range(n))
        assert abs(s - sum(scores[c] for c in used) + 5.0 * len(un)) < 1e-9


def test_forced_and_forbidden():
    cands = [(0,), (1,), (2,), (0, 1), (1, 2), (0, 2)]
    scores = np.array([-1.0, -1.0, -1.0, -0.5, -0.4, -9.0])
    cfg = SearchConfig(top_k=3, beam=100, unexplained=-20.0)
    free, _ = kbest_covers(3, [True] * 3, cands, scores, cfg)
    assert sorted(free[0][1]) == [0, 4]
    forced, _ = kbest_covers(3, [True] * 3, cands, scores, cfg, forced=[5])      # non-contiguous support {0,2}
    assert 5 in forced[0][1] and sorted(forced[0][1]) == [1, 5] and all(5 in f[1] for f in forced)
    forb, _ = kbest_covers(3, [True] * 3, cands, scores, cfg, forbidden=lambda c: len(cands[c]) > 1)
    assert sorted(forb[0][1]) == [0, 1, 2]
    assert forced[0][0] <= free[0][0] and forb[0][0] <= free[0][0]              # constraints never increase the optimum


def test_dead_strokes_are_free_and_unexplained_is_paid():
    out, _ = kbest_covers(3, [True, False, True], [(0,), (2,)], np.array([-1.0, -50.0]), SearchConfig(top_k=2, unexplained=-3.0))
    assert out[0][2] == [2] and abs(out[0][0] + 4.0) < 1e-12


def test_equals_v01_dynamic_programme():
    """With time-contiguous candidates the cover search IS the v0.1 K-best DP (scores and supports)."""
    from geonesy.recognition.segment import segment
    from geonesy.v02.system import from_v01
    rec = v01()
    s2 = from_v01(rec)
    for es in real_summaries(25):
        ref = segment(es, rec.clf, rec.seg_cfg, rec.pair_clf)
        got, _ = s2.segmentations(es, s2.score_candidates(es))
        assert np.allclose([r[0] for r in ref], [g[0] for g in got], atol=1e-9)
        assert [[s.strokes for s in r[1]] for r in ref] == [[s.strokes for s in g[1]] for g in got]
        assert [r[2] for r in ref] == [g[2] for g in got]


def test_soft_time_cost_is_monotone():
    from geonesy.v02.latent import time_gap
    from geonesy.v02.system import from_v01
    rec = v01()
    es = real_summaries(3)[0]
    from geonesy.v02.latent import CandConfig
    a = from_v01(rec, cand=CandConfig(mode="spatial", max_strokes=4))
    b = from_v01(rec, cand=CandConfig(mode="spatial", max_strokes=4))
    b.search.lambda_t = 3.0
    pa, pb = a.score_candidates(es), b.score_candidates(es)
    for c, g in enumerate(pa["cands"]):
        assert abs((pa["scores"][c] - pb["scores"][c]) - 3.0 * np.log1p(time_gap(g))) < 1e-9
