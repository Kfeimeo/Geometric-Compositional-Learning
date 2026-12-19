"""Stage III candidate generation: spatial evidence graph, soft time, explicit budgets."""
import numpy as np

from geonesy.recognition.dataset import candidate_groups
from geonesy.v02.latent import CandConfig, bbox_gap, evidence_graph, generate_candidates, time_gap
from v02_helpers import expr, fixture_summary, seg


def _delayed_stroke_expr():
    # stroke 0 and stroke 2 form one symbol ("+" vertical bar drawn late), stroke 1 is far away
    return expr([seg((0, 0), (1, 0))], [seg((5, 0), (6, 0.2))], [seg((0.5, -0.5), (0.5, 0.5))])


def test_time_mode_equals_v01_generator():
    es = fixture_summary()
    got, st = generate_candidates(es, CandConfig(mode="time", max_strokes=4, gap=0.6))
    assert got == candidate_groups(es, 4, 0.6) and st["n"] == len(got)


def test_spatial_finds_noncontiguous_support():
    es = _delayed_stroke_expr()
    t, _ = generate_candidates(es, CandConfig(mode="time", max_strokes=4))
    s, st = generate_candidates(es, CandConfig(mode="spatial", max_strokes=6))
    assert (0, 2) not in t and (0, 2) in s
    assert st["n_noncontiguous"] == 1 and time_gap((0, 2)) == 1
    assert all((i,) in s for i in range(3))                       # singletons are always candidates
    assert (0, 1) not in s and (0, 1, 2) not in s                  # far stroke is never joined


def test_candidates_are_connected_sorted_unique():
    es = fixture_summary()
    c, _ = generate_candidates(es, CandConfig(mode="spatial", max_strokes=5))
    assert len(c) == len(set(c)) and all(tuple(sorted(g)) == g for g in c)
    adj = evidence_graph(es, 0.6)
    for g in c:
        seen, stack = {g[0]}, [g[0]]
        while stack:
            for j, _ in adj[stack.pop()]:
                if j in g and j not in seen:
                    seen.add(j); stack.append(j)
        assert seen == set(g)


def test_no_size_limit_of_four_and_budgets_are_logged():
    es = expr(*[[seg((0.1 * i, 0), (0.1 * i, 1))] for i in range(9)])           # nine touching strokes
    c, st = generate_candidates(es, CandConfig(mode="spatial", max_strokes=7, max_per_seed=1000, max_total=100000))
    assert max(len(g) for g in c) == 7 and st["pruned_size"] > 0
    c2, st2 = generate_candidates(es, CandConfig(mode="spatial", max_strokes=7, max_per_seed=5))
    assert len(c2) < len(c) and st2["pruned_budget_seed"] > 0
    c3, st3 = generate_candidates(es, CandConfig(mode="spatial", max_strokes=7, max_per_seed=1000, max_time_gap=0))
    assert all(time_gap(g) == 0 for g in c3) and st3["pruned_time_gap"] > 0


def test_candidate_set_is_order_free_up_to_relabelling():
    """The spatial generator does not depend on stroke order (only on geometry) when budgets do not bind."""
    from geonesy.v02 import perturb as P
    es = fixture_summary()
    cfg = CandConfig(mode="spatial", max_strokes=4, max_per_seed=10 ** 6, max_total=10 ** 6)
    a = {frozenset(g) for g in generate_candidates(es, cfg)[0]}
    v = P.permute(es, "global", np.random.default_rng(0))
    b = {frozenset(v.members[i][0] for i in g) for g in generate_candidates(v.es, cfg)[0]}
    assert a == b


def test_bbox_gap():
    assert bbox_gap((0, 0, 1, 1), (2, 0, 3, 1)) == 1 and bbox_gap((0, 0, 1, 1), (0.5, 0.5, 2, 2)) == 0
