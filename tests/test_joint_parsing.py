"""Joint inference: control configuration == v0.1, canonical-class marginalisation, forced moves."""
import numpy as np

from geonesy.data.symlg import SymLG
from geonesy.v02.system import SystemV2, from_v01
from v02_helpers import real_summaries, v01


def _sets(r):
    pn, pr = SymLG(labels=r.labels(), edges=r.edges()).as_sets()
    return frozenset(pn), frozenset(pr)


def test_control_configuration_reproduces_v01():
    rec = v01()
    s2 = from_v01(rec)
    for es in real_summaries(30):
        a, b = rec.recognize_summary(es), s2.recognize_summary(es)
        assert _sets(a) == _sets(b) and abs(a.score - b.score) < 1e-6
        assert a.unexplained == b.unexplained


class _Fake(SystemV2):
    @staticmethod
    def canonical_key(c):
        return c["class"]

    @staticmethod
    def derivation_key(c):
        return c["deriv"]


def test_marginalisation_over_canonical_classes():
    s = _Fake(None, None, marginal_T=1.0)
    A = [{"total": -1.0, "class": "A", "deriv": 1}]
    B = [{"total": -1.3, "class": "B", "deriv": 2}, {"total": -1.3, "class": "B", "deriv": 3}]
    best, st = s._select(A + B)
    assert best["class"] == "B" and st["n_classes"] == 2          # two distinct derivations of B outweigh A
    s.marginal_T = 0.0
    assert s._select(A + B)[0]["class"] == "A"                    # max rule picks the single best derivation


def test_duplicate_derivations_do_not_inflate():
    s = _Fake(None, None, marginal_T=1.0)
    A = [{"total": -1.0, "class": "A", "deriv": 1}]
    B = [{"total": -1.3, "class": "B", "deriv": 2}] * 5           # the SAME derivation reached five times
    best, st = s._select(A + B)
    assert best["class"] == "A" and st["n_derivations"] == 2


def test_low_temperature_limit_is_max():
    s = _Fake(None, None, marginal_T=1e-3)
    c = [{"total": -1.0, "class": "A", "deriv": 1}, {"total": -1.3, "class": "B", "deriv": 2}, {"total": -1.3, "class": "B", "deriv": 3}]
    assert s._select(c)[0]["class"] == "A"


def test_forced_moves_never_decrease_energy_and_keep_exact_cover():
    rec = v01()
    base = from_v01(rec)
    joint = from_v01(rec, forced_moves=4)
    for es in real_summaries(10):
        a, b = base.recognize_summary(es), joint.recognize_summary(es)
        if b.stats.get("relabelled") == 0 and a.stats.get("relabelled") == 0:
            assert b.score >= a.score - 1e-9
        used = sorted(i for s in b.symbols for i in s.strokes) + list(b.unexplained)
        assert sorted(used) == [i for i, s in enumerate(es.strokes) if s is not None]
