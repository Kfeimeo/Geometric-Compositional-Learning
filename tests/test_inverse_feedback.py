"""Inverse (unapply) operators: constraint generation from model-side hypotheses and safe acceptance."""
import numpy as np

from geonesy.v02 import inverse as INV
from geonesy.v02.latent import CandConfig
from geonesy.v02.system import from_v01
from v02_helpers import expr, real_summaries, seg, v01


class _Sys:
    class clf:
        classes = ["-", "=", "x", "<junk>"]


def _pool(n, p_minus=0.9):
    cands = [(i,) for i in range(n)]
    lp = np.log(np.tile([p_minus, 0.05, 0.05, 1e-9], (n, 1)))
    return {"cands": cands, "index": {c: i for i, c in enumerate(cands)}, "lp_cls": lp}


class _Sym:
    def __init__(self, strokes, label="-", sid=0):
        self.strokes, self.label, self.sid = strokes, label, sid


def test_equal_unapply_yields_merge_constraint():
    es = expr([seg((0, 0), (1, 0))], [seg((0, 0.3), (1, 0.32))], [seg((3, -1), (3, 1))])
    best = {"syms": [_Sym((0,)), _Sym((1,)), _Sym((2,), "x")]}
    cons = INV.unapply_equal(_Sys, es, _pool(3), best)
    assert len(cons) == 1 and cons[0].forced == [((0, 1), "=")] and cons[0].op == "equal"
    best = {"syms": [_Sym((0, 1), "="), _Sym((2,), "x")]}                 # already explained as one symbol
    assert INV.unapply_equal(_Sys, es, _pool(3), best) == []


def test_equal_unapply_requires_model_evidence_and_geometry():
    es = expr([seg((0, 0), (1, 0))], [seg((0, 0.3), (1, 0.32))])
    best = {"syms": [_Sym((0,)), _Sym((1,))]}
    assert INV.unapply_equal(_Sys, es, _pool(2, p_minus=0.001), best) == []      # classifier does not see bars
    far = expr([seg((0, 0), (1, 0))], [seg((0, 3.0), (1, 3.0))])
    assert INV.unapply_equal(_Sys, far, _pool(2), best) == []                    # too far apart
    blocked = expr([seg((0, 0), (1, 0))], [seg((0, 0.6), (1, 0.6))], [seg((0.4, 0.2), (0.6, 0.4))])
    best3 = {"syms": [_Sym((0,)), _Sym((1,)), _Sym((2,), "x")]}
    assert INV.unapply_equal(_Sys, blocked, _pool(3), best3) == []               # something between the bars


def test_frac_constraint_forbids_mixing_numerator_and_denominator():
    es = expr([seg((0, 0), (2, 0))], [seg((0.8, -0.8), (1.2, -0.3))], [seg((0.8, 0.3), (1.2, 0.8))], [seg((0.9, 0.3), (1.0, 0.9))])

    class _Tree:
        label, sid, children = "x", 0, {}

    class _Parser:
        @staticmethod
        def to_lnode(node):
            return _Tree
    best = {"syms": [_Sym((0,), "-", 0)], "parser": _Parser, "node": None}
    cons = INV.unapply_frac(_Sys, es, _pool(4), best)
    assert len(cons) == 1 and cons[0].forced == [((0,), "-")]
    f = cons[0].forbid
    assert f((0, 1)) and f((1, 2)) and not f((2, 3)) and not f((1,)) and not f((0,))


def test_feedback_only_accepts_energy_improvements_and_logs():
    rec = v01()
    base = from_v01(rec, cand=CandConfig(mode="time", max_strokes=4))
    inv = from_v01(rec, cand=CandConfig(mode="time", max_strokes=4), inverse=("equal", "frac"))
    n_trig = 0
    for es in real_summaries(25):
        a, b = base.recognize_summary(es), inv.recognize_summary(es)
        log = b.stats.get("inverse", [])
        n_trig += len(log)
        for e in log:
            assert set(e) >= {"op", "why", "feasible", "energy_before", "accepted"}
            if e["accepted"]:
                assert e["energy_after"] > e["energy_before"] and "modification" in e
        if not any(e["accepted"] for e in log) and a.stats["relabelled"] == b.stats["relabelled"]:
            assert abs(a.score - b.score) < 1e-9                          # no accepted proposal -> identical result
        used = sorted(i for s in b.symbols for i in s.strokes) + list(b.unexplained)
        assert sorted(used) == [i for i, s in enumerate(es.strokes) if s is not None]
    assert n_trig > 0
