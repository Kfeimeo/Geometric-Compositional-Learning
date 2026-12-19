from pathlib import Path

import numpy as np
import pytest

from geonesy.recognition.summary import ExprSummary
from geonesy.v02 import geom as G

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "results" / "model.pkl"
VAL_CACHE = ROOT / "results" / "cache" / "summ_val_1702.pkl"


def seg(a, b):
    return G.make_prim(G.SEG, (np.array(a, float), np.array(b, float)))


def arc(c, r, t0, dth):
    return G.make_prim(G.ARC, (np.array(c, float), float(r), float(t0), float(dth)))


def bez(P):
    return G.make_prim(G.BEZ, (np.array(P, float),))


def dot(c):
    c = np.array(c, float)
    from geonesy.recognition.summary import PrimSummary, K_SAMPLES
    return PrimSummary(G.DOT, np.repeat(c[None], K_SAMPLES, 0), 0.0, 0.0, 0.0, (c,))


def expr(*strokes):
    """strokes: lists of primitives -> ExprSummary (unit 1, origin 0)."""
    return ExprSummary(1.0, np.zeros(2), [G.stroke_from_prims(list(s)) for s in strokes], tuple(range(len(strokes))))


def fixture_summary():
    from geonesy.data.inkml import read_ink
    from geonesy.recognition.summary import summarise
    return summarise(read_ink(ROOT / "tests" / "fixtures" / "sample.inkml"))


def real_summaries(n=25):
    import pickle
    if not VAL_CACHE.exists():
        pytest.skip("primitive cache not available (run the experiments first)")
    ss = pickle.load(open(VAL_CACHE, "rb"))
    return [s for s in ss[: 2 * n] if not isinstance(s, Exception)][:n]


def v01():
    if not MODEL.exists():
        pytest.skip("results/model.pkl not available (run scripts/train.py)")
    from geonesy.recognition.pipeline import Recognizer
    return Recognizer.load(MODEL)
