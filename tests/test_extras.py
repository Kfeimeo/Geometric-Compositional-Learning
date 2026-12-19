"""MathML parser, offline tracing, two-phase normalisation, e-graph limits."""
import math
import random
from pathlib import Path

import numpy as np

from geonesy.canonical.egraph import EGraph, Limits
from geonesy.canonical.normalizer import N, normalize
from geonesy.canonical.variants import random_variant
from geonesy.core.expression import Join, Rev, Xform, from_curve
from geonesy.data.inkml import InkInput, read_annotated
from geonesy.data.mathml import canonical_label, parse_mathml
from geonesy.data.symlg import SymLG, read_symlg
from geonesy.geometry import Arc, Bezier, Segment, generic
from geonesy.offline.trace import image_to_ink, thin, trace
from geonesy.operators import Translate, UniformScale, join, slice_curve

FIX = Path(__file__).parent / "fixtures"


def test_mathml_tree_equals_symlg_ground_truth():
    ann = read_annotated(FIX / "sample.inkml")
    t = parse_mathml(ann.mathml, canonical_labels=True)
    g = read_symlg(FIX / "sample.lg")
    assert not t.issues
    assert SymLG(labels=t.labels, edges=t.edges).as_sets() == g.as_sets()
    assert canonical_label("sin") == "\\sin" and canonical_label(",") == "COMMA" and canonical_label("x") == "x"


def test_offline_trace_recovers_polylines():
    img = np.full((60, 120), 255, np.uint8)
    img[28:33, 10:110] = 0                       # thick horizontal bar
    img[5:55, 58:63] = 0                         # thick vertical bar crossing it
    sk = thin(img < 128)
    assert sk.sum() < (img < 128).sum() / 3      # thinned
    ink = image_to_ink(img)
    assert type(ink) is InkInput and len(ink.strokes) == 2          # cut at the junction, re-joined by good continuation
    assert sorted(len(s) for s in ink.strokes)[0] > 30
    xs = np.concatenate([s[:, 0] for s in ink.strokes])
    assert xs.min() < 20 and xs.max() > 100


def test_two_phase_normalisation_cancels_transforms_exactly_on_arbitrary_floats():
    """Found on real fitted strokes (Experiment B): pushing T and then T^-1 into
    leaf parameters rounds twice; composing them first is exact."""
    rng = np.random.default_rng(3)
    for _ in range(30):
        p = rng.normal(size=(4, 2)) * 3.7
        a, b = from_curve(Segment(p[0], p[1])), from_curve(Bezier([p[1], p[2], p[3], p[0] + 0.3]))
        e = Join(a, b)
        T = Translate(0.5, -0.25).compose(UniformScale(4.0))
        v = Xform(T.inverse(), Xform(T, Rev(Rev(e))))
        n, prov = normalize(v)
        assert n is N(e) and prov.restore(n) is v
    r = random.Random(0)
    base = Join(from_curve(Segment([0.1, 0.7], [1.3, 0.2])), from_curve(Arc([1.3, 1.2], 1.0, -math.pi / 2, 1.1)))
    for _ in range(40):
        assert N(random_variant(base, r, depth=4, exact=True)) is N(base)


def test_partial_length_is_exact_across_join_breakpoints():
    s, a = Segment([0, 0], [1, 0]), Arc([1, 1], 1.0, -math.pi / 2, math.pi / 2)
    b = Bezier([[2, 1], [2, 2], [3, 2], [3, 3]])
    j = join(s, a, b)
    left, right = slice_curve(j, 0, 0.4), slice_curve(j, 0.4, 1)
    assert abs(left.length() + right.length() - j.length()) < 1e-9
    assert abs(generic.partial_length(j, 0.0, 0.4) - 0.4 * j.length()) < 1e-6


def test_egraph_limits_stop_inside_an_iteration():
    base = Join(*[from_curve(Segment([i, 0.1 * i], [i + 1, 0.1 * (i + 1)])) for i in range(8)])
    eg = EGraph()
    eg.add_expr(Rev(Rev(base)))
    st = eg.saturate(limits=Limits(max_iters=50, max_nodes=10 ** 6, max_seconds=0.02))
    assert st["stop"] in ("time limit", "saturated") and st["seconds"] < 2.0
