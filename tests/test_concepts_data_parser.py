"""Mandatory tests 19, 20 (+ data loaders, predicates, fitting, grammar, parser)."""
import math
import os
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from geonesy.concepts.anti_unification import anti_unify, match, substitute, variables
from geonesy.concepts.library import Call, Concept, Library
from geonesy.concepts.mining import MiningConfig, mine, validate
from geonesy.concepts.programs import Dir, Sweep, Turn, show
from geonesy.core.expression import Expr
from geonesy.data.inkml import InkInput, read_annotated, read_ink
from geonesy.data.symlg import SymLG, read_symlg, write_symlg
from geonesy.geometry.fitting import FitConfig, extract_primitives, fit_segment_tls
from geonesy.grammar.hypergraph import SymHyp
from geonesy.grammar.parser import Parser, check_tree, dominator_chain
from geonesy.grammar.relations import ROLES, RelationModel
from geonesy.grammar.rules import (NIL, Delimited, Frac, LNode, Root, Seq, Sub, Sup, Sym, UnderOver, decompose,
                                   lnode_to_slt, slt_to_lnode, to_latex)
from geonesy.recognition.pipeline import LeakageError, Recognizer

FIX = Path(__file__).parent / "fixtures"


def seg(d): return Expr("Seg", (Dir(d),))
def arc(d, t, q): return Expr("Arc", (Dir(d), Turn(t), Sweep(q)))
def J(*a): return Expr("Join", a)
def S(*a): return Expr("Strokes", a)


def toy_corpus():
    c = Counter()
    for d in range(8):
        c[S(J(seg(2), arc(6, "cw", 2), seg(d)))] += 40            # stem + arch + variable exit
        c[S(J(seg(2), arc(6, "cw", 2)), seg(d))] += 30
        c[S(J(arc(d, "ccw", 1), seg(0), seg(4)))] += 5
    c[S(seg(0))] += 200
    return c


# 19 ---------------------------------------------------------------------------
def test_concept_invention_is_lossless_and_compresses():
    corpus = toy_corpus()
    lib, hist = mine(corpus, MiningConfig(max_concepts=4, min_uses=10))
    assert len(lib.concepts) >= 1
    for prog in corpus:
        comp = lib.compress(prog)
        assert lib.expand(comp) is prog                       # Expand(Compress(p)) = p
    assert hist[-1]["total_bits"] < hist[0]["total_bits"]     # MDL improves including the library cost
    c = lib.concepts[0]
    assert c.uses >= 10 and c.gain_bits > 0 and c.arg_sorts == tuple(v.params[1] for v in variables(c.body))
    assert any(lib.count_uses(lib.compress(p)) for p in corpus)
    # the stem+arch structure is found and is parameterised or reused across both stroke layouts
    assert any("Seg(↓)" in c.describe() and "Arc(↑, cw, 2q)" in c.describe() for c in lib.concepts)
    # held-out validation with a frozen library keeps only concepts that generalise
    held = Counter({S(J(seg(2), arc(6, "cw", 2), seg(1))): 10, S(seg(3)): 10})
    kept = validate(lib, held, vocab_size=40)
    assert 1 <= len(kept.concepts) <= len(lib.concepts) and all(c.val_gain_bits > 0 for c in kept.concepts)


def test_anti_unification_properties():
    a, b = J(seg(2), arc(6, "cw", 2), seg(0)), J(seg(2), arc(6, "cw", 2), seg(3))
    pat, sa, sb = anti_unify(a, b)
    assert substitute(pat, sa) is a and substitute(pat, sb) is b
    assert len(variables(pat)) == 1 and variables(pat)[0].params[1] == "Dir"
    assert match(pat, J(seg(2), arc(6, "cw", 2), seg(7))) is not None
    assert match(pat, J(seg(1), arc(6, "cw", 2), seg(7))) is None
    p2, s1, s2 = anti_unify(J(seg(1), seg(1)), J(seg(5), seg(5)))          # repeated disagreement -> ONE variable
    assert len(variables(p2)) == 1
    assert match(p2, J(seg(3), seg(4))) is None
    assert anti_unify(seg(1), Dir(1))[0] is None                            # sort clash


def test_nested_and_fragment_concepts_expand_exactly():
    lib = Library()
    from geonesy.concepts.anti_unification import Var
    lib.add(Concept("K1", J(seg(2), arc(6, "cw", 2)), fragment=True))
    lib.add(Concept("K2", J(Call("K1", []), Expr("Seg", (Var(0, "Dir"),))), fragment=True, arg_sorts=("Dir",)))
    p = S(J(seg(0), seg(2), arc(6, "cw", 2), seg(5), seg(1)), J(seg(2), arc(6, "cw", 2)))
    comp = lib.compress(p)
    assert "K2" in show(comp) and comp.size < p.size
    assert lib.expand(comp) is p


# 20 ---------------------------------------------------------------------------
def test_dataset_leakage_prevention(tmp_path):
    src = (FIX / "sample.inkml").read_text()
    ink = read_ink(FIX / "sample.inkml")
    assert type(ink) is InkInput and set(vars(ink)) == {"strokes", "trace_ids", "times", "has_width"}
    assert not any(isinstance(v, str) and ("frac" in v or "\\" in v) for v in vars(ink).values())
    ann = read_annotated(FIX / "sample.inkml")
    assert ann.latex and ann.symbols                                       # the file DOES contain ground truth
    # a poisoned copy: every annotation replaced by garbage, traces untouched
    import re
    poisoned = re.sub(r'<annotation type="truth">[^<]*</annotation>', '<annotation type="truth">WRONG</annotation>', src)
    poisoned = re.sub(r"<annotationXML.*?</annotationXML>", "", poisoned, flags=re.S)
    poisoned = re.sub(r"<traceGroup.*</traceGroup>", "", poisoned, flags=re.S)
    assert poisoned != src
    q = tmp_path / "zzz_wrong_name.inkml"
    q.write_text(poisoned)
    ink2 = read_ink(q)
    assert all(np.array_equal(a, b) for a, b in zip(ink.strokes, ink2.strokes))
    model = os.environ.get("GEONESY_MODEL", "results/model.pkl")
    if Path(model).exists():
        rec = Recognizer.load(model)
        r1, r2 = rec.recognize(ink), rec.recognize(ink2)
        assert r1.symlg() == r2.symlg() and r1.score == r2.score           # prediction is a function of strokes only
        with pytest.raises(LeakageError):
            rec.recognize(ann)                                             # annotated object is rejected
        with pytest.raises(LeakageError):
            rec.recognize({"strokes": ink.strokes, "latex": ann.latex})
    else:
        with pytest.raises(LeakageError):
            Recognizer(None, None).recognize(ann)
    # static guard: the inference modules never import the annotated reader
    root = Path(__file__).parents[1] / "src" / "geonesy"
    for mod in ("recognition/pipeline.py", "recognition/segment.py", "recognition/summary.py",
                "recognition/features.py", "grammar/parser.py", "grammar/relations.py", "geometry/fitting.py"):
        text = (root / mod).read_text()
        assert "read_annotated" not in text and "read_symlg" not in text and "mathml" not in text.lower(), mod


# data ---------------------------------------------------------------------------
def test_inkml_and_symlg_parsing():
    ann = read_annotated(FIX / "sample.inkml")
    assert len(ann.ink.strokes) == len(ann.ink.trace_ids) and all(s.shape[1] == 2 for s in ann.ink.strokes)
    used = [t for s in ann.symbols for t in s.trace_ids]
    assert set(used) <= set(ann.ink.trace_ids)
    g = read_symlg(FIX / "sample.lg")
    assert not g.issues and len(g.roots()) == 1 and set(r for _, _, r in g.edges) <= set(ROLES)
    assert {s.href for s in ann.symbols} == set(g.labels)                 # stroke-to-symbol alignment
    txt = write_symlg(g.labels, g.edges, "x")
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".lg", delete=False) as fh:
        fh.write(txt)
    g2 = read_symlg(fh.name)
    assert g2.as_sets() == g.as_sets()                                     # write/read round trip


def test_fitting_recovers_known_primitives():
    cfg = FitConfig(smooth=0)
    t = np.linspace(0, 1, 60)[:, None]
    line = np.array([0.0, 0.0]) + t * np.array([2.0, 1.0])
    fit = extract_primitives(line, 1.0, cfg=cfg)[0]
    assert [p.kind for p in fit.prims] == ["Segment"] and fit.max_err < 1e-9
    ang = np.linspace(0.2, 0.2 + 1.5 * math.pi, 80)
    circ = np.stack([1 + 0.8 * np.cos(ang), 2 + 0.8 * np.sin(ang)], 1)
    fa = extract_primitives(circ, 1.0, cfg=cfg)[0]
    assert [p.kind for p in fa.prims] == ["Arc"] and fa.max_err < 5e-3
    arcc = fa.prims[0].curve
    assert arcc.R == pytest.approx(0.8, rel=2e-2) and abs(arcc.dtheta) == pytest.approx(1.5 * math.pi, rel=2e-2)
    L = np.concatenate([np.array([0, 0]) + t * np.array([0, 1.0]), np.array([0, 1.0]) + t[1:] * np.array([1.0, 0])])
    fl = extract_primitives(L, 1.0, cfg=cfg)
    assert [p.kind for p in fl[0].prims] == ["Segment", "Segment"]         # corner split
    assert len(fl) >= 2 and fl[0].cost <= fl[1].cost                       # Top-K, best first
    assert fl[0].curve().length() == pytest.approx(2.0, abs=0.05)          # exactly joinable primitives
    p = fl[0].prims[1]
    assert p.stroke_id == 0 and 0 < p.raw_lo < p.raw_hi <= len(L) - 1      # provenance into raw samples
    dot = extract_primitives(np.array([[1.0, 1.0], [1.01, 1.0], [1.0, 1.01]]), 1.0)[0]
    assert dot.prims[0].kind == "Dot" and dot.prims[0].curve.radius.status == "unknown"
    # sampling-density invariance of the objective
    c1 = extract_primitives(L, 1.0, cfg=cfg)[0].cost
    c2 = extract_primitives(np.repeat(L, 3, axis=0), 1.0, cfg=cfg)[0].cost
    assert c1 == pytest.approx(c2, abs=1e-6)
    A, B, rms = fit_segment_tls(line + 0.0)
    assert rms < 1e-12 and np.allclose(B - A, [2, 1], atol=1e-9)


# grammar ------------------------------------------------------------------------
def test_slt_operators_roundtrip_and_latex():
    e = Frac(Seq(Sup(Sym("x"), Sym("2")), Sym("+"), Sym("1")), Sym("-"), Sym("y"))
    assert to_latex(e) == "\\frac { x ^ { 2 } + 1 } { y }"
    assert decompose(e) == ("Frac", e.args)                                # exact target decomposition
    big = Seq(UnderOver(Sym("\\sum"), Seq(Sym("i"), Sym("="), Sym("1")), Sym("n")),
              Sub(Sym("a"), Sym("i")), Sym("="), Root(Sym("\\sqrt"), Seq(Sym("b"), Sym("c"))),
              Delimited(Sym("("), Seq(Sym("x"), Sym("-"), Sym("x")), Sym(")")), e)
    head, _ = slt_to_lnode(big)
    assert lnode_to_slt(head) is big                                       # SLT -> relation tree -> SLT
    assert "x - x" in to_latex(big)                                        # layout only: no algebraic rewriting
    rels = Counter(r for _, _, r in head.edges())
    assert rels["Above"] == 2 and rels["Below"] == 2 and rels["Inside"] == 1 and rels["Sub"] == 1 and rels["Sup"] == 1


def box(cx, cy, w, h):
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def synthetic_relation_model(rng):
    """A relation model fitted on synthetic layouts (unit test only – NOT CROHME)."""
    from geonesy.predicates.layout import layout_residuals
    samples = []
    for _ in range(400):
        p = box(0, 0, rng.uniform(.5, .9), rng.uniform(.7, 1.1))
        n = lambda s: rng.normal(0, s)
        for lab in ("x", "2", "a"):
            samples.append(("Right", lab, "x", layout_residuals(p, box(1.0 + n(.1), n(.08), .7, .9))))
            samples.append(("Right", lab, "-", layout_residuals(p, box(1.0 + n(.1), n(.08), .7, .05))))
            samples.append(("Sup", lab, "2", layout_residuals(p, box(0.75 + n(.1), -0.65 + n(.08), .4, .5))))
            samples.append(("Sub", lab, "2", layout_residuals(p, box(0.75 + n(.1), 0.6 + n(.08), .4, .5))))
        wbar = rng.uniform(0.6, 5)
        bar = box(0, 0, wbar, 0.05)
        for cl in ("x", "2", "+"):
            sz = rng.uniform(0.35, 0.9)
            dx, dy = rng.uniform(-0.48, 0.48) * wbar, rng.uniform(0.35, 1.6)
            samples.append(("Above", "-", cl, layout_residuals(bar, box(dx, -dy, sz, sz))))
            samples.append(("Below", "-", cl, layout_residuals(bar, box(dx, dy, sz, sz))))
            samples.append(("Right", "-", cl, layout_residuals(bar, box(bar[2] + 0.6 + n(.1), n(.1), .6, .9))))
        rt = box(0, 0, 2.0, 1.4)
        samples.append(("Inside", "\\sqrt", "x", layout_residuals(rt, box(0.2 + n(.3), 0.1 + n(.05), .6, .8))))
        samples.append(("Right", "\\sqrt", "x", layout_residuals(rt, box(1.6 + n(.1), 0.1 + n(.05), .6, .8))))
    return RelationModel(min_count=30).fit(samples)


def test_parser_superscript_subscript_fraction_example():
    rng = np.random.default_rng(0)
    rel = synthetic_relation_model(rng)
    # layout of   (x^2 + a_2) / y  =  2      -- y axis pointing down
    spec = [("x", box(0.0, -0.8, .7, .9)), ("2", box(0.75, -1.45, .4, .5)), ("+", box(1.7, -0.8, .7, .7)),
            ("a", box(2.8, -0.8, .7, .9)), ("2", box(3.55, -0.2, .4, .5)),
            ("-", box(1.8, 0.0, 4.6, .05)), ("y", box(1.8, 0.8, .7, .9)),
            ("=", box(5.0, 0.0, .7, .5)), ("2", box(6.1, 0.0, .7, .9))]
    order = rng.permutation(len(spec))                                    # parser must not depend on input order
    syms = [SymHyp(i, (i,), spec[j][0], 0.0, spec[j][1]) for i, j in enumerate(order)]
    parser = Parser(rel)
    best = parser.parse(syms)
    assert best and check_tree(best[0])                                   # each symbol used exactly once
    tree = parser.to_lnode(best[0])
    assert to_latex(lnode_to_slt(tree)) == "\\frac { x ^ { 2 } + a _ { 2 } } { y } = 2"
    assert any("--Above-->" in l for l in parser.derivation(best[0]))     # explainable derivation
    bar = next(s for s in syms if s.label == "-")
    xs = next(s for s in syms if s.label == "x")
    assert dominator_chain(xs, syms) == [bar]                             # the bar acts as FractionBar here ...
    minus_only = [SymHyp(0, (0,), "a", 0, box(0, 0, .7, .9)), SymHyp(1, (1,), "-", 0, box(1.0, 0, .7, .05)),
                  SymHyp(2, (2,), "x", 0, box(2.0, 0, .7, .9))]
    p2 = Parser(rel)
    assert to_latex(lnode_to_slt(p2.to_lnode(p2.parse(minus_only)[0]))) == "a - x"   # ... and as Minus here
    assert p2.memo and all(isinstance(k, frozenset) for k in p2.memo)     # chart keyed by covered support


def test_predicates_are_distinct_notions():
    from geonesy.geometry import Arc, Segment
    from geonesy.predicates import Closed, EndpointTouch, Intersect, Parallel, Perpendicular, SmoothJoin, Tangent
    h, v = Segment([0, 0], [2, 0]), Segment([1, -1], [1, 1])
    assert Intersect().holds(h, v) and not EndpointTouch().holds(h, v)     # crossing but no endpoint contact
    l = Segment([2, 0], [2, 1])
    assert EndpointTouch().holds(h, l) and not SmoothJoin().holds(h, l)    # corner: touch but not smooth
    a = Arc([2, 1], 1.0, -math.pi / 2, math.pi / 2)
    assert SmoothJoin().holds(h, a)
    assert Perpendicular().holds(h, v) and not Parallel().holds(h, v)
    assert Parallel().residual(h, Segment([0, 1], [2, 1])) == 0.0
    circ = Arc([0, 0], 1.0, 0.0, 2 * math.pi)
    assert Closed().holds(circ) and not Closed().holds(h)
    assert Tangent().holds(Segment([-1, 1], [1, 1]), circ) and not Intersect().crossings(Segment([-1, 1.2], [1, 1.2]), circ)
    pr = Parallel()
    proj = pr.project(Segment([0, 1], [2, 1.5]), h)                        # Type-C projection of a latent curve
    assert abs(pr.residual(h, proj)) < 1e-12
    s = pr.fit_sigma([(h, Segment([0, 1], [2, 1 + d])) for d in (-.1, .05, .2)])
    assert 0 < s < 0.2 and "det" in pr.explain(h, v)["formula"]
