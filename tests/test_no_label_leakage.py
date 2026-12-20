"""No ground truth may reach the model at inference time (v0.2 modules)."""
import ast
import inspect
from pathlib import Path

import numpy as np
import pytest

import geonesy.v02 as V
from geonesy.data.inkml import InkInput
from v02_helpers import ROOT, real_summaries, v01

INFERENCE_MODULES = ["geom", "features2", "latent", "system", "inverse", "layout", "concepts2", "recon"]
FORBIDDEN = {"read_annotated", "read_symlg", "AnnotatedInk", "SymbolGT", "gt_groups", "read_mathml"}


@pytest.mark.parametrize("mod", INFERENCE_MODULES)
def test_inference_modules_do_not_touch_ground_truth_readers(mod):
    path = Path(V.__file__).parent / f"{mod}.py"
    if not path.exists():
        pytest.skip(f"{mod} not present")
    names = {n.id for n in ast.walk(ast.parse(path.read_text())) if isinstance(n, ast.Name)}
    names |= {a.name for n in ast.walk(ast.parse(path.read_text())) if isinstance(n, ast.ImportFrom) for a in n.names}
    names |= {n.attr for n in ast.walk(ast.parse(path.read_text())) if isinstance(n, ast.Attribute)}
    assert not (names & FORBIDDEN), names & FORBIDDEN


def test_ink_input_cannot_carry_truth():
    with pytest.raises(TypeError):
        InkInput(strokes=(), trace_ids=(), latex="x")          # no such field


def test_raw_perturbations_use_ink_only():
    from geonesy.data.inkml import read_ink
    from geonesy.v02 import perturb as P
    ink = read_ink(ROOT / "tests/fixtures/sample.inkml")
    v = P.raw_variant(ink, "split", k=2)
    assert all(isinstance(m, tuple) for m in v.members) and v.level == "raw"
    src = inspect.getsource(P.raw_variant)
    assert "read_annotated" not in src and "symlg" not in src


def test_recognition_runs_with_ground_truth_readers_disabled(monkeypatch):
    """Inference must not call any ground-truth reader: make them raise and recognise real expressions."""
    import geonesy.data.inkml as I
    import geonesy.data.symlg as S
    from geonesy.v02.latent import CandConfig
    from geonesy.v02.system import from_v01
    rec = v01()
    summ = real_summaries(4)

    def boom(*a, **k):
        raise AssertionError("ground truth accessed during inference")
    monkeypatch.setattr(I, "read_annotated", boom)
    monkeypatch.setattr(S, "read_symlg", boom)
    s = from_v01(rec, cand=CandConfig(mode="spatial", max_strokes=5), forced_moves=3, inverse=("equal", "frac"), marginal_T=1.0)
    for es in summ:
        r = s.recognize_summary(es)
        assert r.tree is not None and np.isfinite(r.score)


def test_inverse_feedback_signature_has_no_truth_argument():
    from geonesy.v02 import inverse
    for fn in (inverse.feedback, inverse.unapply_equal, inverse.unapply_frac):
        assert not ({"gt", "truth", "labels", "ann", "lg"} & set(inspect.signature(fn).parameters))
