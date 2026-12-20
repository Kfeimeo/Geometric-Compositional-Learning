"""Registry of recognisers compared in v0.2 (every system: .recognize_summary(es) -> Recognition)."""
from common import *

_SYS = {}


def get_system(name: str):
    if name in _SYS:
        return _SYS[name]
    from geonesy.recognition.pipeline import Recognizer
    if name in ("v01", "K0"):
        s = Recognizer.load(MODEL)
    else:
        import pickle
        s = pickle.load(open(ROOT / "results" / "cache" / f"system_{name}.pkl", "rb"))
    _SYS[name] = s
    return s


def symbol_scorer(name: str):
    """-> (feature fn (es, idx) -> x, classifier) used for isolated-symbol diagnostics."""
    s = get_system(name)
    if hasattr(s, "feat_fn"):
        return s.feat_fn, s.clf
    from geonesy.recognition.features import symbol_features
    return symbol_features, s.clf
