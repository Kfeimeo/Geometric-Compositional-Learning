"""Train the classifiers of the v0.2 model matrix and register the systems (results/cache/system_*.pkl).
Everything except the stated factor is shared with v0.1: relation model, pair model, label bigram, parser,
and the weights tuned for v0.1 (unexplained=-14, w_pair=0.5, w_lm=2)."""
import copy, sys, time
from common import *
from build_features import build, add_junk, EXTRA
from geonesy.recognition.features import FEATURE_NAMES
from geonesy.recognition.pipeline import Recognizer
from geonesy.recognition.symbols import GaussianMixtureClassifier
from geonesy.v02 import features2 as F2
from geonesy.v02.latent import CandConfig, SearchConfig
from geonesy.v02.system import SystemV2, from_v01

NV = len(FEATURE_NAMES)
SYSDIR = Path(CACHE)


def cols_of(feat):
    return np.arange(NV) if feat == "v01" else NV + F2.columns(feat.split(":")[1])


def train_clf(D, feat, junk):
    fn = SYSDIR / "v02_features" / f"clf_{feat.replace(':', '-')}_{junk}.pkl"
    if fn.exists():
        return pickle.load(open(fn, "rb"))
    c = cols_of(feat)
    X = np.concatenate([D["gt_X"][:, c], D[f"junk_{junk}"][:, c]]).astype(np.float64)
    y = list(D["gt_y"]) + ["<junk>"] * len(D[f"junk_{junk}"])
    t0 = time.time()
    clf = GaussianMixtureClassifier(per_component=30, max_components=24, shrink=0.4, seed=0).fit(X, y)
    clf.stats["train_seconds"] = time.time() - t0
    clf.stats["scale"] = np.maximum(X[: len(D["gt_y"])].std(0), 1e-3)
    pickle.dump(clf, open(fn, "wb"))
    print("trained", feat, junk, round(time.time() - t0), "s", flush=True)
    return clf


def register(name, s):
    s.name = name
    s.meta["scale"] = s.clf.stats.get("scale")
    s.save(SYSDIR / f"system_{name}.pkl")


BASE = {  # name: (feat, junk set, candidate config)
    "K0r": ("v01", "time4", CandConfig(mode="time", max_strokes=4)),
    "K1": ("v01", "time8", CandConfig(mode="time", max_strokes=8)),
    "K2": ("inv:ITR", "time4", CandConfig(mode="time", max_strokes=4)),
    "K2d": ("inv:ITRD", "time4", CandConfig(mode="time", max_strokes=4)),
    "K3": ("v01", "spatial6", CandConfig(mode="spatial", max_strokes=6)),
    "K4": ("inv:ITR", "spatial6", CandConfig(mode="spatial", max_strokes=6)),
    "K4d": ("inv:ITRD", "spatial6", CandConfig(mode="spatial", max_strokes=6)),
    # diagnostic-driven variants: the 0.6-unit spatial gate turned out to be the dominant hard constraint
    "K1w": ("v01", "time4w", CandConfig(mode="time", max_strokes=4, gap=1.2)),
    "K2w": ("inv:ITR", "time4w", CandConfig(mode="time", max_strokes=4, gap=1.2)),
    "K2dw": ("inv:ITRD", "time4w", CandConfig(mode="time", max_strokes=4, gap=1.2)),
    "K3w": ("v01", "spatial6w", CandConfig(mode="spatial", max_strokes=6, gap=1.2)),
    "K4w": ("inv:ITR", "spatial6w", CandConfig(mode="spatial", max_strokes=6, gap=1.2)),
    "K4dw": ("inv:ITRD", "spatial6w", CandConfig(mode="spatial", max_strokes=6, gap=1.2)),
}

if __name__ == "__main__":
    D = build("train")
    for n, c in EXTRA.items():
        D[f"junk_{n}"] = add_junk(n, c)
    rec = Recognizer.load(MODEL)
    for name, (feat, junk, cand) in BASE.items():
        s = from_v01(rec, clf=train_clf(D, feat, junk), feat=feat, cand=cand,
                     search=SearchConfig(top_k=3, beam=24, unexplained=rec.seg_cfg.unexplained))
        s.bias = tuple(rec.seg_cfg.bias) + (0.0,) * 4
        register(name, s)
    print("registered", list(BASE))
