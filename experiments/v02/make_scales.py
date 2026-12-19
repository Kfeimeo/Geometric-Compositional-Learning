"""Train-only feature scales (robust): max(std, IQR/1.349, floor) on ground-truth symbols of a fixed train subset."""
from common import *
from geonesy.recognition.features import symbol_features, FEATURE_NAMES
from geonesy.v02 import features2 as F2
from multiprocessing import Pool

def _f(arg):
    es, groups = arg
    return [(symbol_features(es, g[1]), F2.features_all(es, g[1])) for g in groups]

if __name__ == "__main__":
    items, summ = load_split("train")
    rng = np.random.default_rng(0)
    sel = sorted(rng.choice(len(items), 1500, replace=False))
    items, summ = [items[i] for i in sel], [summ[i] for i in sel]
    gt = load_gt("train", items, summ, "scale1500")
    with Pool(4) as p:
        R = [x for r in p.map(_f, [(es, g["groups"]) for es, g in zip(summ, gt) if not isinstance(es, Exception)], chunksize=20) for x in r]
    for tag, X, names in (("v01", np.array([r[0] for r in R]), FEATURE_NAMES), ("inv", np.array([r[1] for r in R]), F2.ALL_NAMES)):
        iqr = (np.percentile(X, 75, 0) - np.percentile(X, 25, 0)) / 1.349
        scale = np.maximum(np.maximum(X.std(0), iqr), 1e-3)          # floor keeps near-constant features stable
        np.save(out_dir("audit") / f"feature_scales_{tag}.npy", scale)
        jdump(out_dir("audit") / f"feature_scales_{tag}.json", {"n_symbols": len(X), "n_expressions": len(items), "source": "train subset (seed 0, 1500 expressions)",
              "scale": dict(zip(names, scale)), "std": dict(zip(names, X.std(0))), "near_constant": [n for n, s in zip(names, X.std(0)) if s < 1e-3]})
