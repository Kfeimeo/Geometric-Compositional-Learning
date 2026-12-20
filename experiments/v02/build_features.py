"""Feature matrices for all v0.2 classifiers (cached): ground-truth symbols of the full train split and
junk supports sampled (6 / expression, seed 0) from each candidate generator.  Both the 110-dim v0.1
vector and the 185-dim v0.2 vector (blocks I,T,R,D) are stored so that Experiment J only selects columns."""
from multiprocessing import Pool
from common import *
from geonesy.recognition.features import symbol_features
from geonesy.v02 import features2 as F2
from geonesy.v02.latent import CandConfig, generate_candidates

GENS = {"time4": CandConfig(mode="time", max_strokes=4), "time8": CandConfig(mode="time", max_strokes=8),
        "spatial6": CandConfig(mode="spatial", max_strokes=6)}
FDIR = Path(CACHE) / "v02_features"


def _f(es, idx):
    return np.concatenate([symbol_features(es, idx), F2.features_all(es, idx)]).astype(np.float32)


def _work(arg):
    k, es, groups = arg
    rng = np.random.default_rng(stable_seed("junk", k))
    out = {"gt": [(k, lab, _f(es, idx)) for lab, idx, _ in groups]}
    gset = {g[1] for g in groups}
    for name, cfg in GENS.items():
        neg = [g for g in generate_candidates(es, cfg)[0] if g not in gset]
        sel = rng.choice(len(neg), min(6, len(neg)), replace=False) if neg else []
        out[name] = [(k, _f(es, neg[j])) for j in sel]
    return out


def build(split="train", limit=None, subset=None):
    FDIR.mkdir(parents=True, exist_ok=True)
    fn = FDIR / f"{split}_{subset or 'all'}_{limit or 'full'}.pkl"
    if fn.exists():
        return pickle.load(open(fn, "rb"))
    items, summ = load_split(split, subset)
    if limit:
        items, summ = items[:limit], summ[:limit]
    gt = load_gt(split, items, summ, subset if not limit else f"{subset}_{limit}")
    with Pool(4) as pool:
        R = pool.map(_work, [(k, es, g["groups"]) for k, (es, g) in enumerate(zip(summ, gt)) if not isinstance(es, Exception)], chunksize=16)
    d = {"gt_X": np.array([x for r in R for _, _, x in r["gt"]]), "gt_y": [l for r in R for _, l, _ in r["gt"]],
         "gt_expr": np.array([k for r in R for k, _, _ in r["gt"]])}
    for name in GENS:
        d[f"junk_{name}"] = np.array([x for r in R for _, x in r[name]])
    pickle.dump(d, open(fn, "wb"), protocol=4)
    return d


EXTRA = {"time4w": CandConfig(mode="time", max_strokes=4, gap=1.2), "spatial6w": CandConfig(mode="spatial", max_strokes=6, gap=1.2)}
_E = {}


def _junk_work(arg):
    k, es, groups = arg
    rng = np.random.default_rng(stable_seed("junk", k))
    gset = {g[1] for g in groups}
    neg = [g for g in generate_candidates(es, _E["cfg"])[0] if g not in gset]
    sel = rng.choice(len(neg), min(6, len(neg)), replace=False) if neg else []
    return [_f(es, neg[j]) for j in sel]


def add_junk(name, cfg, split="train"):
    """junk supports of an additional generator (ground-truth features are shared)."""
    fn = FDIR / f"{split}_junk_{name}.npy"
    if fn.exists():
        return np.load(fn)
    _E["cfg"] = cfg
    items, summ = load_split(split)
    gt = load_gt(split, items, summ)
    with Pool(4) as pool:
        R = pool.map(_junk_work, [(k, es, g["groups"]) for k, (es, g) in enumerate(zip(summ, gt)) if not isinstance(es, Exception)], chunksize=16)
    X = np.array([x for r in R for x in r])
    np.save(fn, X)
    return X


if __name__ == "__main__":
    import time
    t0 = time.time()
    d = build("train")
    print({k: (v.shape if hasattr(v, "shape") else len(v)) for k, v in d.items()}, round(time.time() - t0), "s")
    for n, c in EXTRA.items():
        print(n, add_junk(n, c).shape, round(time.time() - t0), "s", flush=True)
    d = build("val", subset=DEV_SUBSET)
    print({k: (v.shape if hasattr(v, "shape") else len(v)) for k, v in d.items()}, round(time.time() - t0), "s")
