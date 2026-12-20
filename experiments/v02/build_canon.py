"""Corner-canonical systems (hypothesis C: segment at turning points, every piece is smooth).
Everything is rebuilt in the canonical piece space from the TRAIN split only: symbol classifier (ground-truth
symbols + junk supports of the matching candidate generator) and the consecutive-piece pair model.  Relation
model, label bigram, parser and v0.1 weights are shared with the K systems.
Usage: python build_canon.py [SPEC [PREFIX [SYSTEM ...]]]   e.g.  build_canon.py corner45+join+dir Cd 2w 2dw
(default: corner45+join, prefix C, all four systems)"""
import sys, time
from multiprocessing import Pool
from common import *
from geonesy.recognition.pipeline import Recognizer
from geonesy.recognition.symbols import GaussianMixtureClassifier
from geonesy.recognition.segment import pair_features
from geonesy.v02 import features2 as F2
from geonesy.v02.canon import canonical
from geonesy.v02.latent import CandConfig, SearchConfig, generate_candidates
from geonesy.v02.system import from_v01

SPEC = sys.argv[1] if len(sys.argv) > 1 else "corner45+join"
TAG = SPEC.replace("+", "_")
GENS = {"time8w": CandConfig(mode="time", max_strokes=8, gap=1.2), "spatial6": CandConfig(mode="spatial", max_strokes=6)}
PREFIX = sys.argv[2] if len(sys.argv) > 2 else "C"
ALL = {  # suffix: (feature blocks, junk/generator)
    "2w": ("inv:ITR", "time8w"), "2dw": ("inv:ITRD", "time8w"), "4": ("inv:ITR", "spatial6"), "4d": ("inv:ITRD", "spatial6")}
SYSTEMS = {PREFIX + k: v for k, v in ALL.items() if len(sys.argv) <= 3 or k in sys.argv[3:]}
FDIR = Path(CACHE) / "v02_features"


def _work(arg):
    k, es, groups = arg
    v = canonical(es, SPEC)
    ce = v.es
    rng = np.random.default_rng(stable_seed("junk", k))
    out = {"gt": [], "pairs": [], "n_pieces": len(ce.strokes), "n_strokes": len(es.strokes), "lost": 0, "sizes": []}
    owner, gset = {}, set()
    for gi, (lab, idx, _) in enumerate(groups):
        m = v.map_group(idx)
        if not m or {i for j in m for i in v.members[j]} != set(idx):     # a joined piece spans two symbols: not usable
            out["lost"] += 1
            continue
        gset.add(tuple(m)); out["sizes"].append(len(m))
        out["gt"].append((lab, F2.features_all(ce, m).astype(np.float32)))
        for j in m:
            owner[j] = gi
    for j in range(len(ce.strokes) - 1):
        if j in owner and j + 1 in owner:
            out["pairs"].append((pair_features(ce, j, j + 1), "merge" if owner[j] == owner[j + 1] else "split"))
    for name, cfg in GENS.items():
        neg = [g for g in generate_candidates(ce, cfg)[0] if g not in gset]
        sel = rng.choice(len(neg), min(6, len(neg)), replace=False) if neg else []
        out[name] = [F2.features_all(ce, neg[j]).astype(np.float32) for j in sel]
    return out


def build():
    fn = FDIR / f"train_canon_{TAG}.pkl"
    if fn.exists():
        return pickle.load(open(fn, "rb"))
    items, summ = load_split("train"); gt = load_gt("train", items, summ)
    with Pool(4) as pool:
        R = pool.map(_work, [(k, es, g["groups"]) for k, (es, g) in enumerate(zip(summ, gt)) if not isinstance(es, Exception)], chunksize=16)
    sizes = np.array([s for r in R for s in r["sizes"]])
    d = {"gt_X": np.array([x for r in R for _, x in r["gt"]]), "gt_y": [l for r in R for l, _ in r["gt"]],
         "pair_X": np.array([x for r in R for x, _ in r["pairs"]]), "pair_y": [y for r in R for _, y in r["pairs"]],
         "stats": {"spec": SPEC, "n_expressions": len(R), "pieces_per_stroke": float(sum(r["n_pieces"] for r in R) / sum(r["n_strokes"] for r in R)),
                   "gt_symbols_lost_to_cross_symbol_joins": int(sum(r["lost"] for r in R)), "n_gt_symbols": int(len(sizes)),
                   "pieces_per_symbol_cdf": {str(k): float((sizes <= k).mean()) for k in (1, 2, 3, 4, 6, 8, 10, 12)}}}
    for name in GENS:
        d[f"junk_{name}"] = np.array([x for r in R for x in r[name]])
    pickle.dump(d, open(fn, "wb"), protocol=4)
    return d


if __name__ == "__main__":
    t0 = time.time()
    D = build()
    print(D["stats"], round(time.time() - t0), "s", flush=True)
    rec = Recognizer.load(MODEL)
    pair = GaussianMixtureClassifier(per_component=400, max_components=24, shrink=0.2).fit(D["pair_X"], D["pair_y"])
    for name, (feat, gen) in SYSTEMS.items():
        c = F2.columns(feat.split(":")[1])
        X = np.concatenate([D["gt_X"][:, c], D[f"junk_{gen}"][:, c]]).astype(np.float64)
        y = list(D["gt_y"]) + ["<junk>"] * len(D[f"junk_{gen}"])
        clf = GaussianMixtureClassifier(per_component=30, max_components=24, shrink=0.4, seed=0).fit(X, y)
        s = from_v01(rec, clf=clf, pair_clf=pair, feat=feat, cand=GENS[gen], canon=SPEC,
                     search=SearchConfig(top_k=3, beam=24, unexplained=rec.seg_cfg.unexplained))
        s.bias = (0.0,) * 8                     # v0.1's per-stroke-count biases have no meaning for pieces
        s.name = name
        s.meta = {"scale": np.maximum(X[: len(D["gt_y"])].std(0), 1e-3), "canon": SPEC, "canon_stats": D["stats"],
                  "changes": [f"canon={SPEC}", f"features={feat}", f"candidates={gen}", "pair model retrained on pieces", "stroke-count biases removed"]}
        s.save(Path(CACHE) / f"system_{name}.pkl")
        print("registered", name, round(time.time() - t0), "s", flush=True)
    jdump(out_dir("experiment_k") / f"canon_stats_{TAG}.json", {**D["stats"], "pair_merge_fraction": float(np.mean(np.array(D["pair_y"]) == "merge")), "meta": run_meta()})
