"""Isolated-symbol accuracy in the corner-canonical piece space (same protocol as experiment J: ground-truth
grouping, classifier trained on TRAIN ground-truth symbols only, evaluated on the dev subset)."""
import sys
from common import *
from geonesy.recognition.symbols import GaussianMixtureClassifier
from geonesy.v02 import features2 as F2
from geonesy.v02.canon import canonical

if __name__ == "__main__":
    items, summ = load_split("val", DEV_SUBSET); gt = load_gt("val", items, summ, DEV_SUBSET)
    rows = []
    for spec in sys.argv[1:] or ["corner45+join", "corner45+join+dir", "corner45+join+dir+xorder"]:
        D = pickle.load(open(Path(CACHE) / "v02_features" / f"train_canon_{spec.replace('+', '_')}.pkl", "rb"))
        X, y, ex = [], [], []
        for k, (es, g) in enumerate(zip(summ, gt)):
            if isinstance(es, Exception):
                continue
            v = canonical(es, spec)
            for lab, idx, _ in g["groups"]:
                m = v.map_group(idx)
                if m and {i for j in m for i in v.members[j]} == set(idx):
                    X.append(F2.features_all(v.es, m)); y.append("COMMA" if lab == "," else lab); ex.append(k)
        X = np.array(X); y = np.array(y)
        for blocks in ("ITR", "ITRD"):
            c = F2.columns(blocks)
            clf = GaussianMixtureClassifier(per_component=30, max_components=24, shrink=0.4, seed=0).fit(D["gt_X"][:, c].astype(np.float64), ["COMMA" if l == "," else l for l in D["gt_y"]])
            lp = clf.log_posterior(X[:, c]); cls = np.array(clf.classes)
            hit = (cls[lp.argmax(1)] == y).astype(float)
            b = paired_bootstrap(hit, groups=np.array(ex))
            rows.append({"canon": spec, "features": blocks, "n_symbols": len(y), "top1": float(hit.mean()), "top1_lo": b["lo"], "top1_hi": b["hi"]})
            print(rows[-1], flush=True)
    jdump(out_dir("experiment_j") / "canon_symbols.json", {"rows": rows, "note": "compare with experiment J: J6 (I+T+R, original strokes) and J7 (I+T+R+D)", "meta": run_meta()})
