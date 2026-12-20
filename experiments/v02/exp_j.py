"""Experiment J – feature ablation.  Same training data (full train split: ground-truth symbols + the same
junk supports), same classifier family and hyper-parameters, same evaluation (isolated development symbols
with ground-truth grouping); only the feature set changes.  Robustness is measured on the SAME perturbed
instances for every feature set."""
import time
from multiprocessing import Pool
from common import *
from build_features import build, _f
from geonesy.recognition.features import FEATURE_NAMES
from geonesy.recognition.symbols import GaussianMixtureClassifier
from geonesy.v02 import features2 as F2, perturb as P

PERT = ["sub_prims_k3_random", "split_strokes_k2", "reverse_all", "permute_global", "merge_exact", "raw_resample_x2", "raw_split_k2"]
EXACT = PERT[:5]
NV = len(FEATURE_NAMES)


def feature_sets():
    cat = {}
    for r in read_rows(OUT / "audit/feature_invariance.csv"):
        if r["transform"] == "WORST_OVER_EXACT" and r["feature_set"] == "v0.1":
            cat[r["feature_name"]] = r["category"]
    inv = lambda b: (NV + F2.columns(b)).tolist()
    v01 = list(range(NV))
    return {
        "J0_original110": v01,
        "J1_remove_sensitive(C,D)": [i for i, n in enumerate(FEATURE_NAMES) if cat[n] in "AB"],
        "J1b_remove_sensitive(C)_keep_temporal": [i for i, n in enumerate(FEATURE_NAMES) if cat[n] in "ABD"],
        "J2_integral": inv("I"), "J3_topology": inv("T"), "J4_region": inv("R"),
        "J5_integral+topology": inv("IT"), "J6_integral+topology+region": inv("ITR"),
        "J7_invariant+temporal": inv("ITRD"),
        "J7b_original110+invariant": v01 + inv("ITR"),
    }


def _pert(arg):
    from audit_features import variant
    k, it, es, gt = arg
    if isinstance(es, Exception) or not gt["groups"]:
        return None
    groups = [g[1] for g in gt["groups"]]
    out = {"k": k, "y": [g[0] for g in gt["groups"]], "id": np.array([_f(es, g) for g in groups])}
    for name in PERT:
        v = variant(name, es, groups, it.inkml, stable_seed(0, it.stem, name))
        out[name] = np.array([_f(v.es, v.map_group(g)) if v.map_group(g) else np.full(NV + len(F2.ALL_NAMES), np.nan, np.float32) for g in groups])
    return out


def dev_perturbed():
    fn = Path(CACHE) / "v02_features" / "dev_perturbed.pkl"
    if fn.exists():
        return pickle.load(open(fn, "rb"))
    items, summ = load_split("val", DEV_SUBSET)
    gt = load_gt("val", items, summ, DEV_SUBSET)
    with Pool(4) as pool:
        R = [r for r in pool.map(_pert, [(k, it, es, g) for k, (it, es, g) in enumerate(zip(items, summ, gt))], chunksize=8) if r]
    d = {"y": [l for r in R for l in r["y"]], "expr": np.array([r["k"] for r in R for _ in r["y"]]),
         **{n: np.concatenate([r[n] for r in R]) for n in ["id"] + PERT}}
    pickle.dump(d, open(fn, "wb"), protocol=4)
    return d


if __name__ == "__main__":
    D, V = build("train"), dev_perturbed()
    Xtr = np.concatenate([D["gt_X"], D["junk_time4"]]).astype(np.float64)
    ytr = list(D["gt_y"]) + ["<junk>"] * len(D["junk_time4"])
    yv, ex = np.array(V["y"]), V["expr"]
    names_all = list(FEATURE_NAMES) + F2.ALL_NAMES
    od = out_dir("experiment_j")
    rows, per_class, models = [], {}, {}
    for name, cols in feature_sets().items():
        cols = np.array(cols)
        t0 = time.time()
        clf = GaussianMixtureClassifier(per_component=30, max_components=24, shrink=0.4, seed=0).fit(Xtr[:, cols], ytr)
        ttrain = time.time() - t0
        cls = np.array(clf.classes); jj = list(cls).index("<junk>")
        scale = np.maximum(np.maximum(Xtr[: len(D["gt_y"]), cols].std(0), 1e-3),
                           (np.percentile(Xtr[:20000, cols], 75, 0) - np.percentile(Xtr[:20000, cols], 25, 0)) / 1.349)

        def post(X):
            lp = clf.log_posterior(X.astype(np.float64)); lp[:, jj] = -np.inf
            return lp
        X0 = V["id"][:, cols]
        for _ in range(2):                                   # warm-up + timed run
            t0 = time.perf_counter(); lp0 = post(X0); tinf = (time.perf_counter() - t0) / len(X0)
        order = np.argsort(-lp0, 1)[:, :10]
        hit = cls[order] == yv[:, None]
        top0 = cls[order[:, 0]]
        labs = sorted(set(yv))
        f1 = []
        for l in labs:
            tp = ((top0 == l) & (yv == l)).sum(); fp = ((top0 == l) & (yv != l)).sum(); fn_ = ((top0 != l) & (yv == l)).sum()
            f1.append(2 * tp / max(2 * tp + fp + fn_, 1))
        per_class[name] = {l: float((top0 == l)[yv == l].mean()) for l in labs}
        r = {"feature_set": name, "dim": len(cols), "n_train": len(ytr), "n_dev_symbols": len(yv), "n_components": clf.stats.get("n_components"),
             **{f"top{k}": float(hit[:, :k].any(1).mean()) for k in (1, 3, 5, 10)}, "macro_f1": float(np.mean(f1)),
             "train_seconds": ttrain, "infer_ms_per_symbol(classifier)": tinf * 1e3, "model_mb": len(pickle.dumps(clf)) / 2 ** 20}
        b = paired_bootstrap(hit[:, 0].astype(float), groups=ex); r.update(top1_lo=b["lo"], top1_hi=b["hi"])
        sirs, cprs, drifts = [], [], []
        for pn in PERT:
            Xp = V[pn][:, cols]; ok = ~np.isnan(Xp).any(1)
            tp_ = cls[np.argmax(post(Xp[ok]), 1)]
            sir = float((tp_ == top0[ok]).mean()); cpr = float((tp_ == yv[ok])[top0[ok] == yv[ok]].mean())
            dr = float((np.abs(Xp[ok] - X0[ok]) / scale).mean())
            r.update({f"sir_{pn}": sir, f"cpr_{pn}": cpr, f"drift_{pn}": dr, f"acc_{pn}": float((tp_ == yv[ok]).mean())})
            if pn in EXACT:
                sirs.append(sir); cprs.append(cpr); drifts.append(dr)
        r.update(sir_exact_mean=float(np.mean(sirs)), sir_exact_min=float(np.min(sirs)), cpr_exact_mean=float(np.mean(cprs)),
                 drift_exact_mean=float(np.mean(drifts)))
        rows.append(r)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k in ("feature_set", "dim", "top1", "top5", "macro_f1", "sir_exact_mean", "sir_exact_min", "cpr_exact_mean", "train_seconds")}, flush=True)
    write_rows(od / "experiment_j.csv", rows)
    jdump(od / "experiment_j.json", {"rows": rows, "per_class_accuracy": per_class, "perturbations": PERT, "exact_perturbations": EXACT,
                                     "feature_time_ms_per_symbol": "see timing.json", "meta": run_meta()})
