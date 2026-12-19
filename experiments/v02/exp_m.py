"""Experiment M – concepts as structural objects.  Isolated development symbols (ground-truth grouping),
classifier family as everywhere else; training on a fixed train subset (first 3000 expressions of a seed-0
permutation) for all rows.  M1 (concept-use counts) is the v0.1 experiment F result, quoted, not re-run."""
import time
from multiprocessing import Pool
from common import *
from geonesy.recognition.symbols import GaussianMixtureClassifier
from geonesy.v02 import concepts2 as C2, features2 as F2, perturb as P

PERT = ["sub_prims_k3_random", "split_strokes_k2", "reverse_all", "permute_global"]
BASE = F2.columns("ITR")


def _feat(es, g):
    f2, f3, inst = C2.concept_features(es, g)
    return F2.features_all(es, g, "ITR")[BASE], f2, f3, C2.path_descriptors(es, g), [(i.kind, len(i.support)) for i in inst]


def _work(arg):
    from audit_features import variant
    k, it, es, gt, pert = arg
    if isinstance(es, Exception) or not gt["groups"]:
        return None
    groups = [g[1] for g in gt["groups"]]
    out = {"k": k, "y": [g[0] for g in gt["groups"]], "id": [_feat(es, g) for g in groups]}
    if pert:
        for name in PERT:
            v = variant(name, es, groups, it.inkml, stable_seed(0, it.stem, name))
            out[name] = [_feat(v.es, v.map_group(g)) for g in groups]
    return out


def collect(split, subset, n, pert):
    fn = Path(CACHE) / "v02_features" / f"concepts_{split}_{subset}_{n}.pkl"
    if fn.exists():
        return pickle.load(open(fn, "rb"))
    items, summ = load_split(split, subset)
    if n:
        sel = np.random.default_rng(0).permutation(len(items))[:n]
        items, summ = [items[i] for i in sel], [summ[i] for i in sel]
    gt = load_gt(split, items, summ, f"{subset}_m{n}")
    with Pool(4) as pool:
        R = [r for r in pool.map(_work, [(k, it, es, g, pert) for k, (it, es, g) in enumerate(zip(items, summ, gt))], chunksize=8) if r]
    pickle.dump(R, open(fn, "wb"), protocol=4)
    return R


if __name__ == "__main__":
    TR = collect("train", None, 3000, False)
    DV = collect("val", DEV_SUBSET, 0, True)
    ytr = [l for r in TR for l in r["y"]]
    yv = np.array([l for r in DV for l in r["y"]])
    ex = np.array([r["k"] for r in DV for _ in r["y"]])
    flat = lambda R, key: [x for r in R for x in r[key]]
    desc = np.concatenate([x[3] for x in flat(TR, "id")])
    scale = np.maximum(desc.std(0), 1e-3)
    rng = np.random.default_rng(0)
    protos = desc[rng.choice(len(desc), 24, replace=False)]
    for _ in range(25):                                   # k-means: automatic template discovery
        a = np.argmin((((desc[:, None] - protos[None]) / scale) ** 2).sum(-1), 1)
        protos = np.array([desc[a == j].mean(0) if (a == j).any() else protos[j] for j in range(24)])
    use = np.bincount(a, minlength=24)

    def mat(rows, which):
        parts = {"base": lambda x: x[0], "m2": lambda x: x[1], "m3": lambda x: x[2], "m4": lambda x: C2.template_histogram(x[3], protos, scale)}
        return np.array([np.concatenate([parts[w](x) for w in which]) for x in rows])
    variants = {"M0_geometric(I+T+R)": ("base",), "M2_base+structural_instances": ("base", "m2"),
                "M3_base+instances+predicates": ("base", "m2", "m3"), "M4_base+auto_templates": ("base", "m4"),
                "M2only_structural_instances": ("m2",), "M3only_instances+predicates": ("m2", "m3"), "M4only_auto_templates": ("m4",)}
    rows = []
    for name, which in variants.items():
        Xtr = mat(flat(TR, "id"), which)
        clf = GaussianMixtureClassifier(per_component=30, max_components=24, shrink=0.4, seed=0).fit(Xtr, ytr)
        cls = np.array(clf.classes)
        lp0 = clf.log_posterior(mat(flat(DV, "id"), which))
        order = np.argsort(-lp0, 1)[:, :5]
        top0 = cls[order[:, 0]]
        b = paired_bootstrap((top0 == yv).astype(float), groups=ex)
        r = {"variant": name, "dim": Xtr.shape[1], "n_train_symbols": len(ytr), "n_dev_symbols": len(yv), "top1": b["mean"], "top1_lo": b["lo"],
             "top1_hi": b["hi"], "top5": float((cls[order] == yv[:, None]).any(1).mean())}
        for pn in PERT:
            tp = cls[np.argmax(clf.log_posterior(mat(flat(DV, pn), which)), 1)]
            r[f"sir_{pn}"] = float((tp == top0).mean()); r[f"cpr_{pn}"] = float((tp == yv)[top0 == yv].mean())
        r["sir_mean"] = float(np.mean([r[f"sir_{p}"] for p in PERT]))
        rows.append(r)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k in ("variant", "dim", "top1", "top5", "sir_mean")}, flush=True)
    # reuse statistics and instance canonicality
    from collections import Counter, defaultdict
    per_class = defaultdict(Counter); tot = Counter(); nsym = Counter()
    for x, l in zip(flat(DV, "id"), yv):
        nsym[l] += 1
        for kind, _ in x[4]:
            per_class[kind][l] += 1; tot[kind] += 1
    reuse = {k: {"instances": tot[k], "instances_per_symbol": tot[k] / len(yv), "n_classes_using(>=20% of their symbols)": sum(1 for l, c in per_class[k].items() if c >= 0.2 * nsym[l]),
                 "top_classes": [l for l, _ in per_class[k].most_common(6)]} for k in C2.KINDS}
    same = {pn: float(np.mean([sorted(k for k, _ in a[4]) == sorted(k for k, _ in b[4]) for a, b in zip(flat(DV, "id"), flat(DV, pn))])) for pn in PERT}
    od = out_dir("experiment_m")
    write_rows(od / "experiment_m.csv", rows)
    jdump(od / "experiment_m.json", {"rows": rows, "concept_reuse": reuse, "instance_multiset_unchanged_under_perturbation": same,
          "auto_templates": {"n": 24, "prototype_usage_train": use.tolist(), "descriptor": ["cx", "cy", "chord_dx", "chord_dy", "length", "bbox_w", "bbox_h", "turning/pi"],
                             "prototypes": protos.round(3).tolist()},
          "M1_reference_from_v0.1_experiment_F(not re-run)": {"val_top1_no_concepts": 0.8801, "manual": 0.8741, "auto": 0.8708, "hybrid": 0.8571},
          "not_measured": ["description length gain of M2-M4 (the v0.1 MDL is defined on qualitative programs, not on these instance features)",
                           "structure gain / compositional generalisation gain / candidate reduction at expression level (concept instances are not yet wired into the parser)"],
          "meta": run_meta()})
