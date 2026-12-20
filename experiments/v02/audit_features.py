"""Stage I audit – measured segmentation sensitivity of every feature (v0.1: 110 dims; v0.2: I/T/R/D blocks).
Real perturbation tests on the ground-truth symbols of the development set; changes are normalised by the
train-only robust scale (make_scales.py).  Output: results/v02/audit/feature_invariance.csv (+ copy in results/audit)."""
import shutil
from multiprocessing import Pool
from common import *
from geonesy.recognition.features import symbol_features, FEATURE_NAMES
from geonesy.v02 import features2 as F2, perturb as P

EXACT = ["sub_prims_k3_uniform", "sub_prims_k3_random", "sub_prims_k10_arclen", "split_strokes_k2", "split_strokes_k3",
         "reverse_all", "reverse_random", "permute_global", "merge_exact", "seg2bez"]
APPROX = ["arc2bez", "duplicate", "raw_resample_x2", "raw_resample_x0.5", "raw_split_k2"]
TRANSFORMS = EXACT + APPROX


def theory(name: str) -> str:
    """A-priori expectation from the definition (to be confronted with the measurement)."""
    n = name.split(":", 1)[-1]
    if name.startswith("I:"):
        return "strict: line integral of the centerline measure / exact extent"
    if name.startswith("T:"):
        return "approx: canonical graph, degree-2 vertices dissolved; tolerance-dependent"
    if name.startswith("R:"):
        return "approx: raster of merged geometry (pixel noise, artificial width)"
    if n.startswith("n_strokes"):
        return "sensitive: counts physical strokes"
    if n in ("n_dot", "n_seg", "n_arc", "n_bez", "n_prims"):
        return "sensitive: counts fitted primitives"
    if n.startswith(("dir8_", "traj", "first_", "last_")) or n in ("signed_turning/2pi", "frac_len_first_stroke"):
        return "temporal: depends on direction and/or stroke order"
    if n == "abs_turning/2pi":
        return "approx: sum of |turning| per primitive (corners between primitives not counted)"
    if n == "min_closure":
        return "sensitive: min over strokes of start-end distance"
    if n == "frac_len_curved":
        return "sensitive: depends on primitive type"
    if n.startswith(("zone", "dens")):
        return "approx: additive measure sampled with 8 chords per primitive"
    return "approx: bbox / length from 9 samples per primitive"


def variant(name, es, groups, ink_path, seed):
    rng = np.random.default_rng(seed)
    if name.startswith("sub_prims"):
        _, _, k, mode = name.split("_"); return P.sub_prims(es, int(k[1:]), mode, rng)
    if name.startswith("split_strokes"):
        return P.split_strokes(es, int(name[-1]))
    if name.startswith("reverse"):
        return P.reverse(es, name.split("_")[1], rng)
    if name == "permute_global":
        return P.permute(es, "global", rng)
    if name == "merge_exact":
        return P.merge_within(es, groups)
    if name in ("seg2bez", "arc2bez"):
        return P.substitute(es, name)
    if name == "duplicate":
        return P.duplicate(es, rng, p=1.0)
    from geonesy.data.inkml import read_ink
    ink = read_ink(ink_path)
    if name.startswith("raw_resample"):
        return P.raw_variant(ink, "resample", factor=float(name.rsplit("x", 1)[1]))
    return P.raw_variant(ink, "split", k=2)


def _work(arg):
    k, it, es, gt = arg
    if isinstance(es, Exception) or not gt["groups"]:
        return None
    groups = [g[1] for g in gt["groups"]]
    f = lambda e, v: np.array([np.concatenate([symbol_features(e, v.map_group(g)), F2.features_all(e, v.map_group(g))])
                               if v.map_group(g) else np.full(len(FEATURE_NAMES) + len(F2.ALL_NAMES), np.nan) for g in groups])
    v0 = P.identity(es)
    X0 = f(es, v0)
    out = {}
    for name in TRANSFORMS:
        v = variant(name, es, groups, it.inkml, stable_seed(0, it.stem, name))
        out[name] = np.abs(f(v.es, v) - X0)
    # H9: artificial pen width only exists for the raster block
    N = [F2._collect(es, g) for g in groups]
    out["pen_width_2_vs_4"] = np.array([np.concatenate([np.zeros(len(FEATURE_NAMES) + F2.SLICES["R"].start),
                                        np.abs(F2.region_block(F2.integral_block(n)[1], 2) - F2.region_block(F2.integral_block(n)[1], 4)),
                                        np.zeros(len(F2.ALL_NAMES) - F2.SLICES["R"].stop)]) for n in N])
    return out


if __name__ == "__main__":
    items, summ = load_split("val", DEV_SUBSET)
    gt = load_gt("val", items, summ, DEV_SUBSET)
    with Pool(4) as pool:
        R = [r for r in pool.imap(_work, [(k, it, es, g) for k, (it, es, g) in enumerate(zip(items, summ, gt))][::2], chunksize=8) if r]
    names = [("v0.1", n, n) for n in FEATURE_NAMES] + [("v0.2", n, n) for n in F2.ALL_NAMES]
    scale = np.concatenate([np.load(OUT / "audit/feature_scales_v01.npy"), np.load(OUT / "audit/feature_scales_inv.npy")])
    D = {t: np.concatenate([r[t] for r in R]) for t in list(TRANSFORMS) + ["pen_width_2_vs_4"]}
    rows, cat = [], {}
    for j, (fs, n, _) in enumerate(names):
        grp = n.split(":")[0] if fs == "v0.2" else ("stroke_count" if n.startswith("n_strokes") else "prim_count" if n in ("n_dot", "n_seg", "n_arc", "n_bez", "n_prims")
              else "zoning" if n.startswith("zone") else "dir8" if n.startswith("dir8") else "endpoints" if n.startswith(("first", "last"))
              else "trajectory" if n.startswith("traj") else "density" if n.startswith("dens") else "global")
        th = theory(n if fs == "v0.2" else "x:" + n)
        worst = {}
        for t, A in D.items():
            a = A[:, j]; a = a[~np.isnan(a)]
            if t == "pen_width_2_vs_4" and not n.startswith("R:"):
                continue
            nc = a / scale[j]
            r = {"feature_set": fs, "feature_name": n, "feature_group": grp, "theoretical_invariance": th, "transform": t,
                 "exact_transform": int(t in EXACT), "n_samples": len(a), "mean_absolute_change": a.mean(), "median_absolute_change": np.median(a),
                 "p95_absolute_change": np.percentile(a, 95), "normalized_change": nc.mean(), "p95_normalized_change": np.percentile(nc, 95),
                 "maximum_change": a.max(), "max_normalized_change": nc.max(), "affected_sample_ratio": float((nc > 0.05).mean()), "train_scale": scale[j]}
            rows.append(r)
            if t in EXACT:
                for k in ("normalized_change", "p95_normalized_change", "max_normalized_change", "affected_sample_ratio", "mean_absolute_change",
                          "median_absolute_change", "p95_absolute_change", "maximum_change"):
                    worst[k] = max(worst.get(k, 0), r[k])
        c = ("A" if worst["max_normalized_change"] < 1e-3 else "B" if worst["normalized_change"] < 0.05 and worst["affected_sample_ratio"] < 0.10
             else "D" if th.startswith("temporal") else "C")
        cat[(fs, n)] = c
        rows.append({"feature_set": fs, "feature_name": n, "feature_group": grp, "theoretical_invariance": th, "transform": "WORST_OVER_EXACT",
                     "exact_transform": 1, "n_samples": len(D[EXACT[0]]), "train_scale": scale[j], "category": c, **worst})
    for r in rows:
        r["category"] = cat[(r["feature_set"], r["feature_name"])]
    od = out_dir("audit")
    fields = ["feature_set", "feature_name", "feature_group", "theoretical_invariance", "category", "transform", "exact_transform", "n_samples",
              "mean_absolute_change", "median_absolute_change", "p95_absolute_change", "normalized_change", "p95_normalized_change",
              "maximum_change", "max_normalized_change", "affected_sample_ratio", "train_scale"]
    write_rows(od / "feature_invariance.csv", rows, fields)
    (ROOT / "results/audit").mkdir(exist_ok=True)
    shutil.copy(od / "feature_invariance.csv", ROOT / "results/audit/feature_invariance.csv")
    from collections import Counter
    summ_ = {fs: dict(Counter(c for (f, _), c in cat.items() if f == fs)) for fs in ("v0.1", "v0.2")}
    byblock = {b: dict(Counter(c for (f, n), c in cat.items() if f == "v0.2" and n.startswith(b + ":"))) for b in "ITRD"}
    per_t = {fs: {t: int(sum(1 for r in rows if r["feature_set"] == fs and r["transform"] == t and r["affected_sample_ratio"] >= 0.10)) for t in TRANSFORMS}
             for fs in ("v0.1", "v0.2")}
    jdump(od / "feature_invariance_summary.json", {
        "categories": {"A": "strict: max normalised change < 1e-3 under every exact transform", "B": "approximately invariant: mean normalised change < 0.05 and < 10 % samples affected (>0.05 scale)",
                       "C": "segmentation sensitive", "D": "temporal auxiliary (direction/order dependent by definition, measured sensitive)", "E": "unknown (none)"},
        "counts": summ_, "v0.2_by_block": byblock, "n_features_affected_ge10pct_samples_per_transform": per_t,
        "features_by_category_v0.1": {c: [n for (f, n), cc in cat.items() if f == "v0.1" and cc == c] for c in "ABCD"},
        "n_symbols": len(D[EXACT[0]]), "exact_transforms": EXACT, "other_transforms": APPROX + ["pen_width_2_vs_4"], "meta": run_meta()})
