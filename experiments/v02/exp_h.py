"""Experiment H – segmentation invariance of a recogniser.

For every development expression and every perturbation (H1..H8, negative controls H10) record:
expression level (H-D): prediction vs ground truth and vs the unperturbed prediction (normalised symLG
sets), geometric error; isolated-symbol level (H-C, ground-truth grouping mapped through the evidence
mapping): top-1, posterior JS divergence, feature drift.  H-A = summary-level (exact, no refit),
H-B = raw-level (refit) injection.
Usage: python experiments/v02/exp_h.py [--system v01] [--limit N] [--variants quick]
"""
import argparse, time
from multiprocessing import Pool
from common import *
from systems import get_system, symbol_scorer

SEEDS = (0, 1, 2)


def variant_specs(which="full"):
    S = []          # (name, family, level, needs_seed, parameter)
    for k in (2, 3, 5, 10):
        for mode in ("uniform", "arclen", "random"):
            S.append((f"H1_subprims_{mode}_k{k}", "H1", "summary", mode == "random", k))
    for k in (2, 3, 5, 10):
        S.append((f"H2_split_exact_k{k}", "H2", "summary", False, k))
        S.append((f"H2_split_refit_k{k}", "H2", "raw", False, k))
    for f in (0.5, 0.75, 1.0, 1.5, 2.0, 4.0, 8.0):
        S.append((f"H3_resample_x{f}", "H3", "raw", False, f))
    S += [("H4_reverse_one", "H4", "summary", True, 1), ("H4_reverse_random", "H4", "summary", True, 2),
          ("H4_reverse_all", "H4", "summary", False, 3), ("H4_reverse_all_refit", "H4", "raw", False, 3)]
    S += [("H5_permute_adjacent", "H5", "summary", True, 1), ("H5_permute_local", "H5", "summary", True, 2),
          ("H5_permute_global", "H5", "summary", True, 3), ("H5_permute_dots_bars_last", "H5", "summary", False, 0)]
    S += [("H6_merge_exact", "H6", "summary", False, 0), ("H6_merge_bridge_refit", "H6", "raw", False, 0)]
    S += [("H7_seg2bez", "H7", "summary", False, 0), ("H7_arc2bez", "H7", "summary", False, 0)]
    S += [("H8_duplicate", "H8", "summary", True, 0)]
    S += [(f"H10_{c}", "H10", "control", False, 0) for c in ("del_plus_bar", "del_eq_bar", "del_frac_bar",
                                                           "open_closed", "sup_to_baseline")]
    if which == "quick":
        keep = ("H1_subprims_uniform_k3", "H1_subprims_uniform_k10", "H2_split_exact_k2", "H2_split_exact_k3",
                "H2_split_refit_k2", "H3_resample_x2.0", "H4_reverse_all", "H5_permute_global",
                "H5_permute_dots_bars_last", "H6_merge_exact", "H7_seg2bez", "H8_duplicate", "H10_del_frac_bar",
                "H10_sup_to_baseline")
        S = [s for s in S if s[0] in keep]
    return S


def make_variant(name, es, gt, ink_path, seed):
    from geonesy.v02 import perturb as P
    rng = np.random.default_rng(seed)
    groups = [g[1] for g in gt["groups"]]
    fam, rest = name.split("_", 1)
    if fam == "H1":
        _, mode, k = rest.split("_")
        return P.sub_prims(es, int(k[1:]), mode, rng)
    if fam == "H2" and "exact" in rest:
        return P.split_strokes(es, int(rest.rsplit("k", 1)[1]))
    if fam == "H4" and "refit" not in rest:
        return P.reverse(es, rest.split("_")[1], rng)
    if fam == "H5":
        return P.permute(es, rest.split("_", 1)[1], rng)
    if name == "H6_merge_exact":
        return P.merge_within(es, groups)
    if fam == "H7":
        return P.substitute(es, rest)
    if fam == "H8":
        return P.duplicate(es, rng)
    if fam == "H10":
        return P.control(es, rest, gt["groups"], gt["edges"], rng)
    from geonesy.data.inkml import read_ink
    ink = read_ink(ink_path)                         # legal input only
    if fam == "H2":
        return P.raw_variant(ink, "split", k=int(rest.rsplit("k", 1)[1]))
    if fam == "H3":
        return P.raw_variant(ink, "resample", factor=float(rest.rsplit("x", 1)[1]))
    if fam == "H4":
        return P.raw_variant(ink, "reverse")
    if fam == "H6":
        return P.raw_variant(ink, "merge", groups=groups)
    raise ValueError(name)


def _js(lp, lq):
    p, q = np.exp(lp), np.exp(lq)
    m = np.maximum((p + q) / 2, 1e-300)
    f = lambda a: np.where(a > 0, a * (np.log(np.maximum(a, 1e-300)) - np.log(m)), 0).sum(1)
    return (f(p) + f(q)) / 2


_G = {}


def _init(system, which, scale):
    _G.update(system=system, specs=variant_specs(which), scale=scale)


def _work(arg):
    k, it, es, gt = arg
    from geonesy.v02 import perturb as P
    sysm = get_system(_G["system"])
    feat, clf = symbol_scorer(_G["system"])
    if isinstance(es, Exception) or not gt["ok"]:
        return [], []
    gset = sets_of(gt["labels"], gt["edges"])
    cls = np.array(clf.classes)
    groups = gt["groups"]

    def run(v):
        t0 = time.perf_counter()
        r = sysm.recognize_summary(v.es)
        dt = time.perf_counter() - t0
        ps = rec_sets(r)
        X = np.array([feat(v.es, v.map_group(g[1])) if v.map_group(g[1]) else np.full(len(_G["scale"]), np.nan)
                      for g in groups]) if groups else np.zeros((0, len(_G["scale"])))
        ok = ~np.isnan(X).any(1) if len(X) else np.zeros(0, bool)
        lp = np.full((len(X), len(cls)), np.nan)
        if ok.any():
            lp[ok] = clf.log_posterior(X[ok])
        return r, ps, dt, X, lp

    r0, p0, dt0, X0, lp0 = run(P.identity(es))
    top0 = cls[np.nanargmax(np.where(np.isnan(lp0), -np.inf, lp0), 1)] if len(lp0) else np.array([])
    erows, srows = [], []
    base = {"expr": k, "stem": it.stem, "n_strokes": len(es.strokes), "n_gt_symbols": len(groups)}
    erows.append({**base, "variant": "identity", "family": "H0", "level": "summary", "seed": 0, "exact_geom": 1,
                  "correct": int(p0 == gset), "same_expr": 1, "same_struct": 1, "rel_jaccard": 1.0, "chamfer": 0.0,
                  "hausdorff": 0.0, "score": r0.score, "seconds": dt0, "n_strokes_var": len(es.strokes), "param": 0})
    for name, fam, level, needs_seed, param in _G["specs"]:
        for seed in (SEEDS if needs_seed else (0,)):
            try:
                v = make_variant(name, es, gt, it.inkml, stable_seed(seed, it.stem, name))
            except Exception as e:                       # never drop silently
                erows.append({**base, "variant": name, "family": fam, "level": level, "seed": seed, "error": repr(e)[:80]})
                continue
            if v is None:
                continue
            r, ps, dt, X, lp = run(v)
            ge = P.geometry_error(es, v.es)
            jac = len(ps[1] & p0[1]) / max(len(ps[1] | p0[1]), 1) if (ps[1] or p0[1]) else 1.0
            erows.append({**base, "variant": name, "family": fam, "level": level, "seed": seed, "exact_geom": int(v.exact),
                          "correct": int(ps == gset), "same_expr": int(ps == p0),
                          "same_struct": int({p for p, _ in ps[0]} == {p for p, _ in p0[0]}), "rel_jaccard": jac,
                          "chamfer": ge["chamfer"], "hausdorff": ge["hausdorff"], "score": r.score, "seconds": dt,
                          "n_strokes_var": len(v.es.strokes), "param": param,
                          "n_prims_var": sum(len(s.prims) for s in v.es.strokes if s is not None)})
            if fam == "H10" or not len(X):
                continue
            ok = ~np.isnan(lp).any(1) & ~np.isnan(lp0).any(1)
            if not ok.any():
                continue
            top = cls[np.argmax(lp[ok], 1)]
            js = _js(lp0[ok], lp[ok])
            drift = np.abs(X[ok] - X0[ok]) / _G["scale"]
            for j, gi in enumerate(np.nonzero(ok)[0]):
                srows.append({"expr": k, "variant": name, "family": fam, "seed": seed, "label": groups[gi][0],
                              "top0": top0[gi], "top": top[j], "js": float(js[j]), "drift_mean": float(drift[j].mean()),
                              "drift_max": float(drift[j].max()), "d_logp_true": float(
                                  lp[gi, list(cls).index(groups[gi][0])] - lp0[gi, list(cls).index(groups[gi][0])])
                              if groups[gi][0] in cls else float("nan")})
    return erows, srows


def summarise(erows, srows):
    by, out = {}, []
    for r in erows:
        if "error" not in r:
            by.setdefault(r["variant"], []).append(r)
    ident = {r["expr"]: r for r in by.get("identity", [])}
    sby = {}
    for r in srows:
        sby.setdefault(r["variant"], []).append(r)
    for name, rows in by.items():
        ex = np.array([r["expr"] for r in rows])
        c1 = np.array([r["correct"] for r in rows], float)
        c0 = np.array([ident[r["expr"]]["correct"] for r in rows], float)
        same = np.array([r["same_expr"] for r in rows], float)
        ch = np.array([r["chamfer"] for r in rows], float)
        d = {"variant": name, "family": rows[0]["family"], "level": rows[0]["level"], "param": rows[0]["param"],
             "n_rows": len(rows), "n_expr": len(set(ex)), "n_seeds": len({r["seed"] for r in rows}),
             "acc_orig": c0.mean(), "acc": c1.mean()}
        b = paired_bootstrap(c1, c0, groups=ex); d.update(delta_acc=b["mean"], delta_acc_lo=b["lo"], delta_acc_hi=b["hi"])
        b = paired_bootstrap(same, groups=ex); d.update(sir_expr=b["mean"], sir_expr_lo=b["lo"], sir_expr_hi=b["hi"])
        d["sir_struct"] = float(np.mean([r["same_struct"] for r in rows]))
        d["sir_relation"] = float(np.mean([r["rel_jaccard"] for r in rows]))
        d["cpr"] = float(c1[c0 == 1].mean()) if (c0 == 1).any() else float("nan")
        d.update(CC=int(((c0 == 1) & (c1 == 1)).sum()), CW=int(((c0 == 1) & (c1 == 0)).sum()),
                 WC=int(((c0 == 0) & (c1 == 1)).sum()), WW_same=int(((c0 == 0) & (c1 == 0) & (same == 1)).sum()),
                 WW_changed=int(((c0 == 0) & (c1 == 0) & (same == 0)).sum()))
        d.update(chamfer_median=float(np.nanmedian(ch)), hausdorff_median=float(np.nanmedian([r["hausdorff"] for r in rows])),
                 near_zero_geom=int((ch < 1e-3).sum()), near_zero_geom_changed=int(((ch < 1e-3) & (same == 0)).sum()),
                 seconds_median=float(np.median([r["seconds"] for r in rows])),
                 strokes_ratio=float(np.mean([r["n_strokes_var"] / max(r["n_strokes"], 1) for r in rows])))
        d["ds"] = 1 - d["sir_expr"] if d["family"] == "H10" else float("nan")
        s = sby.get(name)
        if s:
            lab = np.array([r["label"] for r in s]); t0 = np.array([r["top0"] for r in s]); t1 = np.array([r["top"] for r in s])
            sex = np.array([r["expr"] for r in s])
            b = paired_bootstrap((t0 == t1).astype(float), groups=sex)
            d.update(n_symbols=len(s), sym_acc_orig=float((t0 == lab).mean()), sym_acc=float((t1 == lab).mean()),
                     sir_symbol=b["mean"], sir_symbol_lo=b["lo"], sir_symbol_hi=b["hi"],
                     cpr_symbol=float((t1 == lab)[t0 == lab].mean()), js_mean=float(np.mean([r["js"] for r in s])),
                     js_p95=float(np.percentile([r["js"] for r in s], 95)),
                     drift_mean=float(np.mean([r["drift_mean"] for r in s])),
                     d_logp_true_mean=float(np.nanmean([r["d_logp_true"] for r in s])))
        out.append(d)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="v01"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--variants", default="full"); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    items, summ = load_split("val", DEV_SUBSET)
    gt = load_gt("val", items, summ, DEV_SUBSET)
    if a.limit:
        items, summ, gt = items[:a.limit], summ[:a.limit], gt[:a.limit]
    get_system(a.system)
    feat, clf = symbol_scorer(a.system)
    if a.system in ("v01", "K0"):
        sc = np.load(ROOT / "results/v02/audit" / "feature_scales_v01.npy")
    else:                                                # v0.2 systems carry their own train-only scale
        sc = np.asarray(get_system(a.system).meta["scale"], float)
    t0 = time.time()
    E, S = [], []
    with Pool(a.workers, initializer=_init, initargs=(a.system, a.variants, sc)) as pool:
        for i, (er, sr) in enumerate(pool.imap(_work, [(k, it, es, g) for k, (it, es, g) in enumerate(zip(items, summ, gt))], chunksize=4)):
            E += er; S += sr
            if i % 100 == 0:
                print(i, len(E), round(time.time() - t0), flush=True)
    od = out_dir("experiment_h")
    tag = a.system + ("" if a.variants == "full" else "_" + a.variants)
    fields = ["expr", "stem", "variant", "family", "level", "seed", "param", "exact_geom", "correct", "same_expr",
              "same_struct", "rel_jaccard", "chamfer", "hausdorff", "score", "seconds", "n_strokes", "n_strokes_var",
              "n_prims_var", "n_gt_symbols", "error"]
    write_rows(od / f"per_expression_{tag}.csv.gz", E, fields)
    write_rows(od / f"per_symbol_{tag}.csv.gz", S)
    summ_rows = summarise(E, S)
    write_rows(od / f"summary_{tag}.csv", summ_rows, sorted({k for r in summ_rows for k in r}, key=lambda k: (k != "variant", k)))
    jdump(od / f"summary_{tag}.json", {"system": a.system, "subset": DEV_SUBSET, "n_expressions": len(items),
                                       "n_errors": sum("error" in r for r in E), "seeds": SEEDS, "variants": summ_rows,
                                       "wall_seconds": time.time() - t0, "meta": run_meta()})
