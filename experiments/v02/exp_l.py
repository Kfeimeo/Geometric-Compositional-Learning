"""Experiment L – generic composition.  Relation models L0..L3 are trained on train expressions that do
NOT contain a held-out composition and tested on validation expressions (whole official val split) that
DO contain it, with oracle segmentation + labels (isolates the layout model) and in auto mode.
Ground truth is used to DEFINE the splits and to evaluate; never as model input in auto mode."""
import copy, time
from collections import defaultdict
from multiprocessing import Pool
from common import *
from geonesy.grammar.hypergraph import SymHyp
from geonesy.recognition.pipeline import Recognizer
from geonesy.recognition.summary import group_bbox
from geonesy.v02.layout import box_samples, fit_relation_models

SUB_BASES = ("a", "y", "n")


def props(g):
    """composition flags of one ground-truth expression (labels: id->label, edges)."""
    lab, edges = g["labels"], g["edges"]
    kids = defaultdict(dict)
    for p, c, r in edges:
        kids[p][r] = c
    depth = {}
    par = {c: (p, r) for p, c, r in edges}

    def dep(n):
        if n not in depth:
            depth[n] = 0 if n not in par else dep(par[n][0]) + (par[n][1] != "Right")
        return depth[n]
    is_frac = lambda n: lab[n] == "-" and "Above" in kids[n] and "Below" in kids[n]
    return {"sup_on_close_paren": [(p, c, r) for p, c, r in edges if r == "Sup" and lab[p] == ")"],
            "sup_on_fraction": [(p, c, r) for p, c, r in edges if r == "Sup" and is_frac(p)],
            "sup_on_radical": [(p, c, r) for p, c, r in edges if r == "Sup" and lab[p] == "\\sqrt"],
            f"sub_on_base_in_{'/'.join(SUB_BASES)}": [(p, c, r) for p, c, r in edges if r == "Sub" and lab[p] in SUB_BASES],
            "above_below_of_sum": [(p, c, r) for p, c, r in edges if r in ("Above", "Below") and lab[p] == "\\sum"],
            "nesting_depth_ge3": [(p, c, r) for p, c, r in edges if r != "Right" and max((dep(n) for n in lab), default=0) >= 3 and dep(c) >= 3]}


def samples_of(es, g):
    boxes = {h: group_bbox(es, idx) for _, idx, h in g["groups"] if h}
    if not g["ok"] or set(g["labels"]) - set(boxes):
        return None
    return list(box_samples(g["edges"], g["labels"], boxes))


_M = {}


def _eval(arg):
    key, es, g, held, mode = arg
    from geonesy.evaluation.runner import predict_one
    rec = _M[key]
    if mode == "auto":
        r = rec.recognize_summary(es)
        ok = rec_sets(r) == sets_of(g["labels"], g["edges"])
        return int(ok), None
    oracle = sorted(g["groups"], key=lambda x: x[1])
    r = predict_one(rec, es, oracle, oracle_labels=True)
    ok = rec_sets(r) == sets_of(g["labels"], g["edges"])
    sid = {h: k for k, (_, _, h) in enumerate(oracle)}
    pe = set(r.edges())
    hit = [((sid.get(p), sid.get(c), rel) in pe) for p, c, rel in held]
    return int(ok), (sum(hit), len(hit))


if __name__ == "__main__":
    rec = Recognizer.load(MODEL)
    ti, ts = load_split("train"); tg = load_gt("train", ti, ts)
    vi, vs = load_split("val"); vg = load_gt("val", vi, vs)
    tprops = [props(g) if g["ok"] else None for g in tg]
    vprops = [props(g) if g["ok"] else None for g in vg]
    tsamp = [samples_of(es, g) if not isinstance(es, Exception) else None for es, g in zip(ts, tg)]
    usable_v = [k for k, (es, g) in enumerate(zip(vs, vg)) if not isinstance(es, Exception) and g["ok"]
                and len(g["groups"]) == g["n_gt_symbols"] and len(g["groups"]) == len(g["labels"])]
    full = fit_relation_models([s for ss in tsamp if ss for s in ss])
    out = {"note": "non-official splits; oracle mode isolates the relation model; internal metric", "sub_bases": SUB_BASES, "splits": {}}
    rows = []
    for name in tprops[next(i for i, p in enumerate(tprops) if p)].keys():
        tr = [k for k, p in enumerate(tprops) if p is not None and not p[name] and tsamp[k]]
        removed = sum(1 for k, p in enumerate(tprops) if p is not None and p[name])
        te = [k for k in usable_v if vprops[k][name]]
        d = {"definition": name, "n_train_expr": len(tr), "n_train_removed": removed, "n_heldout_test_expr": len(te),
             "n_heldout_edges": sum(len(vprops[k][name]) for k in te),
             "seen_component_coverage": "all symbol classes and all six relation types remain in training (only the stated combination is removed)",
             "potential_template_leakage": "the label bigram is not used in oracle mode; in auto mode the v0.1 classifier/bigram were trained on the full train split (noted)"}
        if len(te) < 30:
            d["skipped"] = "fewer than 30 held-out test expressions: numbers not reported"
            out["splits"][name] = d
            print(name, d["skipped"], len(te), flush=True)
            continue
        restricted = fit_relation_models([s for k in tr for s in tsamp[k]])
        _M.clear()
        for mname, models in (("restricted", restricted), ("full", full)):
            for L, m in models.items():
                r2 = copy.copy(rec); r2.rel = m
                _M[(mname, L)] = r2
        res = {}
        with Pool(4) as pool:                      # fork: _M is inherited
            for key in list(_M):
                for mode in ("oracle_seg+label", "auto"):
                    R = pool.map(_eval, [(key, vs[k], vg[k], vprops[k][name], mode) for k in te], chunksize=8)
                    ok = np.array([r[0] for r in R], float)
                    b = paired_bootstrap(ok)
                    e = {"expr_rate": b["mean"], "lo": b["lo"], "hi": b["hi"], "n": len(te)}
                    if mode != "auto":
                        e["heldout_edge_recall"] = sum(r[1][0] for r in R) / max(sum(r[1][1] for r in R), 1)
                    res[f"{key[0]}/{key[1]}/{mode}"] = e
                    rows.append({"split": name, "training": key[0], "model": key[1], "mode": mode, **e})
        d["results"] = res
        out["splits"][name] = d
        print(name, len(tr), len(te), {k: round(v["expr_rate"], 3) for k, v in res.items() if "oracle" in k}, flush=True)
    od = out_dir("experiment_l")
    write_rows(od / "experiment_l.csv", rows, ["split", "training", "model", "mode", "n", "expr_rate", "lo", "hi", "heldout_edge_recall"])
    out["meta"] = run_meta()
    jdump(od / "experiment_l.json", out)
