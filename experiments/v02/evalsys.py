"""Evaluate a registered system on an official subset (auto mode) with per-expression diagnostics."""
import time
from multiprocessing import Pool
from common import *
from systems import get_system

_N = {}


def _init(name):
    _N["name"] = name
    get_system(name)


def _work(arg):
    k, it, es, g = arg
    from geonesy.evaluation.metrics import symlg_compare, stroke_level
    from geonesy.data.symlg import SymLG
    s = get_system(_N["name"])
    d = {"expr": k, "stem": it.stem, "n_gt_symbols": g["n_gt_symbols"], "evaluable": int(not isinstance(es, Exception) and g["ok"])}
    if not d["evaluable"]:
        d.update(correct=0, structure=0)
        return d
    v2 = hasattr(s, "score_candidates")
    t0 = time.perf_counter()
    r = s.recognize_summary(es, trace=True) if v2 else s.recognize_summary(es)
    d["seconds"] = time.perf_counter() - t0
    pred = SymLG(labels=r.labels(), edges=r.edges())
    gtlg = SymLG(labels=dict(g["labels"]), edges=list(g["edges"]))
    c = symlg_compare(pred, gtlg)
    cm = r.stats.get("canon_members") if v2 else None
    if cm is not None:                                   # ground-truth groups expressed in canonical piece indices (scoring only)
        mp = lambda idx: tuple(i for i, m in enumerate(cm) if m and set(m) <= set(idx))
        d["n_pieces"] = len(cm)
    else:
        mp = lambda idx: idx
    gts = {h: (frozenset(mp(idx)), "COMMA" if lab == "," else lab) for lab, idx, h in g["groups"] if h}
    ps = {x.sid: (frozenset(x.strokes), "COMMA" if x.label == "," else x.label) for x in r.symbols}
    sl = stroke_level(ps, r.edges(), gts, gtlg.edges)
    gsup = {v[0] for v in gts.values()}
    psup = {v[0] for v in ps.values()}
    d.update(correct=int(c["exact"]), structure=int(c["structure"]), sym_errors=c["sym_errors"], rel_errors=c["rel_errors"],
             seg_tp=sl["seg_tp"], seg_pred=sl["seg_pred"], seg_gt=sl["seg_gt"], cls_ok=sl["cls_ok"],
             seg_correct=int(gsup == psup and len(g["groups"]) == g["n_gt_symbols"]), n_strokes=len(es.strokes),  # noqa
             n_noncontig_pred=sum((max(x) - min(x) + 1) != len(x) for x in psup), n_unexplained=len(r.unexplained), score=r.score)
    if v2:
        st = r.stats
        pool = st.pop("pool", None)
        allc = st.pop("all", [])
        gset = sets_of(g["labels"], g["edges"])
        d["n_candidates"] = st.get("n_candidates", 0)
        d["cand_recall"] = (sum(tuple(sorted(x)) in pool["index"] for x in gsup) / max(len(gsup), 1)) if pool and pool["cands"] else 0.0
        d["gt_in_parsed_candidates"] = int(any(sets_of({a: ("COMMA" if b == "," else b) for a, b in x["parser"].to_lnode(x["node"]).labels().items()},
                                                    list(x["parser"].to_lnode(x["node"]).edges())) == gset for x in allc))
        cs = st.get("cand_stats", {})
        d["pruned"] = sum(v for k_, v in cs.items() if k_.startswith("pruned"))
        d["beam_pruned"] = st.get("search", {}).get("beam_pruned", 0)
        inv = st.get("inverse", [])
        d.update(inv_triggers=len(inv), inv_accepted=sum(e["accepted"] for e in inv), inv_feasible=sum(e["feasible"] for e in inv),
                 inv_ops=";".join(f"{e['op']}:{int(e['accepted'])}" for e in inv),
                 fm_tried=st.get("forced_moves", {}).get("tried", 0), fm_accepted=st.get("forced_moves", {}).get("accepted", 0),
                 n_classes=st.get("n_classes", 0), n_derivations=st.get("n_derivations", 0))
        e = st.get("energy", {})
        d.update(E_seg=e.get("seg"), E_cls=e.get("cls"), E_rel=e.get("rel"), E_rec=e.get("rec"))
    return d


def evaluate_system(name, split="val", subset=DEV_SUBSET, limit=0, workers=4, save=True):
    items, summ = load_split(split, subset)
    gt = load_gt(split, items, summ, subset)
    if limit:
        items, summ, gt = items[:limit], summ[:limit], gt[:limit]
    t0 = time.time()
    with Pool(workers, initializer=_init, initargs=(name,)) as pool:
        rows = pool.map(_work, [(k, it, es, g) for k, (it, es, g) in enumerate(zip(items, summ, gt))], chunksize=8)
    wall = time.time() - t0
    ev = [r for r in rows if r["evaluable"]]
    f = lambda k: np.array([r.get(k) or 0 for r in ev], float)
    tp, npred, ngt = f("seg_tp").sum(), f("seg_pred").sum(), f("seg_gt").sum()
    sec = f("seconds")
    rep = {"system": name, "subset": subset, "n_files": len(rows), "n_evaluable": len(ev),
           "expression_rate": float(f("correct").mean()), "expression_rate_full_denominator": float(f("correct").sum() / len(rows)),
           "structure_rate": float(f("structure").mean()), "seg_precision": float(tp / max(npred, 1)), "seg_recall": float(tp / max(ngt, 1)),
           "seg_f1": float(2 * tp / max(npred + ngt, 1)), "symbol_recall(seg+label)": float(f("cls_ok").sum() / max(ngt, 1)),
           "expr_seg_correct": float(f("seg_correct").mean()), "cand_recall": float(f("cand_recall").mean()),
           "oracle_expr_recall(parsed candidates)": float(f("gt_in_parsed_candidates").mean()),
           "mean_candidates": float(f("n_candidates").mean()), "candidate_pruning_events_mean": float(f("pruned").mean()),
           "beam_pruned_mean": float(f("beam_pruned").mean()), "seconds_median": float(np.median(sec)), "seconds_p90": float(np.percentile(sec, 90)),
           "seconds_p95": float(np.percentile(sec, 95)), "seconds_mean": float(sec.mean()), "wall_seconds": wall,
           "noncontiguous_symbols_predicted": int(f("n_noncontig_pred").sum()), "inv_triggers": int(f("inv_triggers").sum()),
           "inv_accepted": int(f("inv_accepted").sum()), "fm_accepted": int(f("fm_accepted").sum()),
           "peak_rss_mb_children": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024}
    b = paired_bootstrap(f("correct")); rep.update(expression_rate_lo=b["lo"], expression_rate_hi=b["hi"])
    if save:
        od = out_dir("experiment_k")
        tag = f"{name}_{subset}" + (f"_n{limit}" if limit else "")
        write_rows(od / f"per_expression_{tag}.csv.gz", rows, sorted({k for r in rows for k in r}))
        jdump(od / f"report_{tag}.json", rep)
    return rep, rows


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("systems", nargs="+"); ap.add_argument("--subset", default=DEV_SUBSET); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    split = "test" if "test" in a.subset and a.subset != "CROHME2016_test" else "val"
    for n in a.systems:
        rep, _ = evaluate_system(n, split, a.subset, a.limit)
        print(n, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rep.items() if k in (
            "expression_rate", "structure_rate", "seg_f1", "cand_recall", "oracle_expr_recall(parsed candidates)", "mean_candidates", "seconds_median", "inv_accepted", "fm_accepted")}, flush=True)
