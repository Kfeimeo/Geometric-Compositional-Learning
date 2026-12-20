"""Experiment I – what the v0.1 hypothesis space can and cannot represent, and where correct
interpretations are lost (coverage, representability, candidate recall, oracle recall, funnel)."""
import dataclasses, time
from collections import Counter, defaultdict
from multiprocessing import Pool
from common import *
from systems import get_system

KS = (1, 2, 5, 10, 20, 50, 100)
MAXS = (1, 2, 3, 4, 5, 6, 8, 12, 16)


def coverage(items, summ, gt):
    from geonesy.recognition.dataset import near
    sym, expr = [], []
    for it, es, g in zip(items, summ, gt):
        if isinstance(es, Exception):
            continue
        rows = []
        for lab, idx, _ in g["groups"]:
            gap = (idx[-1] - idx[0] + 1) - len(idx)
            rows.append((lab, len(idx), gap, bool(near(es, idx, 0.6)) if len(idx) > 1 else True))
        sym += rows
        expr.append({"n_sym": g["n_gt_symbols"], "aligned": len(rows) == g["n_gt_symbols"], "rows": rows})
    n = len(sym)
    ns = np.array([r[1] for r in sym]); gap = np.array([r[2] for r in sym]); gate = np.array([r[3] for r in sym])
    out = {"n_symbols": n, "n_expressions": len(expr),
           "noncontiguous_symbol_ratio": float((gap > 0).mean()), "over4_stroke_symbol_ratio": float((ns > 4).mean()),
           "gate_fail_symbol_ratio(contiguous,<=4)": float((~gate & (gap == 0) & (ns <= 4)).mean()),
           "stroke_count_hist": {int(k): int(v) for k, v in sorted(Counter(ns.tolist()).items())},
           "gap_hist": {int(k): int(v) for k, v in sorted(Counter(gap.tolist()).items())},
           "expr_with_noncontiguous_symbol": float(np.mean([any(r[2] > 0 for r in e["rows"]) for e in expr])),
           "expr_with_over4_symbol": float(np.mean([any(r[1] > 4 for r in e["rows"]) for e in expr])),
           "curve": []}
    for M in MAXS:
        for contig in (True, False):
            ok = (ns <= M) & ((gap == 0) | (not contig))
            eok = [e["aligned"] and all(r[1] <= M and (r[2] == 0 or not contig) for r in e["rows"]) for e in expr]
            out["curve"].append({"max_strokes": M, "time_contiguous_required": contig, "symbol_coverage": float(ok.mean()),
                                 "expression_coverage": float(np.mean(eok))})
    bad = Counter(r[0] for r in sym if r[2] > 0 or r[1] > 4)
    tot = Counter(r[0] for r in sym)
    out["per_class_violations_top"] = [{"label": l, "violations": c, "n": tot[l], "ratio": c / tot[l]} for l, c in bad.most_common(12)]
    bins = [(1, 5), (6, 10), (11, 20), (21, 999)]
    out["by_length"] = [{"n_symbols": f"{a}-{b}", "n_expr": sum(a <= e["n_sym"] <= b for e in expr),
                         "expr_representable(v0.1 seg)": float(np.mean([e["aligned"] and all(r[1] <= 4 and r[2] == 0 and r[3] for r in e["rows"])
                                                                         for e in expr if a <= e["n_sym"] <= b] or [np.nan]))} for a, b in bins]
    return out


def _work(arg):
    k, it, es, g = arg
    from geonesy.recognition.segment import segment, score_groups
    from geonesy.recognition.dataset import candidate_groups
    from geonesy.grammar.relations import ROLES
    from geonesy.grammar.parser import Parser
    rec = get_system("v01")
    d = {"expr": k, "stem": it.stem, "n_sym": g["n_gt_symbols"], "ok": int(not isinstance(es, Exception) and g["ok"])}
    if not d["ok"]:
        return d, []
    classes = set(rec.clf.classes)
    kids = defaultdict(list)
    for p, c, r in g["edges"]:
        kids[p].append(r)
    d["tree_ok"] = int(all(r in ROLES for _, _, r in g["edges"]) and all(len(v) == len(set(v)) for v in kids.values()))
    d["labels_ok"] = int(all((("," if l == "COMMA" else l) in classes) for l in g["labels"].values()))
    d["aligned"] = int(len(g["groups"]) == g["n_gt_symbols"])
    groups, log_sym, lp_cls = score_groups(es, rec.clf, rec.seg_cfg)
    gi = {gr: i for i, gr in enumerate(groups)}
    gts = {idx for _, idx, _ in g["groups"]}
    d["supports_ok"] = int(d["aligned"] and all(s in gi for s in gts))
    d["representable"] = int(d["tree_ok"] and d["labels_ok"] and d["supports_ok"])
    d["n_candidates"] = len(groups)
    # candidate recall per GT symbol
    srows = []
    cls = list(rec.clf.classes)
    for lab, idx, _ in g["groups"]:
        r = {"expr": k, "label": lab, "n_strokes": len(idx), "support_in": int(idx in gi), "support_rank": 10 ** 6, "label_rank": 10 ** 6}
        if idx in gi:
            comp = [j for j, gr in enumerate(groups) if idx[0] in gr]
            r["support_rank"] = 1 + int(sum(log_sym[j] > log_sym[gi[idx]] for j in comp))
            if lab in cls:
                row = lp_cls[gi[idx]]
                r["label_rank"] = 1 + int((row > row[cls.index(lab)]).sum())
        srows.append(r)
    # K-best segmentations: rank of the ground-truth segmentation
    cfg = dataclasses.replace(rec.seg_cfg, top_k=max(KS))
    segs = segment(es, rec.clf, cfg, rec.pair_clf)
    d["seg_rank"] = next((i + 1 for i, (_, syms, un) in enumerate(segs) if not un and {s.strokes for s in syms} == gts), 10 ** 6) if d["aligned"] else 10 ** 6
    glab = {idx: ("," if l == "COMMA" else l) for l, idx, _ in g["groups"]}
    d["seg_label_rank"] = 10 ** 6            # rank of first segmentation equal to GT whose alt-5 lists contain all GT labels
    gset = sets_of(g["labels"], g["edges"])
    d["expr_rank"] = 10 ** 6
    cands = []
    for si, (sc, syms, un) in enumerate(segs[:20]):
        if not syms:
            continue
        if d["seg_label_rank"] > 10 ** 5 and not un and {s.strokes for s in syms} == gts and all(glab[s.strokes] in dict(s.alts) for s in syms):
            d["seg_label_rank"] = si + 1
        ps = Parser(rec.rel, rec.parse_cfg)
        for node in ps.parse(syms):
            tree = ps.to_lnode(node)
            total = sc + rec.w_cls * sum(s.logp for s in syms) + rec.w_rel * node.score
            lab = {a: ("COMMA" if b == "," else b) for a, b in tree.labels().items()}
            cands.append((total, si + 1, sets_of(lab, list(tree.edges())) == gset))
    cands.sort(key=lambda c: -c[0])
    for K in KS:
        if K <= 20:
            sub = [c for c in cands if c[1] <= K][:K]
            d[f"expr_in_top{K}"] = int(any(c[2] for c in sub))
    d["expr_in_space20"] = int(any(c[2] for c in cands))
    return d, srows


if __name__ == "__main__":
    od = out_dir("experiment_i")
    res = {"subset": DEV_SUBSET}
    items, summ = load_split("val", DEV_SUBSET)
    gt = load_gt("val", items, summ, DEV_SUBSET)
    res["I1_dev"] = coverage(items, summ, gt)
    ti, ts = load_split("train")
    res["I1_train"] = coverage(ti, ts, load_gt("train", ti, ts))
    del ti, ts
    t0 = time.time()
    with Pool(4) as pool:
        R = pool.map(_work, [(k, it, es, g) for k, (it, es, g) in enumerate(zip(items, summ, gt))], chunksize=8)
    E = [r[0] for r in R]; S = [x for r in R for x in r[1]]
    write_rows(od / "per_expression.csv.gz", E, sorted({k for e in E for k in e}))
    write_rows(od / "per_symbol.csv.gz", S)
    n = len(E)
    ex = np.array([s["expr"] for s in S])
    ci = lambda v, g=None: {k: round(x, 4) for k, x in paired_bootstrap(np.asarray(v, float), groups=g).items()}
    res["I2_representability"] = {"n_files": n, "n_evaluable": sum(e["ok"] for e in E),
        **{k: ci([e.get(k, 0) for e in E]) for k in ("tree_ok", "labels_ok", "aligned", "supports_ok", "representable")},
        "mean_candidates": float(np.mean([e.get("n_candidates", 0) for e in E]))}
    res["I3_candidate_recall"] = {"n_symbols": len(S), "support_in_candidates": ci([s["support_in"] for s in S], ex),
        "curve": [{"K": K, "support": ci([s["support_rank"] <= K for s in S], ex), "label": ci([s["label_rank"] <= K for s in S], ex),
                   "both": ci([s["support_rank"] <= K and s["label_rank"] <= K for s in S], ex)} for K in KS]}
    res["I4_oracle_expression_recall"] = {"note": "level 1 = GT segmentation among K-best segmentations (exact K-best DP, all K); level 2 = + all GT labels inside the "
        "alt-5 lists (searched within the 20 best segmentations); level 3 = GT expression among the K best (segmentation x parse) candidates (K<=20; unknown beyond: "
        "parser alternatives are limited to top-3 per chart state, so this is a lower bound of the space); level 4 = representable at all (upper bound, I2).",
        "curve": [{"K": K, "L1_segmentation": ci([e.get("seg_rank", 10 ** 6) <= K for e in E]),
                   "L2_seg+labels": ci([e.get("seg_label_rank", 10 ** 6) <= K for e in E]) if K <= 20 else "unknown (not searched)",
                   "L3_expression": ci([e.get(f"expr_in_top{K}", 0) for e in E]) if K <= 20 else "unknown (not searched)"} for K in KS],
        "L4_upper_bound_representable": res["I2_representability"]["representable"]}
    # I5 funnel + taxonomy (uses the per-sample oracle runs of the baseline)
    base = {(r["mode"], r["stem"]): int(r["exact"]) for r in read_rows(OUT / f"baseline/per_sample_{DEV_SUBSET}.csv.gz")}
    tax, fun = Counter(), Counter()
    for e in E:
        fun["total"] += 1
        if not e["ok"]:
            tax["not evaluable (no summary / lg)"] += 1; continue
        top1 = base.get(("auto", e["stem"]), 0)
        stages = [("representable", e["representable"]), ("gt_seg_in_100best", e["seg_rank"] <= 100), ("gt_seg_in_top3(pipeline beam)", e["seg_rank"] <= 3),
                  ("gt_expr_in_top20_candidates", e["expr_in_space20"]), ("gt_expr_in_top5", e.get("expr_in_top5", 0)), ("top1_correct", top1)]
        alive = True
        for name, ok in stages:
            alive = alive and bool(ok)
            fun[name] += alive
        if top1:
            tax["correct"] += 1
        elif not e["representable"]:
            tax["representation: GT outside hypothesis space (" + ("segmentation support" if not e["supports_ok"] else "tree/labels") + ")"] += 1
        elif e["seg_rank"] > 100:
            tax["search: GT segmentation not in 100-best"] += 1
        elif e["seg_rank"] > 3:
            tax["pruning: GT segmentation in 100-best but outside the top-3 beam"] += 1
        elif not base.get(("oracle_seg+label", e["stem"]), 0):
            tax["grammar/structure: fails even with oracle segmentation+labels"] += 1
        elif not base.get(("oracle_seg", e["stem"]), 0):
            tax["local scoring: labels wrong under oracle segmentation"] += 1
        else:
            tax["global ranking/combination: GT seg in beam, oracle modes succeed, top-1 wrong"] += 1
    res["I5_funnel"] = dict(fun)
    res["I5_taxonomy"] = dict(tax)
    res["I5_serialisation"] = "see results/v02/official_eval: 35/555 predictions judged exact by the internal metric were rejected by official LgEval because of the v0.1 path-id spelling (fixed in v0.2)."
    res["wall_seconds"] = time.time() - t0
    res["meta"] = run_meta()
    jdump(od / "experiment_i.json", res)
