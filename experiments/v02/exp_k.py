"""Experiment K – model matrix.  Sub-commands:
  base                      evaluate K0 and the base systems built by build_systems.py on the dev set
  derive NAME --from BASE [--set attr=value ...]   register a derived system and evaluate it
  recon                     degenerate-case / template reconstruction diagnostics (+ fit templates)
  summary                   collect all reports, paired bootstrap vs K0, write experiment_k.csv/json
"""
import argparse, ast, copy, dataclasses
from common import *
from systems import get_system
from evalsys import evaluate_system

KEYS = ("expression_rate", "structure_rate", "seg_f1", "symbol_recall(seg+label)", "cand_recall", "oracle_expr_recall(parsed candidates)",
        "mean_candidates", "seconds_median", "seconds_p95", "inv_accepted", "fm_accepted")


def show(rep):
    print(rep["system"], {k: (round(rep[k], 4) if isinstance(rep[k], float) else rep[k]) for k in KEYS if k in rep}, flush=True)


def derive(name, base, sets):
    s = copy.deepcopy(get_system(base))
    for kv in sets:
        k, v = kv.split("=", 1)
        try:
            v = ast.literal_eval(v)
        except Exception:
            pass
        obj, attr = s, k
        if "." in k:
            a, attr = k.split(".")
            obj = copy.copy(getattr(s, a)); setattr(s, a, obj)
        setattr(obj, attr, v)
    s.name = name
    s.meta = {**s.meta, "derived_from": base, "changes": list(sets)}
    s.save(Path(CACHE) / f"system_{name}.pkl")
    return s


def fit_templates():
    from geonesy.v02.recon import Templates, symbol_raster
    fn = Path(CACHE) / "v02_features" / "templates.pkl"
    if fn.exists():
        return pickle.load(open(fn, "rb"))
    items, summ = load_split("train")
    sel = np.random.default_rng(0).permutation(len(items))[:2500]
    items, summ = [items[i] for i in sel], [summ[i] for i in sel]
    gt = load_gt("train", items, summ, "tmpl2500")
    R, y = [], []
    for es, g in zip(summ, gt):
        if isinstance(es, Exception):
            continue
        for lab, idx, _ in g["groups"]:
            r = symbol_raster(es, idx)
            if r is not None:
                R.append(r); y.append(lab)
    t = Templates().fit(np.array(R), y)
    pickle.dump(t, open(fn, "wb"))
    return t


def _recon_work(arg):
    from geonesy.v02.recon import unconstrained_error
    name, es, g = arg
    s = get_system(name)
    if isinstance(es, Exception) or not g["ok"]:
        return None
    pool = s.score_candidates(es)
    segs, _ = s.segmentations(es, pool, top_k=20)
    if len(segs) < 2:
        return None
    alive = sum(x is not None for x in es.strokes)
    unc = [unconstrained_error(alive, sy, un) for _, sy, un in segs]
    gts = {idx for _, idx, _ in g["groups"]}
    rank = next((i for i, (_, sy, un) in enumerate(segs) if not un and {x.strokes for x in sy} == gts), None)
    tmpl = [s.templates.score_symbols(es, sy) for _, sy, _ in segs]
    d = {"n_segs": len(segs), "unconstrained_all_equal": int(len(set(unc)) == 1), "unconstrained_spread": max(unc) - min(unc),
         "template_spread": float(max(tmpl) - min(tmpl)), "gt_rank_by_seg": rank}
    if rank is not None:
        d["gt_rank_by_template"] = int(sum(t > tmpl[rank] for t in tmpl))
        comb = [a[0] + s.w_cls * sum(x.logp for x in a[1]) for a in segs]
        d["gt_rank_by_seg+cls"] = int(sum(c > comb[rank] for c in comb))
        for w in (0.5, 1.0, 2.0, 4.0):
            cw = [c + w * t for c, t in zip(comb, tmpl)]
            d[f"gt_rank_w{w}"] = int(sum(c > cw[rank] for c in cw))
    return d


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd"); ap.add_argument("name", nargs="?"); ap.add_argument("--from", dest="base")
    ap.add_argument("--set", nargs="*", default=[]); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--subset", default=DEV_SUBSET); ap.add_argument("--systems", nargs="*")
    a = ap.parse_args()
    split = "test" if a.subset in ("CROHME2023_test", "CROHME2019_test") else "val"
    if a.cmd == "base":
        for n in a.systems or ["K0", "K0r", "K1", "K2", "K2d", "K3", "K4", "K4d"]:
            show(evaluate_system(n, split, a.subset, a.limit)[0])
    elif a.cmd == "derive":
        if any(k.startswith("w_rec") for k in a.set):
            a.set = list(a.set)
        s = derive(a.name, a.base, a.set)
        if s.w_rec and s.templates is None:
            s.templates = fit_templates(); s.save(Path(CACHE) / f"system_{a.name}.pkl")
        show(evaluate_system(a.name, split, a.subset, a.limit)[0])
    elif a.cmd == "eval":
        for n in a.systems:
            show(evaluate_system(n, split, a.subset, a.limit)[0])
    elif a.cmd == "recon":
        from multiprocessing import Pool
        s = derive("_recon_probe", a.base, [])
        s.templates = fit_templates(); s.save(Path(CACHE) / "system__recon_probe.pkl")
        items, summ = load_split("val", DEV_SUBSET); gt = load_gt("val", items, summ, DEV_SUBSET)
        with Pool(4) as pool:
            R = [r for r in pool.map(_recon_work, [("_recon_probe", es, g) for es, g in zip(summ, gt)], chunksize=8) if r]
        G = [r for r in R if r["gt_rank_by_seg"] is not None]
        res = {"base_system": a.base, "n_expressions_with>=2_segmentations": len(R),
               "unconstrained_reconstruction_identical_for_all_20_best": float(np.mean([r["unconstrained_all_equal"] for r in R])),
               "unconstrained_spread_mean": float(np.mean([r["unconstrained_spread"] for r in R])),
               "template_energy_spread_mean": float(np.mean([r["template_spread"] for r in R])),
               "n_with_gt_segmentation_in_20_best": len(G),
               "gt_rank0_rate": {k: float(np.mean([r[k] == 0 for r in G])) for k in ("gt_rank_by_seg", "gt_rank_by_seg+cls", "gt_rank_by_template", "gt_rank_w0.5", "gt_rank_w1.0", "gt_rank_w2.0", "gt_rank_w4.0")},
               "mean_gt_rank": {k: float(np.mean([r[k] for r in G])) for k in ("gt_rank_by_seg", "gt_rank_by_seg+cls", "gt_rank_by_template", "gt_rank_w1.0")},
               "note": "ranks among the 20 best segmentations of the base system; rank 0 = ground-truth segmentation ranked first. Ground truth used for this diagnostic only.",
               "meta": run_meta()}
        jdump(out_dir("experiment_k") / "reconstruction.json", res)
        print(res["unconstrained_reconstruction_identical_for_all_20_best"], res["gt_rank0_rate"])
    elif a.cmd == "summary":
        od = out_dir("experiment_k")
        reps = {}
        for f in sorted(od.glob(f"report_*_{a.subset}.json")):
            r = json.load(open(f)); reps[r["system"]] = r
        base = {r["stem"]: int(r["correct"]) for r in read_rows(od / f"per_expression_K0_{a.subset}.csv.gz")} if "K0" in reps else None
        rows = []
        for n, r in reps.items():
            if n.startswith("_"):
                continue
            row = dict(r)
            if base:
                per = read_rows(od / f"per_expression_{n}_{a.subset}.csv.gz")
                d = paired_bootstrap([int(x["correct"]) for x in per], [base[x["stem"]] for x in per])
                row.update(delta_vs_K0=d["mean"], delta_lo=d["lo"], delta_hi=d["hi"])
                b01 = sum(int(x["correct"]) == 1 and base[x["stem"]] == 0 for x in per); b10 = sum(int(x["correct"]) == 0 and base[x["stem"]] == 1 for x in per)
                row.update(fixed_vs_K0=b01, broken_vs_K0=b10)
            try:
                row["changes"] = "; ".join(get_system(n).meta.get("changes", [])) if n != "K0" else "v0.1 model as shipped"
                row["derived_from"] = get_system(n).meta.get("derived_from", "") if n != "K0" else ""
            except Exception:
                pass
            rows.append(row)
        write_rows(od / f"experiment_k_{a.subset}.csv", rows, sorted({k for r in rows for k in r}, key=lambda k: (k != "system", k)))
        jdump(od / f"experiment_k_{a.subset}.json", {"rows": rows, "meta": run_meta()})
        for r in rows:
            print(r["system"].ljust(14), round(r["expression_rate"], 4), round(r.get("delta_vs_K0", 0), 4), (round(r.get("delta_lo", 0), 4), round(r.get("delta_hi", 0), 4)), round(r["seconds_median"], 3))
