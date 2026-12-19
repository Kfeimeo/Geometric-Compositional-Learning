"""Where does the automatic pipeline fail?  (CROHME2023_val, official validation subset)
Annotations are read after prediction, for analysis only."""
from collections import Counter
from common import save, need_data, CACHE
from geonesy.data.inkml import read_annotated
from geonesy.evaluation.runner import evaluate
from geonesy.recognition.cache import load_summaries
from geonesy.recognition.pipeline import Recognizer

need_data()
rec = Recognizer.load("results/model.pkl")
items, summ = load_summaries("val", CACHE)
ii = [k for k, it in enumerate(items) if it.subset == "CROHME2023_val"]
items, summ = [items[k] for k in ii], [summ[k] for k in ii]
rep, rows = evaluate(rec, items, summ, "auto", return_rows=True)
by_stem = {it.stem: it for it in items}
cat = Counter(); examples = {}; size = {}
for stem, exact, structure, ted, latex, d in rows:
    seg_ok = d["seg_tp"] == d["seg_gt"] == d["seg_pred"]
    cls_ok = seg_ok and d["cls_ok"] == d["seg_gt"]
    if exact:
        c = "1 correct"
    elif not seg_ok:
        c = "2 segmentation error (possibly with others)"
    elif not cls_ok and structure:
        c = "3 segmentation ok, structure ok, symbol label error only"
    elif not cls_ok:
        c = "4 segmentation ok, label error and structure error"
    else:
        c = "5 segmentation and labels ok, relation/structure error only"
    cat[c] += 1
    size.setdefault(c, []).append(d["seg_gt"])
    if len(examples.setdefault(c, [])) < 4:
        gt = read_annotated(by_stem[stem].inkml).latex
        examples[c].append({"file": stem, "predicted": latex, "ground_truth_latex(not normalised)": gt, "tree_edit_distance": ted})
n = len(rows)
out = {"n": n, "categories": {k: {"count": v, "fraction": v / n, "mean_gt_symbols": sum(size[k]) / len(size[k])}
                              for k, v in sorted(cat.items())}, "examples": examples}
# accuracy by expression size
buckets = Counter(); ok = Counter()
for stem, exact, structure, ted, latex, d in rows:
    b = "<=5" if d["seg_gt"] <= 5 else "6-10" if d["seg_gt"] <= 10 else "11-20" if d["seg_gt"] <= 20 else ">20"
    buckets[b] += 1; ok[b] += bool(exact)
out["expression_rate_by_size"] = {b: {"n": buckets[b], "rate": ok[b] / buckets[b]} for b in ("<=5", "6-10", "11-20", ">20") if buckets[b]}
for k, v in out["categories"].items():
    print(k, v)
print(out["expression_rate_by_size"])
save("failure_analysis", out)
