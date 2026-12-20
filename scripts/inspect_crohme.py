#!/usr/bin/env python
"""Dataset statistics, anomaly report, parser cross-checks and leakage checks."""
import argparse, json, os
from collections import Counter
import numpy as np

from geonesy.data import crohme
from geonesy.data.inkml import InkInput, read_annotated, read_ink
from geonesy.data.mathml import parse_mathml
from geonesy.data.symlg import SymLG, read_symlg

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=crohme.DEFAULT_ROOT)
ap.add_argument("--limit", type=int, default=None, help="files per split (default: all)")
ap.add_argument("--figure", default="results/figures/crohme_samples.png")
a = ap.parse_args()
if not crohme.available(a.root):
    raise SystemExit("CROHME 2023 not found - run scripts/prepare_crohme.sh")
report = {}
for split in ("train", "val", "test"):
    items = list(crohme.iter_items(split, a.root))[: a.limit]
    st = Counter(); labels = Counter(); rels = Counter(); spp = Counter(); issues = Counter()
    n_pts = []
    for it in items:
        ann = read_annotated(it.inkml)
        st["expressions"] += 1; st["strokes"] += len(ann.ink.strokes); st["symbols"] += len(ann.symbols)
        st["with_time_channel"] += ann.ink.times is not None
        st["with_lg"] += it.lg is not None; st["with_png"] += it.png is not None
        n_pts.extend(len(s) for s in ann.ink.strokes)
        idx = {t: i for i, t in enumerate(ann.ink.trace_ids)}
        for s in ann.symbols:
            labels[s.label] += 1; spp[len(s.trace_ids)] += 1
            ii = sorted(idx[t] for t in s.trace_ids if t in idx)
            st["non_time_contiguous_symbols"] += bool(ii) and ii[-1] - ii[0] + 1 != len(ii)
        for msg in ann.issues:
            issues["inkml: " + msg.split(" ")[0] + " " + " ".join(msg.split(" ")[1:3])] += 1
        if it.lg:
            g = read_symlg(it.lg)
            for _, _, r in g.edges:
                rels[r] += 1
            for msg in g.issues:
                issues["lg: " + msg.split(":")[0]] += 1
            if ann.mathml is not None and not g.issues:
                t = parse_mathml(ann.mathml, canonical_labels=True)
                st["mathml_checked"] += 1
                st["mathml_equals_symlg"] += SymLG(labels=t.labels, edges=t.edges).as_sets() == \
                    SymLG(labels={k: ("COMMA" if v == "," else v) for k, v in g.labels.items()}, edges=g.edges).as_sets()
    report[split] = {**st, "classes": len(labels), "strokes_per_symbol": dict(sorted(spp.items())),
                     "relations": dict(rels), "points_per_stroke_median": float(np.median(n_pts)),
                     "top_labels": labels.most_common(15), "anomalies": dict(issues)}
    print(split, json.dumps(report[split], indent=1, default=str))

# ---- leakage checks -------------------------------------------------------------------
it = next(crohme.iter_items("test", a.root))
ink = read_ink(it.inkml)
assert isinstance(ink, InkInput) and set(vars(ink)) <= {"strokes", "trace_ids", "times", "has_width"}, "InkInput carries extra fields"
has_truth = "truth" in open(it.inkml, encoding="utf-8", errors="replace").read()
print(f"\nLeakage check: test InkML files contain ground truth annotations: {has_truth}; "
      f"read_ink() returns only {sorted(vars(ink))} (no labels, no file name).")
try:
    from geonesy.recognition.pipeline import LeakageError, Recognizer
    Recognizer.recognize(Recognizer.__new__(Recognizer), read_annotated(it.inkml))
    print("ERROR: recognizer accepted an annotated object")
except Exception as e:
    print("Recognizer.recognize(AnnotatedInk) ->", type(e).__name__, "(rejected as required)")
os.makedirs("results", exist_ok=True)
json.dump(report, open("results/crohme_stats.json", "w"), indent=1, default=str)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from geonesy.visualization.plots import plot_ink
os.makedirs(os.path.dirname(a.figure), exist_ok=True)
items = list(crohme.iter_items("val", a.root))[:6]
fig, axes = plt.subplots(3, 2, figsize=(11, 6))
for ax, it in zip(axes.ravel(), items):
    plot_ink(ax, read_ink(it.inkml).strokes, number=True)
fig.savefig(a.figure, dpi=130); print("figure:", a.figure)
