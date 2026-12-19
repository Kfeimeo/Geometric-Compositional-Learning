#!/usr/bin/env python
"""Render the intermediate representations of a few validation samples and
the experiment summaries into results/figures/."""
import argparse, json, os
import numpy as np
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from geonesy.canonical.egraph import EGraph
from geonesy.core.expression import from_curve
from geonesy.data import crohme
from geonesy.data.inkml import read_ink
from geonesy.geometry.fitting import expression_unit, extract_primitives
from geonesy.recognition.pipeline import Recognizer
from geonesy.recognition.summary import summarise
from geonesy.visualization.plots import (KIND_COLOR, egraph_dot, plot_fit, plot_ink, plot_loss_curves, plot_relations,
                                         plot_symbols, tree_text)

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/crohme.yaml")
ap.add_argument("--n", type=int, default=6)
ap.add_argument("--out", default="results/figures")
a = ap.parse_args()
cfg = yaml.safe_load(open(a.config))
os.makedirs(a.out, exist_ok=True)
if crohme.available(cfg["data_root"]) and os.path.exists(cfg["model_path"]):
    rec = Recognizer.load(cfg["model_path"])
    items = list(crohme.iter_items("val", cfg["data_root"]))
    for it in items[:: max(1, len(items) // a.n)][: a.n]:
        ink = read_ink(it.inkml)                                   # strokes only
        strokes = [s for s in ink.strokes if len(s)]
        unit, org = expression_unit(strokes)
        fits = [extract_primitives(s, unit, org, i)[0] for i, s in enumerate(strokes)]
        es = summarise(ink)
        r = rec.recognize(ink, es)
        fig, ax = plt.subplots(4, 1, figsize=(10, 11), gridspec_kw={"height_ratios": [1, 1, 1, 1.1]})
        plot_ink(ax[0], strokes, number=True); ax[0].set_title("raw ink (stroke order numbered)", fontsize=8)
        plot_fit(ax[1], fits, show_residual=True)
        ax[1].set_title("primitives: " + ", ".join(f"{k}" for k in KIND_COLOR) + " (blue/green/orange/red: Segment/Arc/Bezier/Dot); "
                        "red hairlines = residuals", fontsize=8)
        plot_symbols(ax[2], es, r.symbols, r.unexplained); plot_relations(ax[2], r.symbols, r.edges())
        ax[2].set_title("stroke grouping, symbol labels and layout relations", fontsize=8)
        ax[3].axis("off")
        txt = "LaTeX: " + r.latex + "\n\ntop-k:\n" + "\n".join(f"  {s:9.2f}  {l}" for s, l in r.topk[:3]) + \
              "\n\nrelation tree:\n" + tree_text(r.tree)
        ax[3].text(0, 1, txt[:1800], va="top", family="monospace", fontsize=6)
        fig.savefig(f"{a.out}/sample_{it.stem}.png", dpi=130, bbox_inches="tight"); plt.close(fig)
        open(f"{a.out}/sample_{it.stem}_derivation.txt", "w").write("\n".join(r.derivation))
        print("wrote", f"{a.out}/sample_{it.stem}.png", "|", r.latex)
        if it is items[0]:
            eg = EGraph(); eg.add_expr(from_curve(fits[0].curve())); eg.saturate()
            open(f"{a.out}/egraph_first_stroke.dot", "w").write(egraph_dot(eg))
else:
    print("dataset or model missing: sample figures skipped")

if os.path.exists("results/exp_e_inverse.json"):
    E = json.load(open("results/exp_e_inverse.json"))
    fig, axes = plt.subplots(1, len(E["classes"]), figsize=(6 * len(E["classes"]), 4))
    for ax, (lab, res) in zip(np.atleast_1d(axes), E["classes"].items()):
        best = res["_structure"]["best_loss"]
        for name, v in res.items():
            if name.startswith("_"):
                continue
            k, h = zip(*v["loss_curve"])
            ax.loglog(np.array(k) + 1, np.array(h) - best + 1e-9 * best, label=name, lw=1.2)
        ax.set_title(f"prototype learning, class '{lab}'", fontsize=9); ax.set_xlabel("iteration + 1"); ax.set_ylabel("loss - best")
        ax.legend(fontsize=5)
    fig.savefig(f"{a.out}/exp_e_loss_curves.png", dpi=130, bbox_inches="tight"); print("wrote exp_e_loss_curves.png")
if os.path.exists("results/exp_a_primitives.json"):
    A = json.load(open("results/exp_a_primitives.json"))["rows"]
    fig, ax = plt.subplots(figsize=(5, 4))
    for types in sorted({r["types"] for r in A}):
        rr = [r for r in A if r["types"] == types]
        ax.plot([r["params_per_stroke"] for r in rr], [r["rms_units"] for r in rr], "o-", label=types)
    ax.set_xlabel("parameters per stroke"); ax.set_ylabel("rms error [unit]"); ax.legend(fontsize=7)
    ax.set_title("fit error vs complexity (lambda sweep)", fontsize=9)
    fig.savefig(f"{a.out}/exp_a_tradeoff.png", dpi=130, bbox_inches="tight"); print("wrote exp_a_tradeoff.png")
if os.path.exists("results/exp_f_concepts.json"):
    F = json.load(open("results/exp_f_concepts.json"))
    h = [x for x in F["auto_history"]]
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot([x["round"] for x in h], [x["total_bits"] for x in h], "o-", label="programs + library")
    ax.plot([x["round"] for x in h], [x["programs_bits"] for x in h], "s--", label="programs")
    ax.set_xlabel("invented concepts"); ax.set_ylabel("description length [bits]"); ax.legend(fontsize=7)
    fig.savefig(f"{a.out}/exp_f_mdl.png", dpi=130, bbox_inches="tight"); print("wrote exp_f_mdl.png")
