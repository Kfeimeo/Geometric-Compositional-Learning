"""Failure / success case studies A-G (spec section 19).  Every case is selected by a deterministic rule from
the per-expression result files (first match in file order among short expressions), re-run with tracing and
written to results/v02/cases/ as a PNG + an entry in cases.json / cases.md.
Usage: python cases.py BEST BASE_NO_INVERSE WITH_INVERSE      (dev subset only; ground truth is used only to
select and annotate cases, never as recogniser input)."""
import sys
from common import *
from systems import get_system
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C3 = ["#257de0", "#f47230", "#00b894"]
INK, MUTED = "#191919", "#666666"
OD = out_dir("cases")
MAXS = 16                                     # keep the drawings legible


def latex_of(c):
    from geonesy.grammar.rules import lnode_to_slt, to_latex
    return to_latex(lnode_to_slt(c["parser"].to_lnode(c["node"])))


def draw(ax, es, groups, title, labels=None, unexplained=()):
    from geonesy.v02.geom import dense
    order = sorted(range(len(groups)), key=lambda g: min(min(p.pts[:, 0].min() for p in es.strokes[i].prims) for i in groups[g]))
    used = set()
    for rank, g in enumerate(order):
        col = C3[rank % 3]
        xs, ys = [], []
        for i in groups[g]:
            used.add(i)
            for p in es.strokes[i].prims:
                P = dense(p.kind, p.params, 25) if p.kind else np.array([p.pts[0]])
                ax.plot(P[:, 0], -P[:, 1], color=col, lw=1.8, solid_capstyle="round", marker="o" if len(P) == 1 else None, ms=3)
                xs += list(P[:, 0]); ys += list(-P[:, 1])
        if labels:
            ax.text(np.mean(xs), max(ys) + 0.18, labels[g], color=INK, fontsize=8, ha="center", va="bottom")
    for i, s in enumerate(es.strokes):
        if s is not None and i not in used:
            for p in s.prims:
                P = dense(p.kind, p.params, 25) if p.kind else np.array([p.pts[0]])
                ax.plot(P[:, 0], -P[:, 1], color="#b0b0b0", lw=1.4, ls="--")
    ax.set_title(title, fontsize=9, loc="left", color=INK, pad=16)
    ax.set_aspect("equal"); ax.margins(0.04, 0.22); ax.axis("off")


def gt_latex(it):
    from geonesy.data.inkml import read_annotated
    return read_annotated(it.inkml).latex or ""


def rec_info(r):
    return {"prediction": r.latex if r.tree else "<no parse>", "top_candidates": [(round(a, 2), b) for a, b in r.topk],
            "energy": {k: (None if v is None else round(float(v), 3)) for k, v in r.stats.get("energy", {}).items()},
            "total": round(float(r.score), 3), "unexplained_strokes": list(r.unexplained),
            "symbols": [(s.label, list(s.strokes), round(float(s.logp), 2)) for s in r.symbols],
            "key_predicates": r.derivation[:14]}


def two_panel(name, es_a, ga, la, ta, es_b, gb, lb, tb):
    fig, axs = plt.subplots(2, 1, figsize=(8, 5.4), gridspec_kw={'hspace': 0.55})
    draw(axs[0], es_a, ga, ta, la); draw(axs[1], es_b, gb, tb, lb)
    fig.savefig(OD / name, dpi=130, bbox_inches="tight"); plt.close(fig)


def per(name):
    return {r["stem"]: r for r in read_rows(OUT / f"experiment_k/per_expression_{name}_{DEV_SUBSET}.csv.gz")}


if __name__ == "__main__":
    BEST, BASE, INV = sys.argv[1:4]
    items, summ = load_split("val", DEV_SUBSET); gt = load_gt("val", items, summ, DEV_SUBSET)
    idx = {it.stem: k for k, it in enumerate(items)}
    short = lambda stem: not isinstance(summ[idx[stem]], Exception) and len(summ[idx[stem]].strokes) <= MAXS
    gtg = lambda k: [tuple(g[1]) for g in gt[k]["groups"]]
    gtl = lambda k: [g[0] for g in gt[k]["groups"]]
    pg = lambda r: [tuple(s.strokes) for s in r.symbols]
    pl = lambda r: [s.label for s in r.symbols]
    cases = []

    def add(cid, title, stem, png, reason, **extra):
        k = idx[stem]
        cases.append({"case": cid, "title": title, "sample_id": stem, "subset": DEV_SUBSET, "figure": png, "ground_truth_latex": gt_latex(items[k]),
                      "n_strokes": len(summ[k].strokes), "failure_reason": reason, **extra})
        print("[case]", cid, stem, flush=True)

    # ---- A: same geometry, different result (v0.1, exact primitive subdivision k=2)
    import exp_h
    v01 = get_system("v01")
    H = [r for r in read_rows(OUT / "experiment_h/per_expression_v01.csv.gz") if r["variant"] == "H1_subprims_uniform_k2"]
    Hid = {r["stem"]: r for r in read_rows(OUT / "experiment_h/per_expression_v01.csv.gz") if r["variant"] == "identity"}
    for r in H:
        if r["same_expr"] == "0" and float(r["hausdorff"]) < 1e-9 and Hid[r["stem"]]["correct"] == "1" and short(r["stem"]):
            k = idx[r["stem"]]; es = summ[k]
            v = exp_h.make_variant("H1_subprims_uniform_k2", es, gt[k], items[k].inkml, stable_seed(0, r["stem"], "H1_subprims_uniform_k2"))
            r0, r1 = v01.recognize_summary(es), v01.recognize_summary(v.es)
            png = f"case_A_{r['stem']}.png"
            two_panel(png, es, pg(r0), pl(r0), f"A  original primitives - v0.1 prediction: {r0.latex}   (correct)",
                      v.es, pg(r1), pl(r1), f"A  every primitive cut in two (Hausdorff {float(r['hausdorff']):.1e} units) - prediction: {r1.latex}")
            add("A", "Same geometry, different result", r["stem"], png,
                "Exact subdivision leaves the centerline unchanged (Hausdorff distance at floating-point level) but v0.1's primitive-count, "
                "zone-direction and density features are sums over primitives with 9 sample points each, so the classifier posteriors move and the "
                "K-best segmentation / labels change.",
                system="v0.1 (K0)", geometry={"chamfer": float(r["chamfer"]), "hausdorff": float(r["hausdorff"]),
                                             "n_prims_before": sum(len(s.prims) for s in es.strokes if s is not None), "n_prims_after": int(float(r["n_prims_var"]))},
                before=rec_info(r0), after=rec_info(r1))
            break

    best = get_system(BEST); PB = per(BEST)
    # ---- B: predicted grouping differs from the human annotation but the formula is correct
    for stem, r in PB.items():
        if r["correct"] == "1" and r["seg_correct"] == "0" and short(stem):
            k = idx[stem]; es = summ[k]; rr = best.recognize_summary(es)
            png = f"case_B_{stem}.png"
            two_panel(png, es, gtg(k), gtl(k), "B  annotated stroke grouping", es, pg(rr), pl(rr), f"B  predicted grouping - {rr.latex}   (symLG exact match)")
            diff = sorted(set(map(tuple, gtg(k))) ^ set(pg(rr)))
            add("B", "Grouping differs from the annotation, formula still correct", stem, png,
                "The stroke-to-symbol assignment is not unique for the same formula (stray/duplicate strokes, annotation of touching parts); "
                "the symLG metric only compares the label tree, so a different grouping can still be exact.",
                system=BEST, differing_supports=[list(d) for d in diff], result=rec_info(rr))
            break

    if not any(c["case"] == "B" for c in cases):
        # no natural instance exists (0 of the correct dev expressions use a grouping different from the annotation);
        # show the controlled version instead: every stroke cut in two (exact geometry), prediction still correct.
        hs = "K2dw_t"
        hp = OUT / f"experiment_h/per_expression_{hs}_quick.csv.gz"
        n_nat = sum(r["correct"] == "1" and r["seg_correct"] == "0" for r in PB.values())
        done = False
        if hp.exists():
            hsys = get_system(hs)
            for r in read_rows(hp):
                if r["variant"] == "H2_split_exact_k2" and r["correct"] == "1" and short(r["stem"]):
                    k = idx[r["stem"]]; es = summ[k]
                    v = exp_h.make_variant("H2_split_exact_k2", es, gt[k], items[k].inkml, stable_seed(0, r["stem"], "H2_split_exact_k2"))
                    r0, r1 = hsys.recognize_summary(es), hsys.recognize_summary(v.es)
                    png = f"case_B_{r['stem']}.png"
                    two_panel(png, es, pg(r0), pl(r0), f"B  original {len(es.strokes)} strokes - {hs}: {r0.latex}",
                              v.es, pg(r1), pl(r1), f"B  every stroke cut in two ({len(v.es.strokes)} strokes, same centerline) - {hs}: {r1.latex}   (still exact)")
                    add("B", "Different stroke segmentation, formula still correct (controlled)", r["stem"], png,
                        f"No natural instance exists: among the correct dev predictions of {BEST}, {n_nat} use a stroke grouping that differs from the annotation. "
                        "The controlled counterpart is shown: the writer's strokes are replaced by twice as many strokes with identical geometry; the system groups "
                        "the pieces back into the same symbols because its symbol features are additive line integrals over the support.",
                        system=hs, natural_instances=n_nat, before=rec_info(r0), after=rec_info(r1))
                    done = True
                    break
        if not done:
            cases.append({"case": "B", "title": "Grouping differs from the annotation, formula still correct", "sample_id": None, "figure": None,
                          "failure_reason": f"No instance: {n_nat} of the correct dev predictions of {BEST} use a grouping different from the annotation."})

    # ---- C: correct segmentation exists in the 100-best list but outside the beam (v0.1 space)
    I = read_rows(OUT / "experiment_i/per_expression.csv.gz")
    k0r = get_system("K0r")
    for r in I:
        if r["representable"] == "1" and 3 < int(r["seg_rank"]) <= 100 and short(r["stem"]):
            k = idx[r["stem"]]; es = summ[k]; rr = k0r.recognize_summary(es)
            if rec_sets(rr) == sets_of(gt[k]["labels"], gt[k]["edges"]):
                continue
            png = f"case_C_{r['stem']}.png"
            two_panel(png, es, gtg(k), gtl(k), f"C  annotated grouping = rank {r['seg_rank']} in the K-best list (beam keeps 3)",
                      es, pg(rr), pl(rr), f"C  v0.1 prediction: {rr.latex}")
            add("C", "Correct segmentation pruned by the top-3 beam", r["stem"], png,
                f"The annotated grouping is representable and is ranked {r['seg_rank']} by the local segmentation score, but only the 3 best "
                "segmentations are passed to the parser, so the correct interpretation is never scored globally.",
                system="K0r (v0.1 configuration)", gt_seg_rank=int(r["seg_rank"]), result=rec_info(rr))
            break

    # ---- D: the correct expression is among the parsed candidates but is not ranked first
    for stem, r in PB.items():
        if r["correct"] == "0" and r.get("gt_in_parsed_candidates") == "1" and short(stem):
            k = idx[stem]; es = summ[k]; rr = best.recognize_summary(es, trace=True)
            gset = sets_of(gt[k]["labels"], gt[k]["edges"])
            allc = rr.stats.pop("all"); rr.stats.pop("pool", None)
            good = [c for c in allc if best.canonical_key(c) == gset]
            if not good:
                continue
            g = max(good, key=lambda c: c["total"])
            png = f"case_D_{stem}.png"
            two_panel(png, es, [tuple(s.strokes) for s in g["syms"]], [s.label for s in g["syms"]], f"D  correct candidate (total {g['total']:.2f}): {latex_of(g)}",
                      es, pg(rr), pl(rr), f"D  selected (total {rr.score:.2f}): {rr.latex}")
            e_good = {k_: round(float(g[k_]), 3) for k_ in ("seg", "cls", "rel", "rec")}
            e_sel = rr.stats["energy"]
            worst = max(("seg", "cls", "rel"), key=lambda t: (float(e_sel[t]) - float(g[t])) * {"seg": 1.0, "cls": best.w_cls, "rel": best.w_rel}[t])
            add("D", "Correct candidate exists, ranking fails", stem, png,
                f"The correct interpretation was generated and parsed but loses by {rr.score - g['total']:.2f}; the largest weighted gap is in the "
                f"'{worst}' term (seg = segmentation/pair score, cls = symbol log-posteriors, rel = layout).",
                system=BEST, correct_candidate={"latex": latex_of(g), "total": round(float(g["total"]), 3), "energy": e_good,
                                               "rank": 1 + sum(c["total"] > g["total"] for c in allc)}, result=rec_info(rr))
            break

    # ---- E / F: inverse feedback repairs / breaks
    PA, PI = per(BASE), per(INV)
    inv = get_system(INV); base = get_system(BASE)
    for cid, a, b, title in (("E", "0", "1", "High-level parse corrects the low-level segmentation"), ("F", "1", "0", "High-level constraint introduces an error")):
        done = False
        chg = lambda r: int(float(r.get("inv_accepted") or 0)) + int(float(r.get("fm_accepted") or 0)) > 0
        hasinv = lambda r: int(float(r.get("inv_accepted") or 0)) > 0
        order = sorted(PI.items(), key=lambda x: (not hasinv(x[1]), not short(x[0])))     # accepted unapply first, then short ones (stable)
        for stem, r in order:
            if PA[stem]["correct"] == a and r["correct"] == b and chg(r):
                k = idx[stem]; es = summ[k]
                r0 = base.recognize_summary(es); r1 = inv.recognize_summary(es, trace=True)
                r1.stats.pop("all", None); r1.stats.pop("pool", None)
                log = [{k_: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v)) for k_, v in e.items()} for e in r1.stats.get("inverse", [])]
                png = f"case_{cid}_{stem}.png"
                two_panel(png, es, pg(r0), pl(r0), f"{cid}  before inverse feedback ({BASE}): {r0.latex}", es, pg(r1), pl(r1), f"{cid}  after unapply-constrained re-search ({INV}): {r1.latex}")
                acc = [e for e in log if e.get("accepted")] or [{"why": f"forced-candidate move accepted ({r1.stats.get('forced_moves')}); no unapply constraint was accepted"}]
                add(cid, title, stem, png,
                    ("High-level feedback changed the low-level grouping (" + "; ".join(str(e.get("why")) for e in acc) +
                     "); the constrained re-search produced a cover with better TOTAL energy that is " + ("correct." if cid == "E" else "wrong - the locally better-scoring grouping was not the intended one.")),
                    system=INV, inverse_log=log, before=rec_info(r0), after=rec_info(r1))
                done = True
                break
        if not done:
            cases.append({"case": cid, "title": title, "sample_id": None, "figure": None,
                          "failure_reason": f"No short development expression where {INV} changed correctness {a}->{b} relative to {BASE} with an accepted feedback move "
                                            f"(counts over all {len(PI)} expressions: {sum(PA[s]['correct'] == a and PI[s]['correct'] == b for s in PI)})."})
            print("[case]", cid, "none", flush=True)

    # ---- G: identical unconstrained reconstruction, different semantics
    from geonesy.v02.recon import unconstrained_error
    for stem in PB:
        if not short(stem):
            continue
        k = idx[stem]; es = summ[k]
        pool = best.score_candidates(es)
        segs, _ = best.segmentations(es, pool, top_k=5)
        full = [s for s in segs if not s[2]]
        outs = []
        for s in full:
            ps = best._parse(s)
            if ps:
                c = max(ps, key=lambda c: c["total"]); outs.append((c, latex_of(c)))
        if len({o[1] for o in outs}) >= 2:
            (c0, l0), (c1, l1) = outs[0], next(o for o in outs if o[1] != outs[0][1])
            alive = sum(x is not None for x in es.strokes)
            png = f"case_G_{stem}.png"
            two_panel(png, es, [tuple(s.strokes) for s in c0["syms"]], [s.label for s in c0["syms"]], f"G  interpretation 1: {l0}",
                      es, [tuple(s.strokes) for s in c1["syms"]], [s.label for s in c1["syms"]], f"G  interpretation 2: {l1}   (pixel reconstruction of the two is identical)")
            add("G", "Identical pixel reconstruction, different semantics", stem, png,
                "Both interpretations are complete covers of the same primitives; rendering the explained primitives gives the same image, so an "
                "unconstrained reconstruction error cannot prefer either (error 0 for both). Only a prior over what a symbol may look like "
                "(template energy) or the layout model separates them.",
                system=BEST, unconstrained_error=[unconstrained_error(alive, c0["syms"], []), unconstrained_error(alive, c1["syms"], [])],
                interpretations=[{"latex": l0, "total": round(float(c0["total"]), 3)}, {"latex": l1, "total": round(float(c1["total"]), 3)}],
                ground_truth_matches=[int(best.canonical_key(c) == sets_of(gt[k]["labels"], gt[k]["edges"])) for c in (c0, c1)])
            break

    jdump(OD / "cases.json", {"systems": {"best": BEST, "base": BASE, "inverse": INV}, "cases": cases, "meta": run_meta()})
    with open(OD / "cases.md", "w") as fh:
        fh.write("# v0.2 case studies (development subset)\n\nSelection rule: first match in file order among expressions with at most "
                 f"{MAXS} strokes. Ground truth is used only for selection/annotation.\n")
        for c in cases:
            fh.write(f"\n## Case {c['case']} - {c['title']}\n\n- sample: `{c['sample_id']}`\n- ground truth: `{c.get('ground_truth_latex', '')}`\n- reason: {c['failure_reason']}\n")
            if c.get("figure"):
                fh.write(f"\n![case {c['case']}]({c['figure']})\n")
            for key in ("before", "after", "result"):
                if key in c:
                    fh.write(f"\n**{key}**: `{c[key]['prediction']}`; energy {c[key]['energy']}; top candidates {c[key]['top_candidates'][:3]}\n")
