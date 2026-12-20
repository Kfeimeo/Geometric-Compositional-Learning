"""Collect every v0.2 result file into results/v02/summary.{csv,json} and a self-contained offline report.html
(figures embedded as base64).  Nothing is recomputed; a missing input is listed as 'not available'."""
import base64, html, sys
from common import *


def J(p):
    p = OUT / p
    return json.load(open(p)) if p.exists() else None


def fmt(v):
    if isinstance(v, float):
        return f"{v:.4f}" if abs(v) < 100 else f"{v:.1f}"
    return html.escape(str(v))


def table(rows, cols, heads=None):
    if not rows:
        return "<p class='na'>not available</p>"
    h = "".join(f"<th>{html.escape(c)}</th>" for c in (heads or cols))
    b = "".join("<tr>" + "".join(f"<td>{fmt(r.get(c, ''))}</td>" for c in cols) + "</tr>" for r in rows)
    return f"<div class='tw'><table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>"


def img(path, cap=""):
    p = OUT / path
    if not p.exists():
        return f"<p class='na'>figure {html.escape(path)} not available</p>"
    return (f"<figure><img alt='{html.escape(cap)}' src='data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()}'>"
            f"<figcaption>{html.escape(cap)}</figcaption></figure>")


def fig(n, cap):
    return "".join(img(p.relative_to(OUT).as_posix(), cap) for p in sorted((OUT / "figures").glob(f"fig{n:02d}*.png"))) or f"<p class='na'>figure {n} not available</p>"


if __name__ == "__main__":
    S, rows = {}, []

    def put(exp, system, metric, value, subset=DEV_SUBSET, note=""):
        rows.append({"experiment": exp, "system": system, "subset": subset, "metric": metric, "value": value, "note": note})

    base = J("baseline/baseline.json"); S["baseline"] = base
    off = J("official_eval/official_eval.json"); S["official_eval"] = off
    aud = J("audit/feature_invariance_summary.json"); S["audit"] = {k: aud[k] for k in ("counts", "v0.2_by_block", "n_features_affected_ge10pct_samples_per_transform")} if aud else None
    H = {t.name[len("summary_"):-4]: read_rows(t) for t in sorted((OUT / "experiment_h").glob("summary_*.csv"))}
    S["experiment_h"] = {k: {r["variant"]: {m: r[m] for m in ("acc", "sir_expr", "sir_struct", "sir_symbol", "cpr", "delta_acc", "near_zero_geom", "near_zero_geom_changed") if m in r} for r in v} for k, v in H.items()}
    for tag, v in H.items():
        for r in v:
            for m in ("acc", "sir_expr", "cpr"):
                put("H", tag, f"{r['variant']}/{m}", r.get(m, ""))
    I = J("experiment_i/experiment_i.json"); S["experiment_i"] = I
    Jr = J("experiment_j/experiment_j.json"); S["experiment_j"] = Jr
    for r in (Jr or {}).get("rows", []):
        for m in ("top1", "top5", "macro_f1", "sir_exact_mean", "cpr_exact_mean"):
            put("J", r["feature_set"], m, r[m], note="isolated symbols, GT grouping")
    K = {}
    for f in sorted((OUT / "experiment_k").glob("experiment_k_*.json")):
        K[f.stem[len("experiment_k_"):]] = json.load(open(f))["rows"]
    S["experiment_k"] = K
    for sub, rr in K.items():
        for r in rr:
            for m in ("expression_rate", "structure_rate", "seg_f1", "cand_recall", "seconds_median"):
                put("K", r["system"], m, r.get(m, ""), sub)
    inv = J("experiment_k/inverse_feedback.json"); S["inverse_feedback"] = inv
    rec = J("experiment_k/reconstruction.json"); S["reconstruction"] = rec
    L = J("experiment_l/experiment_l.json"); S["experiment_l"] = L
    M = J("experiment_m/experiment_m.json"); S["experiment_m"] = M
    cases = J("cases/cases.json"); S["cases"] = cases
    final = J("final_test/final_test.json"); S["final_test"] = final
    S["meta"] = run_meta()
    write_rows(OUT / "summary.csv", rows, ["experiment", "system", "subset", "metric", "value", "note"])
    jdump(OUT / "summary.json", S)

    P = []
    A = P.append
    A("<h1>GeoComp v0.2 - Segmentation Invariance and Latent Composition</h1>")
    A(f"<p class='meta'>Generated from cached result files. Commit {html.escape(str(S['meta'].get('commit', '')))} - all numbers on the development subset "
      f"<code>{DEV_SUBSET}</code> unless a table says otherwise. The expression metric is the repository's symLG comparison, cross-checked against official LgEval "
      "(see section 1). Interpretation and the answers to Q1-Q17 are in <code>docs/v02_findings.md</code>.</p>")
    A("<h2>1. Baseline (v0.1) and official evaluation</h2>")
    if base:
        br = [{"run": k, **{m: v for m, v in d.items() if isinstance(v, (int, float))},
               "seg_f1": d.get("segmentation", {}).get("f1", "")} for k, d in base.get("runs", {}).items()]
        cols = [c for c in ("run", "n_expressions", "n_symbols", "expression_rate", "structure_rate", "le1_error_rate", "seg_f1", "classification_acc_given_seg", "top1", "top5") if any(c in r for r in br)]
        A(table(br, cols))
    if off:
        A(f"<pre>{html.escape(json.dumps({k: v for k, v in off.items() if k != 'meta'}, indent=1)[:2500])}</pre>")
    A("<h2>2. Feature invariance audit</h2>")
    if aud:
        A(f"<p>Category counts (A strict / B approximately invariant / C segmentation sensitive / D temporal auxiliary): <code>{html.escape(json.dumps(aud['counts']))}</code>; "
          f"v0.2 by block: <code>{html.escape(json.dumps(aud['v0.2_by_block']))}</code></p>")
    A(fig(6, "Figure 6 - feature sensitivity to segmentation transforms"))
    A("<h2>3. Experiment H - segmentation invariance stress test</h2>")
    for tag, v in H.items():
        A(f"<h3>system: {html.escape(tag)}</h3>")
        A(table(v, ["variant", "n_expr", "acc", "delta_acc", "delta_acc_lo", "delta_acc_hi", "sir_expr", "sir_struct", "sir_symbol", "cpr", "chamfer_median", "near_zero_geom", "near_zero_geom_changed", "js_mean", "drift_mean"]))
    for n, c in ((1, "Figure 1 - pieces vs accuracy"), (2, "Figure 2 - pieces vs SIR"), (3, "Figure 3 - pieces vs CPR")):
        A(fig(n, c))
    for n, c in ((4, "Figure 4 - order shuffling strength vs accuracy"), (5, "Figure 5 - geometric error vs probability of a changed result")):
        A(fig(n, c))
    A("<h2>4. Experiment I - candidate space and search</h2>")
    if I:
        A("<h3>I1 coverage curve (dev)</h3>" + f"<pre>{html.escape(json.dumps(I['I1_dev']['curve'], indent=0)[:2500])}</pre>")
        for k in ("I2_representability", "I3_candidate_recall", "I4_oracle_expression_recall", "I5_funnel", "I5_taxonomy"):
            A(f"<h3>{k}</h3><pre>{html.escape(json.dumps(I[k], indent=1)[:2500])}</pre>")
    for n, c in ((7, "Figure 7 - candidate recall"), (8, "Figure 8 - oracle expression recall"), (9, "Figure 9 - pipeline funnel")):
        A(fig(n, c))
    A("<h2>5. Experiment J - feature ablation (isolated symbols)</h2>")
    if Jr:
        A(table(Jr["rows"], ["feature_set", "dim", "top1", "top1_lo", "top1_hi", "top3", "top5", "top10", "macro_f1", "sir_exact_mean", "sir_exact_min", "cpr_exact_mean", "sir_raw_resample_x2", "sir_raw_split_k2", "train_seconds", "infer_ms_per_symbol(classifier)", "model_mb"]))
    A(fig(13, "Figure 13 - invariance vs discriminability"))
    A("<h2>6. Experiment K - system matrix</h2>")
    for sub, rr in K.items():
        A(f"<h3>{html.escape(sub)}" + (" - single held-out run after all decisions were fixed on the dev subset" if "test" in sub else " - development subset") + "</h3>")
        A(table(sorted(rr, key=lambda r: r["system"]), ["system", "derived_from", "changes", "n_evaluable", "expression_rate", "expression_rate_lo", "expression_rate_hi", "delta_vs_K0", "delta_lo", "delta_hi",
                    "structure_rate", "seg_f1", "symbol_recall(seg+label)", "cand_recall", "oracle_expr_recall(parsed candidates)", "mean_candidates", "candidate_pruning_events_mean",
                    "seconds_median", "seconds_p90", "seconds_p95", "peak_rss_mb_children", "inv_accepted", "fm_accepted"]))
    for n, c in ((10, "Figure 10 - system comparison"), (11, "Figure 11 - formula length vs accuracy"), (12, "Figure 12 - runtime vs accuracy"), (14, "Figure 14 - inverse feedback before/after")):
        A(fig(n, c))
    if inv:
        A("<h3>Inverse feedback (paired)</h3>")
        A(table(inv["pairs"], ["pair", "n", "rate_before", "rate_after", "delta", "delta_lo", "delta_hi", "fixed", "broken", "seg_fixed", "seg_broken", "trigger_rate", "constraints_proposed", "constraints_feasible",
                               "constraints_accepted", "forced_moves_tried", "forced_moves_accepted", "seconds_median_before", "seconds_median_after"]))
    if rec:
        A("<h3>Reconstruction energy</h3>")
        A(f"<pre>{html.escape(json.dumps({k: v for k, v in rec.items() if k != 'meta'}, indent=1))}</pre>")
    if final:
        A("<h2>7. Final held-out test run (single run after all decisions were fixed)</h2>")
        A(table(final["rows"], [c for c in ("system", "subset", "n_evaluable", "expression_rate", "expression_rate_lo", "expression_rate_hi", "delta_vs_K0", "delta_lo", "delta_hi", "structure_rate", "seg_f1", "seconds_median") if any(c in r for r in final["rows"])]))
        if final.get("note"):
            A(f"<p>{html.escape(final['note'])}</p>")
    A("<h2>Hypothesis C (added after the first round) - segment at turning points, recognise smooth pieces</h2>")
    A("<p>Systems C* / Cd* / Cx* in the tables above recognise corner-canonical pieces instead of the writer's strokes "
      "(<code>src/geonesy/v02/canon.py</code>: split at tangent turns &gt; 45 deg, join smooth continuations, canonical direction, canonical order). "
      "Their test-set rows are a second, post-hoc look at the test set. Interpretation: <code>docs/v02_findings.md</code>, section 17.</p>")
    for f in sorted((OUT / "experiment_k").glob("canon_stats_*.json")):
        A(f"<pre>{html.escape(json.dumps({k: v for k, v in json.load(open(f)).items() if k != 'meta'}, indent=1))}</pre>")
    cs = J("experiment_j/canon_symbols.json")
    if cs:
        A("<h3>Isolated symbols in the canonical piece space (protocol of experiment J)</h3>" + table(cs["rows"], ["canon", "features", "n_symbols", "top1", "top1_lo", "top1_hi"]))
    A(fig(16, "Figure 16 - corner-canonical systems under segmentation / direction / order perturbations"))
    A("<h2>7. Experiment L - generic layout and unseen compositions</h2>")
    if L:
        A(f"<p>{html.escape(str(L.get('note', '')))}</p>")
        A(table(read_rows(OUT / "experiment_l/experiment_l.csv"), ["split", "training", "model", "mode", "n", "expr_rate", "lo", "hi", "heldout_edge_recall"]))
        A(f"<details><summary>split definitions and support counts</summary><pre>{html.escape(json.dumps(L.get('splits'), indent=1)[:5000])}</pre></details>")
    A(fig(15, "Figure 15 - unseen compositions"))
    A("<h2>8. Experiment M - abstract concepts</h2>")
    if M:
        mr = read_rows(OUT / "experiment_m/experiment_m.csv")
        A(table(mr, list(mr[0].keys())))
        A(f"<details><summary>details</summary><pre>{html.escape(json.dumps({k: v for k, v in M.items() if k not in ('rows', 'meta')}, indent=1)[:5000])}</pre></details>")
    A("<h2>9. Case studies</h2>")
    for c in (cases or {}).get("cases", []):
        A(f"<h3>Case {c['case']} - {html.escape(c['title'])}</h3><p>sample <code>{html.escape(str(c['sample_id']))}</code>; ground truth <code>{html.escape(c.get('ground_truth_latex', ''))}</code></p>")
        A(f"<p>{html.escape(c['failure_reason'])}</p>")
        if c.get("figure"):
            A(img("cases/" + c["figure"], f"case {c['case']}"))
        for key in ("before", "after", "result"):
            if key in c:
                A(f"<details><summary>{key}: <code>{html.escape(c[key]['prediction'])}</code></summary><pre>{html.escape(json.dumps(c[key], indent=1, ensure_ascii=False))}</pre></details>")
        for key in ("geometry", "correct_candidate", "inverse_log", "interpretations", "unconstrained_error", "differing_supports"):
            if key in c:
                A(f"<details><summary>{key}</summary><pre>{html.escape(json.dumps(c[key], indent=1, ensure_ascii=False))}</pre></details>")
    css = ("body{font:15px/1.55 system-ui,sans-serif;color:#191919;max-width:1080px;margin:2rem auto;padding:0 1rem}h1{font-size:1.6rem}h2{margin-top:2.2rem;border-bottom:1px solid #e6e6e6;padding-bottom:.3rem}"
           ".tw{overflow-x:auto}table{border-collapse:collapse;font-size:12.5px}th,td{padding:3px 8px;border-bottom:1px solid #e6e6e6;text-align:right;white-space:nowrap}th{color:#666;font-weight:600}"
           "td:first-child,th:first-child{text-align:left}figure{margin:1rem 0}img{max-width:100%}figcaption,.meta,.na{color:#666;font-size:13px}pre{background:#f6f6f6;padding:.7rem;overflow-x:auto;font-size:12px}"
           "code{font-size:.92em}details{margin:.3rem 0}")
    (OUT / "report.html").write_text(f"<!doctype html><html lang='en'><head><meta charset='utf-8'><title>GeoComp v0.2 report</title><style>{css}</style></head><body>{''.join(P)}</body></html>")
    print("[saved results/v02/report.html]", len(rows), "summary rows")
