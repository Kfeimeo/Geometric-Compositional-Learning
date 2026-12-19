#!/usr/bin/env python
"""Turn results/*.json into Markdown tables (results/tables.md) – numbers in
docs/experiments.md are pasted from this output, never typed by hand."""
import json, os

R = "results"
out = []


def load(n):
    p = f"{R}/{n}.json"
    return json.load(open(p)) if os.path.exists(p) else None


def table(header, rows):
    out.append("| " + " | ".join(header) + " |")
    out.append("|" + "---|" * len(header))
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    out.append("")


f = lambda x, n=4: "–" if x is None else (f"{x:.{n}f}" if isinstance(x, float) else str(x))
pc = lambda x: "–" if x is None else f"{100 * x:.2f}%"

A = load("exp_a_primitives")
if A:
    out.append(f"## A. primitive reconstruction ({A['n_expressions']} val expressions, {A['rows'][0]['strokes']} strokes)\n")
    table(["types", "λ", "rms [u]", "max-err p50", "max-err p95", "prims/stroke", "params/stroke", "compression", "ms/stroke",
           "top-1 recall@.08", "top-3 recall@.08"],
          [[r["types"], r["lambda"], f(r["rms_units"]), f(r["max_err_p50"]), f(r["max_err_p95"]), f(r["prims_per_stroke"], 2),
            f(r["params_per_stroke"], 2), f(r["compression_ratio"], 2), f(r["ms_per_stroke"], 2),
            pc(r["top1_recall@0.08"]), pc(r["top3_recall@0.08"])] for r in A["rows"]])
    r = [x for x in A["rows"] if x["types"] == "Segment+Arc+Bezier" and x["lambda"] == 0.5][0]
    out.append(f"primitive type counts at default setting: {r['kinds']}\n")
B = load("exp_b_canonical")
if B:
    out.append(f"## B. canonicalisation ({B['n_base_programs']} real stroke programs x {B['variants_per_program']} variants)\n")
    for key in ("float_exact_variants", "inexact_variants"):
        v = B[key]
        out.append(f"**{key}**: {v['candidates']} candidates, {v['tree_nodes']} tree nodes\n")
        rows = [["none (structural identity)", v["none"]["unique"], "–", "–", "–", "–"],
                ["hash-consing (DAG sharing)", v["hash_consing"]["unique"], "–", "–", "–",
                 f"DAG nodes {v['hash_consing']['dag_nodes']} (sharing x{v['hash_consing']['sharing_factor']:.2f})"]]
        for k in ("algebraic", "algebraic+geometric"):
            x = v[k]
            rows.append([k, x["unique"], f"{x['groups_fully_merged']}/{B['n_base_programs']}", f(x["seconds"], 2), f(x["peak_mem_mb"], 1),
                         f"mean size {x['mean_size_after']:.2f}; max deviation {x['max_semantic_deviation']:.1e}"])
        x = v["egraph"]
        rows.append([f"e-graph ({x.get('groups', B['n_base_programs'])} groups)", x["unique"],
                     f"{x['groups_fully_merged']}/{x.get('groups', B['n_base_programs'])}", f(x["seconds"], 2), f(x["peak_mem_mb"], 1),
                     f"e-nodes {x['enodes_total']}; stops {x['stop_reasons']}; max deviation {x['max_semantic_deviation']:.1e}"])
        table(["method", "unique representatives", "groups fully merged", "seconds", "peak MB", "notes"], rows)
CD = load("exp_cd_recognition")
if CD:
    out.append("## C. isolated symbols (ground-truth segmentation)\n")
    table(["split/subset", "symbols", "top-1", "top-5", "top confusions (gt→pred ×n)"],
          [[k, v["n_symbols"], pc(v["top1"]), pc(v["top5"]),
            ", ".join(f"`{a}`→`{b}` ×{n}" for a, b, n in v["top_confusions(gt,pred,count)"][:6])] for k, v in CD["C"].items()])
    out.append("## D. expression-level (self-implemented SymLG-set metrics)\n")
    rows = []
    for k, v in CD["D"].items():
        seg = v.get("stroke_symbol_seg", v.get("segmentation", {}))
        rows.append([k, v["n_expressions"], pc(v["expression_rate"]), pc(v["structure_rate"]), pc(v["le1_error_rate"]),
                     pc(v["le2_error_rate"]), f(v["mean_tree_edit_distance"], 2), pc(v.get("classification_acc_given_seg")),
                     f(v["mean_parse_seconds"], 3)])
    table(["split/subset/mode", "n", "ExpRate", "structure", "≤1 err", "≤2 err", "mean TED", "cls acc | seg", "s/expr"], rows)
    k = "test/CROHME2023_test/auto"
    extra = {a: b for a, b in CD["D"][k].items() if isinstance(b, dict)}
    out.append(f"stroke-level P/R/F for {k}: " + json.dumps(extra) + "\n")
E = load("exp_e_inverse")
if E:
    out.append("## E. inverse propagation (prototype learning on real train strokes)\n")
    for lab, res in E["classes"].items():
        s = res["_structure"]
        out.append(f"**class `{lab}`** – params {s['n_params']}, residuals {s['n_residuals']}, initial loss {s['initial_loss']:.1f}, "
                   f"best loss {s['best_loss']:.4f} (rms {s['rms_residual_units_at_best']:.3f} u), Jacobian null-space dim at solution "
                   f"{s['jacobian_null_dim_at_solution(sv<1e-9*max)']}, |Δloss| along gauge orbit {s['loss_change_along_gauge_orbit']:.1e}\n")
        table(["method", "final loss", "iterations", "iters to within 1%", "seconds", "monotone", "update types"],
              [[n, f(v["final_loss"], 4), v["iterations"], f(v["iters_to_1pct_of_best"]), f(v["seconds"], 3), v["monotone"],
                ", ".join(f"{k.split(' ')[0]} {x:.0%}" for k, x in v["inverse_type_fractions"].items() if x > 0)]
               for n, v in res.items() if not n.startswith("_")])
    out.append("**linear chains (200 random trials each)**\n")
    table(list(E["linear_chains"][0].keys()), [[f(v) if isinstance(v, float) and abs(v) > 1e-3 else (f"{v:.1e}" if isinstance(v, float) else v)
                                               for v in r.values()] for r in E["linear_chains"]])
F = load("exp_f_concepts")
if F:
    out.append(f"## F. concept libraries ({F['n_train_symbols']} train / {F['n_val_symbols']} held-out val symbol programs, "
               f"{F['bits_per_token']:.2f} bits/token)\n")
    table(["library", "#concepts", "train total bits", "held-out total bits", "held-out tokens/symbol", "lossless", "val top-1 (+concept counts)"],
          [[k, len(v["concepts"]), f(v["train"]["total_bits"], 0), f(v["val_heldout"]["total_bits"], 0),
            f(v["val_heldout"]["mean_tokens_per_symbol"], 2), v["train"]["lossless_expand"] and v["val_heldout"]["lossless_expand"],
            pc(v["val_top1_with_concept_count_features"])] for k, v in F["libraries"].items()])
    for k in ("auto (mined)", "hybrid (manual + mined)", "manual"):
        v = F["libraries"][k]
        out.append(f"**{k}**\n")
        table(["concept", "train uses", "held-out uses", "classes using it (held-out)"],
              [[f"`{c}`", v["train"]["uses"].get(c.split("(")[0], 0), v["val_heldout"]["uses"].get(c.split("(")[0], 0),
                v["val_heldout"]["n_classes_using"].get(c.split("(")[0], 0)] for c in v["concepts"]])
G = load("exp_g_generalization")
if G:
    out.append("## G. compositional generalisation (non-official splits)\n")
    rows = []
    for name, r in G["splits"].items():
        for b in ("ood", "iid"):
            rows.append([name, b, r[f"n_test_{b}"] if f"n_test_{b}" in r else "", r["n_train_expr"],
                         pc(r[f"{b}/restricted/auto"]["expression_rate"]), pc(r[f"{b}/full/auto"]["expression_rate"]),
                         pc(r[f"{b}/restricted/oracle_seg+label"]["expression_rate"]), pc(r[f"{b}/full/oracle_seg+label"]["expression_rate"])])
    table(["split", "bucket", "n (before cap 600)", "train expr", "auto: restricted", "auto: full", "oracle seg+label: restricted",
           "oracle seg+label: full"], rows)
O = load("exp_offline")
if O:
    out.append("## offline probe\n\n" + json.dumps(O) + "\n")
open(f"{R}/tables.md", "w").write("\n".join(out))
print("\n".join(out))
