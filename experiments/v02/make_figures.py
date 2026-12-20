"""Regenerate every v0.2 figure from cached result files (no experiment is re-run).
Static PNGs, light surface; categorical colours in fixed slot order, one sequential hue for magnitude."""
import sys
from common import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 130, "savefig.bbox": "tight", "axes.titlesize": 11,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "lines.linewidth": 2, "lines.markersize": 6})
FIG = out_dir("figures")
BEST = sys.argv[1] if len(sys.argv) > 1 else "K2dw_t"
OTHERS = sys.argv[2:] or ["K7_K4d", "K4"]


def J(p):
    p = OUT / p
    return json.load(open(p)) if p.exists() else None


def save(fig, name):
    fig.savefig(FIG / name); plt.close(fig); print("[fig]", name)


def hsum(tag):
    p = OUT / f"experiment_h/summary_{tag}.csv"
    return {r["variant"]: r for r in read_rows(p)} if p.exists() else {}


def fl(x):
    try:
        return float(x)
    except Exception:
        return float("nan")


H = hsum("v01")
HQ = {s: hsum(f"{s}_quick") for s in [BEST] + OTHERS}
HQ = {k: v for k, v in HQ.items() if v}

# ---- 1-3: number of pieces vs accuracy / SIR / CPR
if H:
    series = [("primitive subdivision (exact, H1 uniform)", "H1_subprims_uniform_k{}", C[0]), ("stroke split (exact slice, H2)", "H2_split_exact_k{}", C[1]),
              ("stroke split + refit (H2)", "H2_split_refit_k{}", C[2])]
    for num, key, ylab, title in ((1, "acc", "expression rate", "Accuracy vs number of pieces"), (2, "sir_expr", "SIR (expression)", "Invariance vs number of pieces"),
                                  (3, "cpr", "CPR", "Correct-prediction retention vs number of pieces")):
        fig, ax = plt.subplots(figsize=(6.2, 3.6))
        for lab, pat, col in series:
            ks = [1, 2, 3, 5, 10]
            ys = [fl(H["identity"][key])] + [fl(H[pat.format(k)][key]) for k in ks[1:]]
            ax.plot(ks, ys, "-o", color=col, label=lab)
            ax.annotate(f"{ys[-1]:.2f}", (ks[-1], ys[-1]), textcoords="offset points", xytext=(6, -3), color=INK, fontsize=9)
        for si, (sn, hq) in enumerate(HQ.items()):
            for pat, mk in (("H1_subprims_uniform_k{}", "s"), ("H2_split_exact_k{}", "D")):
                pts = [(k, fl(hq[pat.format(k)][key])) for k in (2, 3, 10) if pat.format(k) in hq]
                if pts:
                    ax.plot(*zip(*pts), mk, color=C[3 + si], mec="white", mew=1, ls=":", lw=1.2,
                            label=f"{sn}: {'prim. subdivision' if mk == 's' else 'stroke split'}")
        ax.set_xscale("log"); ax.set_xticks([1, 2, 3, 5, 10]); ax.set_xticklabels(["1", "2", "3", "5", "10"])
        ax.set_xlabel("pieces per primitive / per stroke (k)"); ax.set_ylabel(ylab); ax.set_ylim(-0.02, 1.02 if key != "acc" else None)
        ax.set_title(f"{title} — v0.1 (lines), n=555 dev expressions"); ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))
        save(fig, f"fig{num:02d}_pieces_vs_{key}.png")
    # ---- 4: order permutation strength
    names = [("identity", "original"), ("H5_permute_adjacent", "one adjacent\nswap"), ("H5_permute_dots_bars_last", "dots/bars\nlast"),
             ("H5_permute_local", "local shuffle\n(window 3)"), ("H5_permute_global", "global\nshuffle")]
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    allsys = [("v0.1", H)] + list(HQ.items())
    w = 0.8 / len(allsys)
    for si, (sn, hs) in enumerate(allsys):
        xs = [i + si * w for i, (v, _) in enumerate(names) if v in hs]
        ys = [fl(hs[v]["acc"]) for v, _ in names if v in hs]
        ax.bar(xs, ys, w * 0.92, color=C[si], label=sn)
        for x, y in zip(xs, ys):
            ax.text(x, y + 0.004, f"{y:.2f}", ha="center", fontsize=6.5, color=INK)
    ax.set_xticks([i + w * (len(allsys) - 1) / 2 for i in range(len(names))]); ax.set_xticklabels([n for _, n in names], fontsize=8)
    ax.set_ylabel("expression rate"); ax.set_title("Stroke-order permutation strength vs accuracy (geometry unchanged)")
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5)); ax.set_ylim(0, 0.27)
    ax.text(0.0, -0.3, "v0.2 systems were run on the reduced variant set (no adjacent-swap / local-shuffle runs).", transform=ax.transAxes, fontsize=7.5, color=MUTED)
    save(fig, "fig04_order_vs_accuracy.png")

# ---- 5: geometric error vs P(prediction changes)
p = OUT / "experiment_h/per_expression_v01.csv.gz"
if p.exists():
    R = [r for r in read_rows(p) if r["family"] not in ("H0", "H10") and r["chamfer"] not in ("", "nan")]
    ch = np.array([max(fl(r["chamfer"]), 1e-6) for r in R]); chg = np.array([1 - int(r["same_expr"]) for r in R])
    fam = np.array([r["family"] for r in R]); lev = np.array([r["level"] for r in R])
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for i, (lab, m) in enumerate((("raw-level variants (refit): H2, H3, H4, H6", lev == "raw"), ("exact summary-level variants: H1 (primitive subdivision)", fam == "H1"),
                                  ("exact summary-level variants: H2/H4/H5/H6/H8 (stroke level)", (lev == "summary") & np.isin(fam, ["H2", "H4", "H5", "H6", "H8"])))):
        edges = np.logspace(-6, 0, 13)
        xs, ys = [], []
        for a, b in zip(edges[:-1], edges[1:]):
            mm = m & (ch >= a) & (ch < b)
            if mm.sum() >= 30:
                xs.append(np.sqrt(a * b)); ys.append(chg[mm].mean())
        ax.plot(xs, ys, "-o", color=C[i], label=lab)
    ax.axvline(1e-3, color=MUTED, lw=1, ls="--"); ax.text(1.15e-3, 0.03, "near-zero threshold\n(1e-3 units)", fontsize=8, color=MUTED)
    ax.set_xscale("log"); ax.set_ylim(0, 1.02); ax.set_xlabel("Chamfer distance to the original geometry [expression units] (floor ~3e-4 = metric discretisation)")
    ax.set_ylabel("P(prediction changes)"); ax.set_title("Geometric error vs probability that the v0.1 prediction changes")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    save(fig, "fig05_geometry_error_vs_change.png")

# ---- 6: feature sensitivity heatmap (v0.1, 110 dims)
p = OUT / "audit/feature_invariance.csv"
if p.exists():
    R = [r for r in read_rows(p) if r["transform"] not in ("WORST_OVER_EXACT", "pen_width_2_vs_4")]
    for fs, fname, h in (("v0.1", "fig06_feature_sensitivity_v01.png", 15), ("v0.2", "fig06b_feature_sensitivity_v02.png", 22)):
        rows = [r for r in R if r["feature_set"] == fs]
        feats = list(dict.fromkeys(r["feature_name"] for r in rows)); trs = list(dict.fromkeys(r["transform"] for r in rows))
        M = np.zeros((len(feats), len(trs)))
        for r in rows:
            M[feats.index(r["feature_name"]), trs.index(r["transform"])] = fl(r["normalized_change"])
        cat = {r["feature_name"]: r["category"] for r in rows}
        order = np.argsort(-M[:, : 10].max(1))
        fig, ax = plt.subplots(figsize=(7.2, h))
        im = ax.imshow(np.clip(M[order], 0, 1), aspect="auto", cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(trs))); ax.set_xticklabels(trs, rotation=60, ha="right", fontsize=7)
        ax.set_yticks(range(len(feats))); ax.set_yticklabels([f"{feats[i]}  [{cat[feats[i]]}]" for i in order], fontsize=5.5)
        ax.grid(False); ax.axvline(9.5, color=INK, lw=1)
        ax.set_title(f"{fs} features: mean |change| / train scale under each transform\n(sorted by worst exact transform; left of the line = exact geometry; [A/B/C/D] = measured category; clipped at 1)", fontsize=9)
        fig.colorbar(im, ax=ax, shrink=0.3, label="normalised change")
        save(fig, fname)

# ---- 7-9: experiment I
I = J("experiment_i/experiment_i.json")
if I:
    cur = I["I3_candidate_recall"]["curve"]
    fig, ax = plt.subplots(figsize=(5.8, 3.5))
    for i, k in enumerate(("support", "label", "both")):
        ys = [c[k]["mean"] for c in cur]
        ax.plot([c["K"] for c in cur], ys, "-o", color=C[i], label={"support": "support (stroke set) in top-K", "label": "label in top-K (given support)", "both": "both"}[k])
        ax.annotate(f"{ys[-1]:.3f}", (cur[-1]["K"], ys[-1]), textcoords="offset points", xytext=(5, -3 - 9 * i), fontsize=8, color=INK)
    ax.set_xscale("log"); ax.set_xticks([c["K"] for c in cur]); ax.set_xticklabels([str(c["K"]) for c in cur]); ax.set_ylim(0.7, 1.0)
    ax.set_xlabel("K"); ax.set_ylabel("recall over ground-truth symbols"); ax.set_title("v0.1 candidate recall@K (5,669 dev symbols)"); ax.legend(fontsize=8, loc="lower right")
    save(fig, "fig07_candidate_recall.png")
    cur = I["I4_oracle_expression_recall"]["curve"]
    fig, ax = plt.subplots(figsize=(5.8, 3.5))
    for i, (k, lab) in enumerate((("L1_segmentation", "GT segmentation in K-best"), ("L2_seg+labels", "+ all GT labels in alt-5"), ("L3_expression", "GT expression in K best parses"))):
        pts = [(c["K"], c[k]["mean"]) for c in cur if isinstance(c[k], dict)]
        ax.plot(*zip(*pts), "-o", color=C[i], label=lab)
        ax.annotate(f"{pts[-1][1]:.3f}", pts[-1], textcoords="offset points", xytext=(5, -3), fontsize=8, color=INK)
    ub = I["I4_oracle_expression_recall"]["L4_upper_bound_representable"]["mean"]
    ax.axhline(ub, color=MUTED, ls="--", lw=1); ax.text(1.05, ub + 0.01, f"representable at all (upper bound) {ub:.3f}", fontsize=8, color=MUTED)
    ax.set_xscale("log"); ax.set_xticks([c["K"] for c in cur]); ax.set_xticklabels([str(c["K"]) for c in cur]); ax.set_ylim(0, 0.9)
    ax.set_xlabel("K"); ax.set_ylabel("fraction of expressions"); ax.set_title("v0.1 oracle expression recall@K (555 dev expressions)"); ax.legend(fontsize=8, loc="center right")
    save(fig, "fig08_oracle_expression_recall.png")
    f = I["I5_funnel"]
    labs = list(f)
    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    ax.barh(range(len(labs)), [f[k] for k in labs], color=C[0], height=0.7)
    for i, k in enumerate(labs):
        ax.text(f[k] + 6, i, f"{f[k]}  ({f[k] / f['total']:.0%})", va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(labs))); ax.set_yticklabels([k.replace("_", " ") for k in labs], fontsize=8); ax.invert_yaxis(); ax.set_xlim(0, 680)
    ax.set_xlabel("dev expressions surviving every stage so far"); ax.set_title("Search funnel of v0.1 (ground truth still alive after each stage)"); ax.grid(axis="y", visible=False)
    save(fig, "fig09_search_funnel.png")

# ---- 10-12, 14: experiment K
K = J(f"experiment_k/experiment_k_{DEV_SUBSET}.json")
if K:
    rows = sorted(K["rows"], key=lambda r: r["system"])
    fig, ax = plt.subplots(figsize=(7.0, 0.3 * len(rows) + 1.4))
    y = np.arange(len(rows))
    ax.barh(y, [r["expression_rate"] for r in rows], color=[C[1] if r["system"] == "K0" else C[0] for r in rows], height=0.7)
    ax.errorbar([r["expression_rate"] for r in rows], y, xerr=[[r["expression_rate"] - r["expression_rate_lo"] for r in rows], [r["expression_rate_hi"] - r["expression_rate"] for r in rows]],
                fmt="none", ecolor=INK, lw=1, capsize=2)
    for i, r in enumerate(rows):
        ax.text(r["expression_rate_hi"] + 0.004, i, f"{r['expression_rate']:.3f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(y); ax.set_yticklabels([r["system"] for r in rows], fontsize=8); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    ax.set_xlabel("expression rate on the dev set (95 % bootstrap CI; orange = v0.1)"); ax.set_title("Model matrix (Experiment K), n=555")
    save(fig, "fig10_model_matrix.png")
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    LAB = {"K0": (5, 3), "K1": (5, -9), "K2": (5, -9), "K2d": (5, 3), "K3": (5, 3), "K4": (-18, 3), "K4d": (-22, 6), "K2dw_t": (5, -11), "K7_K4d": (-8, 9),
           "K8_K4d": (5, 3), "K4dw_t": (5, 3), "K4w": (5, 3), "K3w": (5, 3), "K5_K4d_k1": (5, -10)}
    for r in rows:
        lab = r["system"] in LAB
        ax.plot(r["seconds_median"] * 1e3, r["expression_rate"], "o", color=C[1] if r["system"] == "K0" else (C[0] if lab else "#b8b8b8"), mec="white", mew=1, ms=8 if lab else 6,
                zorder=3 if lab else 2)
        if lab:
            ax.annotate(r["system"], (r["seconds_median"] * 1e3, r["expression_rate"]), textcoords="offset points", xytext=LAB[r["system"]], fontsize=7.5, color=INK)
    ax.text(0.0, -0.27, "Grey: the remaining configurations (all rows in experiment_k_*.csv). 95% CI half-width of each point is about 0.034.", transform=ax.transAxes, fontsize=7.5, color=MUTED)
    ax.set_xscale("log"); ax.set_xlabel("median recognition time per expression [ms] (primitive fitting excluded)"); ax.set_ylabel("expression rate (dev)")
    ax.set_title("Runtime vs accuracy")
    save(fig, "fig12_runtime_vs_accuracy.png")
    # 11: length vs accuracy
    bins = [(1, 5), (6, 10), (11, 20), (21, 999)]
    fig, ax = plt.subplots(figsize=(6.0, 3.5))
    shown = [s for s in ["K0", BEST] + OTHERS if (OUT / f"experiment_k/per_expression_{s}_{DEV_SUBSET}.csv.gz").exists()]
    for si, s in enumerate(shown):
        per = read_rows(OUT / f"experiment_k/per_expression_{s}_{DEV_SUBSET}.csv.gz")
        ys = [np.mean([int(r["correct"]) for r in per if a <= int(r["n_gt_symbols"]) <= b]) for a, b in bins]
        w = 0.8 / len(shown)
        ax.bar(np.arange(4) + si * w, ys, w * 0.92, color=C[si], label=s)
        for x, yv in zip(np.arange(4) + si * w, ys):
            ax.text(x, yv + 0.005, f"{yv:.2f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(np.arange(4) + 0.4 - 0.4 / len(shown)); ax.set_xticklabels(["1-5", "6-10", "11-20", ">20"]); ax.set_xlabel("ground-truth symbols in the expression")
    ax.set_ylabel("expression rate (dev)"); ax.set_title("Formula length vs accuracy"); ax.legend(fontsize=8)
    save(fig, "fig11_length_vs_accuracy.png")
    inv = J("experiment_k/inverse_feedback.json")
    if inv:
        fig, ax = plt.subplots(figsize=(6.4, 3.2))
        labs = [r["pair"] for r in inv["pairs"]]
        ax.bar(np.arange(len(labs)) - 0.2, [r["fixed"] for r in inv["pairs"]], 0.38, color=C[2], label="errors corrected")
        ax.bar(np.arange(len(labs)) + 0.2, [r["broken"] for r in inv["pairs"]], 0.38, color=C[1], label="new errors introduced")
        for i, r in enumerate(inv["pairs"]):
            ax.text(i - 0.2, r["fixed"] + 0.2, str(r["fixed"]), ha="center", fontsize=9); ax.text(i + 0.2, r["broken"] + 0.2, str(r["broken"]), ha="center", fontsize=9)
        ax.set_xticks(range(len(labs))); ax.set_xticklabels(labs, fontsize=7); ax.set_ylabel("dev expressions"); ax.legend(fontsize=8)
        ax.set_title("Inverse-constraint feedback: before vs after (paired, n=555)")
        save(fig, "fig14_inverse_feedback.png")

# ---- 13: Pareto invariance vs discriminability (experiment J)
Jr = J("experiment_j/experiment_j.json")
if Jr:
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for r in Jr["rows"]:
        ax.plot(r["sir_exact_mean"], r["top1"], "o", color=C[1] if r["feature_set"].startswith("J0") else C[0], ms=8, mec="white", mew=1)
        ax.annotate(r["feature_set"].split("_")[0] + f" ({r['dim']}d)", (r["sir_exact_mean"], r["top1"]), textcoords="offset points", xytext=(5, 4), fontsize=8, color=INK)
    ax.set_xlabel("invariance: mean symbol SIR over 5 exact transforms"); ax.set_ylabel("discriminability: isolated-symbol top-1 (dev)")
    ax.set_title("Invariance vs discriminability (Experiment J; orange = original 110 dims)")
    save(fig, "fig13_pareto_invariance_vs_accuracy.png")

# ---- 15: unseen compositions (experiment L)
L = J("experiment_l/experiment_l.json")
if L:
    sp = [(n, d) for n, d in L["splits"].items() if "results" in d]
    if sp:
        fig, axes = plt.subplots(1, len(sp), figsize=(3.0 * len(sp), 3.6), sharey=True, squeeze=False)
        for ax, (n, d) in zip(axes[0], sp):
            for i, m in enumerate(("L0", "L1", "L2", "L3")):
                r, f = d["results"][f"restricted/{m}/oracle_seg+label"], d["results"][f"full/{m}/oracle_seg+label"]
                ax.bar(i, r["expr_rate"], 0.7, color=C[i]); ax.errorbar(i, r["expr_rate"], yerr=[[r["expr_rate"] - r["lo"]], [r["hi"] - r["expr_rate"]]], fmt="none", ecolor=INK, lw=1, capsize=2)
                ax.plot([i - 0.35, i + 0.35], [f["expr_rate"]] * 2, color=INK, lw=1.5)
                ax.text(i, 0.02, f"{r['expr_rate']:.2f}", ha="center", fontsize=8, color="white")
            ax.set_xticks(range(4)); ax.set_xticklabels(["L0\npair", "L1\ngeom", "L2\n+type", "L3\nhier."], fontsize=8)
            ax.set_title(f"{n}\n(n={d['n_heldout_test_expr']})", fontsize=8); ax.set_ylim(0, 1)
        axes[0][0].set_ylabel("expression rate, oracle seg+labels\n(bar: composition held out of training; line: full training)")
        save(fig, "fig15_unseen_compositions.png")

# ---- 16: corner-canonical systems (hypothesis C) under segmentation perturbations
CAN = [("v01", "v0.1"), (f"{BEST}_quick", BEST), ("K4_quick", "K4 (invariant features only)"), ("Cd2w_t_quick", "Cd2w_t (corner pieces, time-contiguous)"),
       ("Cx4d_t_quick", "Cx4d_t (corner pieces, canonical order)")]
VAR = [("identity", "original"), ("H2_split_exact_k2", "each stroke\ncut in 2"), ("H2_split_exact_k3", "each stroke\ncut in 3"), ("H4_reverse_all", "all strokes\nreversed"),
       ("H5_permute_global", "stroke order\nshuffled"), ("H8_duplicate", "strokes\nretraced")]
HS = [(lab, hsum(tag)) for tag, lab in CAN if hsum(tag)]
if len(HS) >= 4 and all(v in h for _, h in HS[-2:] for v, _ in VAR):
    fig, ax = plt.subplots(figsize=(9.2, 3.8))
    w = 0.8 / len(HS)
    for i, (lab, h) in enumerate(HS):
        ys = [fl(h[v]["acc"]) if v in h else np.nan for v, _ in VAR]
        xs = np.arange(len(VAR)) - 0.4 + w * (i + 0.5)
        ax.bar(xs, ys, w * 0.92, color=C[i], label=lab)
        for x, y in zip(xs, ys):
            if y == y:
                ax.text(x, y + 0.004, f"{100 * y:.0f}", ha="center", fontsize=7, color=INK)
    ax.set_xticks(range(len(VAR))); ax.set_xticklabels([l for _, l in VAR]); ax.grid(axis="x", visible=False)
    ax.set_ylabel("expression rate (dev, n=555)"); ax.set_title("Same ink geometry, different stroke segmentation / direction / order")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8)
    save(fig, "fig16_corner_canonical_invariance.png")
