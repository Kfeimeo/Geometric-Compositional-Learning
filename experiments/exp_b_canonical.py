"""Experiment B – canonicalisation ablation on real fitted stroke programs."""
import random, time, tracemalloc
import numpy as np
from common import save, need_data
from geonesy.canonical.egraph import EGraph, Limits
from geonesy.canonical.normalizer import N, N_algebraic, normalize
from geonesy.canonical.variants import random_variant
from geonesy.core.expression import Expr, from_curve, to_curve
from geonesy.data.crohme import iter_items
from geonesy.data.inkml import read_ink
from geonesy.geometry.fitting import expression_unit, extract_primitives

need_data()
rng = random.Random(0)
bases = []
for it in list(iter_items("val"))[::9]:
    ink = read_ink(it.inkml)
    strokes = [s for s in ink.strokes if len(s)]
    unit, org = expression_unit(strokes)
    for sid, s in enumerate(strokes):
        f = extract_primitives(s, unit, org, sid)[0]
        if len(f.prims) >= 3:
            bases.append(from_curve(f.curve()))
    if len(bases) >= 250:
        break
bases = bases[:250]
V = 8
out = {"n_base_programs": len(bases), "variants_per_program": V}
for exact in (True, False):
    groups = [[b] + [random_variant(b, rng, depth=rng.randrange(2, 6), exact=exact) for _ in range(V)] for b in bases]
    flat = [e for g in groups for e in g]
    res = {"candidates": len(flat), "tree_nodes": sum(e.size for e in flat)}

    def consistency(rep_of):
        worst = 0.0
        t = np.linspace(0.013, 0.987, 23)
        for e in flat[::7]:
            r = rep_of(e)
            c1, c2 = to_curve(e), to_curve(r)
            brk = np.concatenate([getattr(c, "breakpoints", lambda: np.array([0, 1.0]))() for c in (c1, c2)])
            tt = np.array([x for x in t if np.min(np.abs(brk - x)) > 1e-6])
            worst = max(worst, float(np.abs(c1.evaluate(tt) - c2.evaluate(tt)).max()))
        return worst

    # 1. none: structural identity (this is what hash-consing gives for free)
    res["none"] = {"unique": len({e.id for e in flat})}
    seen = set()
    for e in flat:
        stack = [e]
        while stack:
            x = stack.pop()
            if x.id not in seen:
                seen.add(x.id); stack.extend(x.args)
    res["hash_consing"] = {"unique": len({e.id for e in flat}), "dag_nodes": len(seen),
                           "sharing_factor": res["tree_nodes"] / len(seen)}
    for name, fn in (("algebraic", N_algebraic), ("algebraic+geometric", N)):
        tracemalloc.start(); t0 = time.perf_counter()
        reps = [fn(e) for e in flat]
        dt = time.perf_counter() - t0; mem = tracemalloc.get_traced_memory()[1]; tracemalloc.stop()
        res[name] = {"unique": len({r.id for r in reps}), "seconds": dt, "peak_mem_mb": mem / 1e6,
                     "mean_size_after": float(np.mean([r.size for r in reps])),
                     "groups_fully_merged": sum(len({fn(e).id for e in g}) == 1 for g in groups),
                     "max_semantic_deviation": consistency(fn)}
        print(exact, name, res[name])
    # e-graph: one graph per group (bounded)
    tracemalloc.start(); t0 = time.perf_counter()
    uniq = 0; merged = 0; nodes = 0; stops = {}; worst = 0.0
    lim = Limits(max_iters=8, max_nodes=4000, max_seconds=2.0)
    eg_groups = groups if exact else groups[:100]
    for gi, g in enumerate(eg_groups):
        eg = EGraph()
        roots = [eg.add_expr(e) for e in g]
        st = eg.saturate(limits=lim)
        k = len({eg.find(r) for r in roots})
        uniq += k; merged += k == 1; nodes += st["nodes"]; stops[st["stop"]] = stops.get(st["stop"], 0) + 1
        if gi % 10 == 0:
            best, _ = eg.extract(roots[0])
            c1, c2 = to_curve(g[0]), to_curve(best)
            tt = np.linspace(0.013, 0.987, 23)
            brk = np.concatenate([getattr(c, "breakpoints", lambda: np.array([0, 1.0]))() for c in (c1, c2)])
            tt = np.array([x for x in tt if np.min(np.abs(brk - x)) > 1e-6])
            worst = max(worst, float(np.abs(c1.evaluate(tt) - c2.evaluate(tt)).max()))
    dt = time.perf_counter() - t0; mem = tracemalloc.get_traced_memory()[1]; tracemalloc.stop()
    res["egraph"] = {"groups": len(eg_groups), "candidates": sum(len(g) for g in eg_groups), "unique": uniq, "seconds": dt, "peak_mem_mb": mem / 1e6, "groups_fully_merged": merged,
                     "enodes_total": nodes, "stop_reasons": stops, "max_semantic_deviation": worst}
    print(exact, "egraph", res["egraph"])
    out["float_exact_variants" if exact else "inexact_variants"] = res
save("exp_b_canonical", out)
