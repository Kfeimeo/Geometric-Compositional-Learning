"""Evaluation metrics – SELF-IMPLEMENTED, *not* the official lgeval tool.

symLG-style comparison identifies a symbol by its relation path from the
root (as lgeval does for symLG files), so no stroke information is needed:

  expression exact  : identical {(path,label)} and {(path_p,path_c,rel)} sets
  structure exact   : identical path sets / relation sets ignoring labels
Stroke-level metrics (need the InkML segmentation ground truth):
  segmentation P/R/F1, classification accuracy on correctly segmented
  symbols, relation P/R/F1 over (parent strokes, child strokes, relation).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

from ..data.symlg import SymLG


def symlg_compare(pred: SymLG, gt: SymLG) -> dict:
    pn, pr = pred.as_sets()
    gn, gr = gt.as_sets()
    pp, gp = {p for p, _ in pn}, {p for p, _ in gn}
    return {
        "exact": pn == gn and pr == gr,
        "structure": pp == gp,
        "node_tp": len(pn & gn), "node_pred": len(pn), "node_gt": len(gn),
        "rel_tp": len(pr & gr), "rel_pred": len(pr), "rel_gt": len(gr),
        "sym_errors": len(pn ^ gn), "rel_errors": len(pr ^ gr),
        "path_graph_edit": len(pn ^ gn) + len(pr ^ gr),
    }


def stroke_level(pred_syms, pred_edges, gt_syms, gt_edges) -> dict:
    """pred_syms/gt_syms: {id: (frozenset strokes, label)}; edges: (pid, cid, rel)."""
    P = {v[0]: v[1] for v in pred_syms.values()}
    G = {v[0]: v[1] for v in gt_syms.values()}
    seg_tp = set(P) & set(G)
    cls_ok = sum(1 for s in seg_tp if P[s] == G[s])
    pe = {(pred_syms[p][0], pred_syms[c][0], r) for p, c, r in pred_edges}
    ge = {(gt_syms[p][0], gt_syms[c][0], r) for p, c, r in gt_edges if p in gt_syms and c in gt_syms}
    return {"seg_tp": len(seg_tp), "seg_pred": len(P), "seg_gt": len(G), "cls_ok": cls_ok,
            "srel_tp": len(pe & ge), "srel_pred": len(pe), "srel_gt": len(ge)}


def prf(tp, npred, ngt) -> dict:
    p = tp / npred if npred else 0.0
    r = tp / ngt if ngt else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}


# ---- tree edit distance (Zhang-Shasha, unit costs) -------------------------
def _to_ordered(g: SymLG):
    order = {"Above": 0, "Sup": 1, "Inside": 2, "Sub": 3, "Below": 4, "Right": 5}
    kids = defaultdict(list)
    for p, c, r in g.edges:
        kids[p].append((order.get(r, 9), r, c))
    roots = g.roots()
    def build(n, rel):
        return ((rel, g.labels.get(n, "?")), [build(c, r) for _, r, c in sorted(kids[n])])
    if not roots:
        return (("root", ""), [])
    return (("root", ""), [build(r, "") for r in sorted(roots)])


def tree_edit_distance(a: SymLG, b: SymLG) -> int:
    def post(t):
        labels, lmd, keyroots = [], [], []
        def walk(n):
            first = None
            for c in n[1]:
                f = walk(c)
                if first is None:
                    first = f
            labels.append(n[0])
            idx = len(labels) - 1
            lmd.append(first if first is not None else idx)
            return lmd[idx]
        walk(t)
        seen = {}
        for i, l in enumerate(lmd):
            seen[l] = i
        return labels, lmd, sorted(seen.values())
    A, la, ka = post(_to_ordered(a))
    B, lb, kb = post(_to_ordered(b))
    n, m = len(A), len(B)
    td = [[0] * m for _ in range(n)]
    for i in ka:
        for j in kb:
            li, lj = la[i], lb[j]
            fd = [[0] * (j - lj + 2) for _ in range(i - li + 2)]
            for x in range(1, i - li + 2):
                fd[x][0] = fd[x - 1][0] + 1
            for y in range(1, j - lj + 2):
                fd[0][y] = fd[0][y - 1] + 1
            for x in range(1, i - li + 2):
                for y in range(1, j - lj + 2):
                    if la[li + x - 1] == li and lb[lj + y - 1] == lj:
                        cost = 0 if A[li + x - 1] == B[lj + y - 1] else 1
                        fd[x][y] = min(fd[x - 1][y] + 1, fd[x][y - 1] + 1, fd[x - 1][y - 1] + cost)
                        td[li + x - 1][lj + y - 1] = fd[x][y]
                    else:
                        p, q = la[li + x - 1] - li, lb[lj + y - 1] - lj
                        fd[x][y] = min(fd[x - 1][y] + 1, fd[x][y - 1] + 1, fd[p][q] + td[li + x - 1][lj + y - 1])
    return td[n - 1][m - 1]


@dataclass
class Aggregate:
    n: int = 0
    c: Counter = field(default_factory=Counter)

    def add(self, d: dict):
        self.n += 1
        for k, v in d.items():
            self.c[k] += int(v) if isinstance(v, bool) else v

    def report(self) -> dict:
        c, n = self.c, max(self.n, 1)
        out = {"n_expressions": self.n,
               "expression_rate": c["exact"] / n,
               "structure_rate": c["structure"] / n,
               "le1_error_rate": c["le1"] / n, "le2_error_rate": c["le2"] / n,
               "symlg_symbol": prf(c["node_tp"], c["node_pred"], c["node_gt"]),
               "symlg_relation": prf(c["rel_tp"], c["rel_pred"], c["rel_gt"]),
               "mean_tree_edit_distance": c["ted"] / n,
               "mean_path_graph_edit": c["path_graph_edit"] / n}
        if c["seg_gt"]:
            out["segmentation"] = prf(c["seg_tp"], c["seg_pred"], c["seg_gt"])
            out["classification_acc_given_seg"] = c["cls_ok"] / max(c["seg_tp"], 1)
            out["symbol_seg+class"] = prf(c["cls_ok"], c["seg_pred"], c["seg_gt"])
            out["stroke_relation"] = prf(c["srel_tp"], c["srel_pred"], c["srel_gt"])
        return out
