"""A small e-graph with equality saturation (after egg, Willsey et al. 2021).

ENode  = (op, params, child e-class ids)        EClass = set of ENodes
Union-find + hash-consing + deferred ``rebuild`` restore the congruence
invariant (congruent nodes are merged).  Rewrites are functions
``rule(egraph, eclass_id, enode) -> iterable of terms``; a term is either an
e-class id (int) or a tuple (op, params, [terms]).  Each produced term is
added and unioned with the matched class; the union is logged with the rule
name (rewrite provenance).

Join / Union are binary here (n-ary Expr nodes are right-nested on insert) so
associativity is an explicit rule and saturation is meaningful.
Only PARAM-level rules are installed by default (sound for every context).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from ..core.expression import Expr, to_curve, from_curve
from . import rewrite as rw

f_ = float.fromhex
LEAVES = ("Dot", "Seg", "Arc", "Bez")


@dataclass
class Limits:
    max_iters: int = 12
    max_nodes: int = 20000
    max_seconds: float = 10.0
    max_memory_nodes: int = 200000   # hard cap on hashcons size (memory proxy)


@dataclass
class CostModel:
    alpha: float = 1.0   # per primitive
    beta: float = 0.1    # per parameter
    gamma: float = 0.5   # per operator
    delta: float = 0.01  # per description token

    def node_cost(self, op, params) -> float:
        if op in LEAVES or op == "Opaque":
            npar = {"Dot": 2, "Seg": 4, "Arc": 5, "Opaque": 6}.get(op, 0)
            if op == "Bez":
                npar = 2 * len(params[0])
            return self.alpha + self.beta * npar + self.delta
        npar = {"Slice": 2, "Xform": 4}.get(op, 0)
        return self.gamma + self.beta * npar + self.delta


class EGraph:
    def __init__(self):
        self.parent: list[int] = []
        self.classes: dict[int, set] = {}
        self.hashcons: dict[tuple, int] = {}
        self.pending: list[int] = []
        self.log: list[tuple] = []          # (rule, class_a, class_b)
        self.expr_memo: dict[str, int] = {}

    # -- union-find ---------------------------------------------------------
    def find(self, a: int) -> int:
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def canon(self, n: tuple) -> tuple:
        return (n[0], n[1], tuple(self.find(c) for c in n[2]))

    def add(self, op, params=(), children=()) -> int:
        n = self.canon((op, params, tuple(children)))
        hit = self.hashcons.get(n)
        if hit is not None:
            return self.find(hit)
        cid = len(self.parent)
        self.parent.append(cid)
        self.classes[cid] = {n}
        self.hashcons[n] = cid
        return cid

    def add_expr(self, e: Expr) -> int:
        hit = self.expr_memo.get(e.id)
        if hit is not None:
            return self.find(hit)
        kids = [self.add_expr(a) for a in e.args]
        if e.op in ("Join", "Union", "Inter") and len(kids) > 2:   # right-nest n-ary
            cid = kids[-1]
            for k in reversed(kids[:-1]):
                cid = self.add(e.op, (), (k, cid))
        elif e.op in ("Join", "Union", "Inter") and len(kids) == 1:
            cid = kids[0]
        else:
            cid = self.add(e.op, e.params, kids)
        self.expr_memo[e.id] = cid
        return cid

    def add_term(self, t) -> int:
        if isinstance(t, (int, np.integer)):
            return self.find(int(t))
        if isinstance(t, Expr):
            return self.add_expr(t)
        op, params, kids = t
        return self.add(op, params, [self.add_term(k) for k in kids])

    def union(self, a: int, b: int, reason: str = "") -> bool:
        a, b = self.find(a), self.find(b)
        if a == b:
            return False
        if len(self.classes[a]) < len(self.classes[b]):
            a, b = b, a
        self.parent[b] = a
        self.classes[a] |= self.classes.pop(b)
        self.pending.append(a)
        self.log.append((reason, a, b))
        return True

    def rebuild(self):
        """Restore congruence closure (re-canonicalise and merge duplicates)."""
        while self.pending:
            self.pending.clear()
            new_hash: dict[tuple, int] = {}
            merges = []
            for cid in list(self.classes):
                nodes = set()
                for n in self.classes[cid]:
                    cn = self.canon(n)
                    nodes.add(cn)
                    other = new_hash.get(cn)
                    if other is not None and self.find(other) != self.find(cid):
                        merges.append((other, cid))
                    new_hash[cn] = cid
                self.classes[cid] = nodes
            self.hashcons = new_hash
            for a, b in merges:
                self.union(a, b, "congruence")

    # -- statistics ----------------------------------------------------------
    @property
    def n_classes(self) -> int:
        return len(self.classes)

    @property
    def n_nodes(self) -> int:
        return sum(len(v) for v in self.classes.values())

    def equiv(self, a: Expr, b: Expr) -> bool:
        return self.find(self.add_expr(a)) == self.find(self.add_expr(b))

    # -- saturation ------------------------------------------------------------
    def saturate(self, rules=None, limits: Limits = Limits()) -> dict:
        rules = DEFAULT_RULES if rules is None else rules
        t0 = time.perf_counter()
        stop, it = "saturated", 0
        fired = {}
        for it in range(1, limits.max_iters + 1):
            additions = []
            over = None                                  # limits are enforced INSIDE an iteration as well
            for cid, nodes in list(self.classes.items()):
                for n in list(nodes):
                    for name, fn in rules:
                        for term in fn(self, cid, n) or ():
                            additions.append((name, cid, term))
                if time.perf_counter() - t0 > limits.max_seconds:
                    over = "time limit"
                    break
            changed = False
            for k, (name, cid, term) in enumerate(additions):
                before = len(self.parent)
                new = self.add_term(term)
                if self.union(cid, new, name) or len(self.parent) != before:
                    changed = True
                    fired[name] = fired.get(name, 0) + 1
                if len(self.hashcons) > limits.max_memory_nodes:
                    over = "memory limit"
                    break
                if k % 64 == 0 and time.perf_counter() - t0 > limits.max_seconds:
                    over = "time limit"
                    break
            self.rebuild()
            if over:
                stop = over
                break
            if not changed:
                break
            if self.n_nodes > limits.max_nodes:
                stop = "node limit"
                break
            if time.perf_counter() - t0 > limits.max_seconds:
                stop = "time limit"
                break
        else:
            stop = "iteration limit"
        return {"iterations": it, "stop": stop, "classes": self.n_classes, "nodes": self.n_nodes,
                "seconds": time.perf_counter() - t0, "fired": fired, "unions": len(self.log)}

    # -- extraction --------------------------------------------------------------
    def extract(self, root: int, cost: CostModel = CostModel()) -> tuple[Expr, float]:
        best: dict[int, tuple] = {}
        changed = True
        while changed:
            changed = False
            for cid, nodes in self.classes.items():
                for n in nodes:
                    kids = [self.find(c) for c in n[2]]
                    if any(k not in best for k in kids):
                        continue
                    c = cost.node_cost(n[0], n[1]) + sum(best[k][0] for k in kids)
                    if cid not in best or c < best[cid][0] - 1e-12:
                        best[cid] = (c, n)
                        changed = True

        def build(cid):
            c, n = best[self.find(cid)]
            return Expr(n[0], tuple(build(k) for k in n[2]), n[1])
        root = self.find(root)
        return build(root), best[root][0]


# ---- rules -----------------------------------------------------------------
def _nodes(eg, cid, op):
    return [n for n in eg.classes[eg.find(cid)] if n[0] == op]


def e_rev_rev(eg, cid, n):
    if n[0] == "Rev":
        for m in _nodes(eg, n[2][0], "Rev"):
            yield m[2][0]


def e_join_assoc(eg, cid, n):
    if n[0] == "Join":
        a, b = n[2]
        for m in _nodes(eg, a, "Join"):       # (x y) b -> x (y b)
            yield ("Join", (), [m[2][0], ("Join", (), [m[2][1], b])])
        for m in _nodes(eg, b, "Join"):       # a (y z) -> (a y) z
            yield ("Join", (), [("Join", (), [a, m[2][0]]), m[2][1]])


def e_rev_join(eg, cid, n):
    if n[0] == "Rev":
        for m in _nodes(eg, n[2][0], "Join"):
            yield ("Join", (), [("Rev", (), [m[2][1]]), ("Rev", (), [m[2][0]])])


def e_slice(eg, cid, n):
    if n[0] == "Slice":
        a, b = f_(n[1][0]), f_(n[1][1])
        if a == 0.0 and b == 1.0:
            yield n[2][0]
        for m in _nodes(eg, n[2][0], "Slice"):
            c, d = f_(m[1][0]), f_(m[1][1])
            yield ("Slice", (rw.fkey(c + (d - c) * a), rw.fkey(c + (d - c) * b)), [m[2][0]])


def e_xform(eg, cid, n):
    if n[0] == "Xform":
        T = rw.Similarity.from_key(n[1])
        if T.is_identity():
            yield n[2][0]
        for m in _nodes(eg, n[2][0], "Xform"):
            yield ("Xform", T.compose(rw.Similarity.from_key(m[1])).key(), [m[2][0]])
        for m in _nodes(eg, n[2][0], "Join"):
            yield ("Join", (), [("Xform", n[1], [m[2][0]]), ("Xform", n[1], [m[2][1]])])


def e_leaf_push(eg, cid, n):
    """Rev/Slice/Xform applied to a geometric leaf -> transformed leaf."""
    if n[0] in ("Rev", "Slice", "Xform"):
        for m in eg.classes[eg.find(n[2][0])]:
            if m[0] in LEAVES:
                leaf = Expr(m[0], (), m[1])
                e = Expr(n[0], (leaf,), n[1])
                for fn in (rw.r_rev_leaf, rw.r_slice_leaf, rw.r_xform_leaf):
                    out = fn(e)
                    if out is not None:
                        yield out


def e_merge(eg, cid, n):
    """Join(Seg,Seg) collinear / Join(Arc,Arc) cocircular -> one primitive;
    also sees through one level of right-nesting: Join(a, Join(b, c))."""
    if n[0] != "Join":
        return
    A = [m for m in eg.classes[eg.find(n[2][0])] if m[0] in ("Seg", "Arc")]
    if not A:
        return
    for m in eg.classes[eg.find(n[2][1])]:
        targets = []
        if m[0] in ("Seg", "Arc"):
            targets.append((m, None))
        elif m[0] == "Join":
            for q in eg.classes[eg.find(m[2][0])]:
                if q[0] in ("Seg", "Arc"):
                    targets.append((q, m[2][1]))
        for b, rest in targets:
            for a in A:
                if a[0] != b[0]:
                    continue
                ea, eb = Expr(a[0], (), a[1]), Expr(b[0], (), b[1])
                out = rw._seg_mergeable(ea, eb) if a[0] == "Seg" else rw._arc_mergeable(ea, eb)
                if out is not None:
                    yield out if rest is None else ("Join", (), [out, rest])


def e_degenerate(eg, cid, n):
    if n[0] in LEAVES:
        out = rw.r_degenerate(Expr(n[0], (), n[1]))
        if out is not None:
            yield out


def e_union(eg, cid, n):
    if n[0] in ("Union", "Inter"):
        a, b = n[2]
        if eg.find(a) == eg.find(b):
            yield a
        yield (n[0], (), [b, a])
        for m in _nodes(eg, a, n[0]):
            yield (n[0], (), [m[2][0], (n[0], (), [m[2][1], b])])


from ..core.backend import fkey as _fk
rw.fkey = _fk

DEFAULT_RULES = [("rev-rev", e_rev_rev), ("join-assoc", e_join_assoc), ("rev-join", e_rev_join),
                 ("slice", e_slice), ("xform", e_xform), ("leaf-push", e_leaf_push), ("merge", e_merge),
                 ("degenerate", e_degenerate), ("union-ACI", e_union)]


def simplify(e: Expr, limits: Limits = Limits(), cost: CostModel = CostModel()) -> tuple[Expr, dict]:
    eg = EGraph()
    root = eg.add_expr(e)
    stats = eg.saturate(limits=limits)
    best, c = eg.extract(root, cost)
    stats["cost"] = c
    return best, stats
