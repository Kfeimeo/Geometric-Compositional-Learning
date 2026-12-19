"""Symbol-level probabilistic grammar prior (stochastic layout grammar):

    P(child label | parent label, relation)   and   P(root label)

estimated by smoothed counts from training SymLG trees.  Used for exact
max-product re-labelling on the parsed relation tree (tree DP over each
symbol's top-k alternatives).  This is a discrete, inspectable table.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

from .rules import LNode


@dataclass
class LabelBigram:
    alpha: float = 0.5
    pair: dict = field(default_factory=dict)       # (plabel, rel) -> Counter(child)
    uni: dict = field(default_factory=dict)        # rel -> Counter(child)
    root: Counter = field(default_factory=Counter)
    vocab: int = 101

    def fit(self, graphs):
        pair, uni = defaultdict(Counter), defaultdict(Counter)
        labels = set()
        for g in graphs:
            for p, c, r in g.edges:
                if p in g.labels and c in g.labels:
                    pair[(g.labels[p], r)][g.labels[c]] += 1
                    uni[r][g.labels[c]] += 1
            for rt in g.roots():
                self.root[g.labels[rt]] += 1
            labels |= set(g.labels.values())
        self.pair, self.uni, self.vocab = dict(pair), dict(uni), max(len(labels), 1)
        return self

    def logp(self, pl, rel, cl) -> float:
        u = self.uni.get(rel, Counter())
        pu = (u.get(cl, 0) + self.alpha) / (sum(u.values()) + self.alpha * self.vocab)
        c = self.pair.get((pl, rel), Counter())
        m = 8.0                                         # back-off mass
        return float(np.log((c.get(cl, 0) + m * pu) / (sum(c.values()) + m)))

    def logp_root(self, lab) -> float:
        return float(np.log((self.root.get(lab, 0) + self.alpha) / (sum(self.root.values()) + self.alpha * self.vocab)))

    def relabel(self, tree: LNode, alts: dict, w_cls: float = 1.0, w_lm: float = 1.0) -> dict:
        """Max-product over the tree.  alts: sid -> ((label, logp), ...).
        Returns sid -> label."""
        norm = lambda l: "COMMA" if l == "," else l
        best = {}

        def up(n):
            cand = alts[n.sid]
            msgs = []
            for r, c in n.children.items():
                tab = up(c)                                   # {child_label: score}
                msgs.append((r, c, tab))
            out = {}
            for lab, lp in cand:
                s = w_cls * lp
                choice = {}
                for r, c, tab in msgs:
                    cl, v = max(((cl, v + w_lm * self.logp(norm(lab), r, norm(cl))) for cl, v in tab.items()),
                                key=lambda t: t[1])
                    s += v
                    choice[c.sid] = cl
                out[lab] = s
                best[(n.sid, lab)] = choice
            return out

        tab = up(tree)
        root_lab = max(tab, key=lambda l: tab[l] + w_lm * self.logp_root(norm(l)))
        res = {}

        def down(n, lab):
            res[n.sid] = lab
            for c in n.children.values():
                down(c, best[(n.sid, lab)][c.sid])
        down(tree, root_lab)
        return res
