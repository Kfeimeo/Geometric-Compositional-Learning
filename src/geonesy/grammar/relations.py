"""Explicit spatial-relation model (Phase 3).

For a baseline head symbol h and another symbol s the *role* of s w.r.t. h is
one of Right / Sup / Sub / Above / Below / Inside.  The model is a
class-conditional Gaussian over the signed layout-predicate residual vector
(predicates.layout.layout_residuals), conditioned on the terminal TYPE of the
head (and of the child when enough data exists), with relation priors
P(role | head type).  Parameters: means, covariances, priors – all estimated
in closed form (ML with shrinkage).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

from ..predicates.layout import RES_NAMES, layout_residuals

ROLES = ("Right", "Sup", "Sub", "Above", "Below", "Inside")

_T = {
    "bar": ["-"], "root": ["\\sqrt"], "bigop": ["\\sum", "\\lim"], "int": ["\\int"],
    "open": ["(", "[", "\\{"], "close": [")", "]", "\\}"],
    "small": [".", ",", "COMMA", "\\prime", "\\ldots"],
    "desc": list("gjpqy") + ["\\beta", "\\gamma", "\\mu", "\\phi"],
    "asc": list("0123456789ABCDEFGHILMNPRSTVXYbdfhiklt!") + ["\\lambda", "\\Delta", "\\theta", "\\forall", "\\exists"],
    "func": ["\\sin", "\\cos", "\\tan", "\\log"],
}
TYPE_OF = {lab: t for t, labs in _T.items() for lab in labs}


def sym_type(label: str) -> str:
    return TYPE_OF.get(label, "mid")


@dataclass
class RelationModel:
    """Back-off hierarchy of Gaussian keys (most specific first):
    (role, parent label, child label) > (role, parent label, child type) >
    (role, parent type, child label) > (role, parent type, child type) >
    (role, parent type) > (role).  A key is used when it has >= min_count
    samples; its covariance is shrunk towards its coarser ancestor."""
    shrink: float = 0.3
    min_count: int = 30
    prior_m: float = 5.0
    table: dict = field(default_factory=dict)     # key -> (mean, precision, logdet, cov)
    prior_counts: dict = field(default_factory=dict)
    counts: dict = field(default_factory=dict)

    @staticmethod
    def _keys(role, pl, cl):
        pt, ct = sym_type(pl), sym_type(cl)
        return [(role, "L:" + pl, "L:" + cl), (role, "L:" + pl, "T:" + ct), (role, "T:" + pt, "L:" + cl),
                (role, "T:" + pt, "T:" + ct), (role, "T:" + pt), (role,)]

    def fit(self, samples):
        """samples: iterable of (role, parent_label, child_label, residual_vec)."""
        by = defaultdict(list)
        pri = defaultdict(Counter)
        for role, pl, cl, r in samples:
            for k in self._keys(role, pl, cl):
                by[k].append(r)
            pt, ct = sym_type(pl), sym_type(cl)
            pri[("L:" + pl, "T:" + ct)][role] += 1
            pri[("T:" + pt, "T:" + ct)][role] += 1
            pri[("T:" + pt,)][role] += 1
            pri[()][role] += 1
        d = len(RES_NAMES)
        allr = np.array([r for k, v in by.items() if len(k) == 1 for r in v])
        glob = np.cov(allr.T) + 1e-3 * np.eye(d)
        self.table, self.counts = {}, {}
        for key in sorted(by, key=lambda k: (len(k), sum(x.startswith("L:") for x in k[1:]))):
            R = np.array(by[key])
            self.counts[key] = len(R)
            if len(key) > 1 and len(R) < self.min_count:
                continue
            mu = R.mean(0)
            S = np.cov(R.T) if len(R) > d + 2 else glob
            base = glob
            for anc in (key[:1] + ("T:" + sym_type(key[1][2:]),) if len(key) >= 2 and key[1].startswith("L:") else None,
                        key[:-1], key[:1]):
                if anc is not None and anc in self.table and anc != key:
                    base = self.table[anc][3]
                    break
            lam = max(self.shrink, min(1.0, 3.0 * d / len(R)))
            S = (1 - lam) * S + lam * base + 1e-4 * np.eye(d)
            self.table[key] = (mu, np.linalg.inv(S), float(np.linalg.slogdet(S)[1]), S)
        self.prior_counts = {k: dict(v) for k, v in pri.items()}
        return self

    def log_prior(self, pl, cl) -> dict:
        pt, ct = sym_type(pl), sym_type(cl)
        p = {r: 1.0 / len(ROLES) for r in ROLES}
        for key in ((), ("T:" + pt,), ("T:" + pt, "T:" + ct), ("L:" + pl, "T:" + ct)):
            c = self.prior_counts.get(key)
            if not c:
                continue
            tot = sum(c.values())
            p = {r: (c.get(r, 0) + self.prior_m * p[r]) / (tot + self.prior_m) for r in ROLES}
        return {r: float(np.log(max(v, 1e-9))) for r, v in p.items()}

    def _lookup(self, role, pl, cl):
        for key in self._keys(role, pl, cl):
            if key in self.table:
                return self.table[key], key
        return None, None

    def log_likelihood(self, role, plabel, clabel, res):
        ent, key = self._lookup(role, plabel, clabel)
        if ent is None:
            return -1e9, None
        mu, P, logdet, _ = ent
        d = res - mu
        return float(-0.5 * (d @ P @ d) - 0.5 * logdet), key

    def log_posterior(self, plabel, clabel, pbox, cbox, allowed=ROLES) -> dict:
        res = layout_residuals(pbox, cbox)
        pri = self.log_prior(plabel, clabel)
        raw = {r: self.log_likelihood(r, plabel, clabel, res)[0] + pri[r] for r in allowed}
        m = max(raw.values())
        z = m + np.log(sum(np.exp(v - m) for v in raw.values()))
        return {r: v - z for r, v in raw.items()}

    def explain(self, role, plabel, clabel, pbox, cbox) -> dict:
        """Per-residual contribution (diagonal approximation) to the role score."""
        res = layout_residuals(pbox, cbox)
        ent, key = self._lookup(role, plabel, clabel)
        mu, P, logdet, S = ent
        z = (res - mu) / np.sqrt(np.diag(S))
        return {"role": role, "model_key": key, "residuals": dict(zip(RES_NAMES, res.round(3).tolist())),
                "z_scores": dict(zip(RES_NAMES, z.round(2).tolist())), "log_prior": self.log_prior(plabel, clabel)[role]}


def role_samples(tree_edges, labels, boxes):
    """Training samples from one annotated expression.

    For every node h and every non-Right child subtree: all members of the
    subtree get that role w.r.t. h; the Right child itself gets role Right."""
    kids = defaultdict(list)
    for p, c, r in tree_edges:
        kids[p].append((c, r))

    def members(n, right=True):
        out, stack = [], [n]
        while stack:
            x = stack.pop()
            out.append(x)
            stack.extend(c for c, _ in kids.get(x, ()))
        return out

    for h in labels:
        if h not in boxes:
            continue
        for c, r in kids.get(h, ()):
            if r not in ROLES or c not in boxes:
                continue
            if r == "Right":
                yield (r, labels[h], labels[c], layout_residuals(boxes[h], boxes[c]))
            else:
                for mnode in members(c):
                    if mnode in boxes:
                        yield (r, labels[h], labels[mnode], layout_residuals(boxes[h], boxes[mnode]))
