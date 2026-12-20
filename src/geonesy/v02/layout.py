"""Experiment L – generic layout operators.

``LayoutObject`` is the uniform interface every layout operator (Sup, Sub, Frac/Above/Below, Root/Inside,
Seq/Right) reads: bounds, baseline, reference height and anchors.  Relation models:
  L0  v0.1 RelationModel            – label-pair specific Gaussians with hard back-off (count >= min_count)
  L1  GenericGeometryModel          – one Gaussian per role on generic anchor residuals, no symbol identity
  L2  TypeCorrectedModel            – same, but baseline / reference height are corrected by the coarse
                                      symbol type (ascender / descender / mid / bar / ...); role prior | type
  L3  HierarchicalBackoffModel      – soft interpolation over all back-off levels (weights n/(n+m)),
                                      so an unseen pair is scored by its type-level and global ancestors
All are drop-in replacements of ``RelationModel`` for the parser.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

from ..grammar.relations import ROLES, RelationModel, sym_type
from ..predicates.layout import layout_residuals

# (baseline position, x-height top position) as fractions of the bbox height, measured from the top
_TYPE_GEOM = {"asc": (1.0, 0.40), "desc": (0.62, 0.0), "mid": (1.0, 0.0), "bar": (0.5, 0.5), "small": (1.0, 0.0),
              "open": (0.80, 0.25), "close": (0.80, 0.25), "root": (0.85, 0.25), "bigop": (0.75, 0.25),
              "int": (0.75, 0.25), "func": (1.0, 0.30)}
GEN_NAMES = ("gap_x", "baseline_dy", "xtop_dy", "sup_anchor_dy", "sub_anchor_dy", "log_ref_height", "center_dx", "overlap_x")


@dataclass
class LayoutObject:
    bbox: tuple
    type: str | None = None          # None -> purely geometric defaults

    def bounds(self):
        return self.bbox

    def _fr(self):
        return _TYPE_GEOM.get(self.type, (1.0, 0.0)) if self.type else (1.0, 0.0)

    def height(self):
        return max(self.bbox[3] - self.bbox[1], 0.05)

    def baseline(self) -> float:
        return self.bbox[1] + self._fr()[0] * self.height()

    def xtop(self) -> float:
        return self.bbox[1] + self._fr()[1] * self.height()

    def reference_height(self) -> float:
        """x-height proxy: distance x-top .. baseline (floor keeps flat symbols stable)."""
        b = self.bbox
        return max(self.baseline() - self.xtop(), 0.5 * (b[2] - b[0]) if self.type in ("bar", None) and self.height() < 0.3 else 0.0, 0.3)

    def left_anchor(self):
        return (self.bbox[0], self.baseline())

    def right_anchor(self):
        return (self.bbox[2], self.baseline())

    def superscript_anchor(self):
        return (self.bbox[2], self.xtop())

    def subscript_anchor(self):
        return (self.bbox[2], self.baseline())


def generic_residuals(p: LayoutObject, c: LayoutObject) -> np.ndarray:
    H = p.reference_height()
    P, C = p.bbox, c.bbox
    wp, wc = max(P[2] - P[0], 0.05), max(C[2] - C[0], 0.05)
    cyc = (C[1] + C[3]) / 2
    return np.array([
        (C[0] - p.right_anchor()[0]) / H,
        (c.baseline() - p.baseline()) / H,
        (c.xtop() - p.xtop()) / H,
        (cyc - p.superscript_anchor()[1]) / H,
        (cyc - p.subscript_anchor()[1]) / H,
        np.log(c.reference_height() / H),
        ((C[0] + C[2]) - (P[0] + P[2])) / (2 * H),
        float(np.clip((min(P[2], C[2]) - max(P[0], C[0])) / min(wp, wc), -2, 1)),
    ])


@dataclass
class GenericGeometryModel(RelationModel):
    """L1 (use_type=False): one Gaussian per role over generic LayoutObject residuals, no symbol identity at all.
    L2 (use_type=True): typed anchors + one Gaussian per (role, parent type, child type), falling back to the role."""
    use_type: bool = False

    def _obj(self, label, box):
        return LayoutObject(tuple(box), sym_type(label) if self.use_type else None)

    def _res(self, pl, cl, pbox, cbox):
        return generic_residuals(self._obj(pl, pbox), self._obj(cl, cbox))

    def fit_boxes(self, samples):
        """samples: (role, parent label, child label, parent box, child box)."""
        by, pri = defaultdict(list), defaultdict(Counter)
        for role, pl, cl, pb, cb in samples:
            r_ = self._res(pl, cl, pb, cb)
            by[(role,)].append(r_)
            if self.use_type:                              # L2: generic anchors + one Gaussian per type pair
                by[(role, sym_type(pl), sym_type(cl))].append(r_)
            pri[sym_type(pl) if self.use_type else "*"][role] += 1
            pri["*"][role] += 1
        d = len(GEN_NAMES)
        self.table, self.counts = {}, {}
        for key, R in by.items():
            if len(key) > 1 and len(R) < 60:               # same support threshold as the v0.1 back-off
                continue
            R = np.array(R)
            S = np.cov(R.T) + 1e-3 * np.eye(d)
            self.table[key] = (R.mean(0), np.linalg.inv(S), float(np.linalg.slogdet(S)[1]), S)
            self.counts[key] = len(R)
        self.prior_counts = {k: dict(v) for k, v in pri.items()}
        return self

    def log_prior(self, pl, cl) -> dict:
        p = {r: 1.0 / len(ROLES) for r in ROLES}
        for key in ("*",) + ((sym_type(pl),) if self.use_type else ()):
            c = self.prior_counts.get(key)
            if c:
                tot = sum(c.values())
                p = {r: (c.get(r, 0) + self.prior_m * p[r]) / (tot + self.prior_m) for r in ROLES}
        return {r: float(np.log(max(v, 1e-9))) for r, v in p.items()}

    def log_posterior(self, plabel, clabel, pbox, cbox, allowed=ROLES) -> dict:
        res = self._res(plabel, clabel, pbox, cbox)
        pri = self.log_prior(plabel, clabel)
        raw = {}
        for r in allowed:
            ent = (self.table.get((r, sym_type(plabel), sym_type(clabel))) if self.use_type else None) or self.table.get((r,))
            if ent is None:
                raw[r] = -1e9
                continue
            mu, P, logdet, _ = ent
            dlt = res - mu
            raw[r] = float(-0.5 * (dlt @ P @ dlt) - 0.5 * logdet) + pri[r]
        m = max(raw.values())
        z = m + np.log(sum(np.exp(v - m) for v in raw.values()))
        return {r: v - z for r, v in raw.items()}


@dataclass
class HierarchicalBackoffModel(RelationModel):
    """L3: p(res | role, pair) = sum_levels w_l N(res; mu_l, S_l), w_l from stick-breaking n_l/(n_l+m) going
    from the most specific available level to the global one.  No level is ever used alone."""
    m: float = 40.0

    def log_likelihood(self, role, plabel, clabel, res):
        rem, acc, used = 1.0, [], None
        for key in self._keys(role, plabel, clabel):
            ent = self.table.get(key)
            if ent is None:
                continue
            n = self.counts.get(key, 0)
            w = rem if len(key) == 1 else rem * n / (n + self.m)
            rem -= w
            mu, P, logdet, _ = ent
            d = res - mu
            acc.append(np.log(max(w, 1e-300)) - 0.5 * (d @ P @ d) - 0.5 * logdet)
            used = used or key
        if not acc:
            return -1e9, None
        a = np.array(acc)
        return float(a.max() + np.log(np.exp(a - a.max()).sum())), used


def box_samples(tree_edges, labels, boxes):
    """Like grammar.relations.role_samples but yielding boxes (for the generic models)."""
    kids = defaultdict(list)
    for p, c, r in tree_edges:
        kids[p].append((c, r))
    for h in labels:
        if h not in boxes:
            continue
        for c, r in kids.get(h, ()):
            if r not in ROLES or c not in boxes:
                continue
            if r == "Right":
                yield (r, labels[h], labels[c], boxes[h], boxes[c])
            else:
                stack = [c]
                while stack:
                    x = stack.pop()
                    stack.extend(k for k, _ in kids.get(x, ()))
                    if x in boxes:
                        yield (r, labels[h], labels[x], boxes[h], boxes[x])


def fit_relation_models(samples: list) -> dict:
    """samples: box samples -> {'L0','L1','L2','L3'} fitted models (same data for all)."""
    res_samples = [(r, pl, cl, layout_residuals(pb, cb)) for r, pl, cl, pb, cb in samples]
    return {"L0": RelationModel(shrink=0.3, min_count=60).fit(res_samples),
            "L1": GenericGeometryModel(use_type=False).fit_boxes(samples),
            "L2": GenericGeometryModel(use_type=True).fit_boxes(samples),
            "L3": HierarchicalBackoffModel(shrink=0.3, min_count=8).fit(res_samples)}
