"""GeoComp v0.2 recogniser: latent segmentation + joint inference on top of the v0.1 components.

Energy of an interpretation (T = segmentation/supports, Z = labels + layout tree), all terms logged:
  E = - [ sum_S ( log P(symbol|S)                       (E_symbol: junk-vs-symbol evidence)
               + w_pair * pair merge/split evidence     (E_pair)
               - lambda_t * log(1+gap(S))               (E_time: soft temporal cost)
               - lambda_size * (|S|-1) )                (E_complexity)
        + unexplained * #unexplained strokes            (E_unexplained)
        + w_cls * sum log P(label|S)                    (E_label)
        + w_rel * sum log P(role|layout)                (E_relation)
        + w_rec * template reconstruction score ]       (E_reconstruction, optional)
With feat="v01", time-contiguous candidates (max 4), top_k=3 and no joint options this class reproduces
the v0.1 recogniser exactly (tested).
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field

import numpy as np

from ..grammar.hypergraph import SymHyp
from ..grammar.parser import Parser, ParserConfig, check_tree
from ..grammar.rules import lnode_to_slt, to_latex
from ..recognition.features import symbol_features
from ..recognition.pipeline import Recognition
from ..recognition.segment import pair_logps
from ..recognition.summary import ExprSummary, group_bbox
from ..recognition.symbols import JUNK
from . import features2 as F2
from .latent import CandConfig, SearchConfig, generate_candidates, kbest_covers, time_gap

_FEAT = {}


def feature_fn(spec: str):
    """'v01' | 'v01[i,j,...]' (column subset of the 110 dims) | 'inv:BLOCKS' with BLOCKS in I,T,R,D."""
    if spec in _FEAT:
        return _FEAT[spec]
    if spec == "v01":
        fn = symbol_features
    elif spec.startswith("v01["):
        cols = np.array([int(x) for x in spec[4:-1].split(",")])
        fn = lambda es, idx: symbol_features(es, idx)[cols]
    else:
        blocks = spec.split(":")[1]
        cols = F2.columns(blocks)
        fn = lambda es, idx: F2.features_all(es, idx, blocks)[cols]
    _FEAT[spec] = fn
    return fn


def feature_names(spec: str) -> list:
    from ..recognition.features import FEATURE_NAMES
    if spec == "v01":
        return list(FEATURE_NAMES)
    if spec.startswith("v01["):
        return [FEATURE_NAMES[int(x)] for x in spec[4:-1].split(",")]
    return [F2.ALL_NAMES[i] for i in F2.columns(spec.split(":")[1])]


@dataclass
class SystemV2:
    clf: object
    rel: object
    pair_clf: object = None
    lm: object = None
    feat: str = "v01"
    cand: CandConfig = field(default_factory=lambda: CandConfig(mode="time", max_strokes=4))
    search: SearchConfig = field(default_factory=SearchConfig)
    parse_cfg: ParserConfig = field(default_factory=ParserConfig)
    bias: tuple = (0.0, 0.0, 0.0, 0.0)
    w_pair: float = 0.5
    w_cls: float = 1.0
    w_rel: float = 1.0
    w_lm: float = 2.0
    alt_k: int = 5
    forced_moves: int = 0            # joint MVP: re-search with each of the M best unused candidates forced
    inverse: tuple = ()              # names of unapply operators used for feedback ("equal", "frac")
    inverse_margin: float = 0.0
    marginal_T: float = 0.0          # >0: tempered log-sum-exp over canonical classes instead of max
    w_rec: float = 0.0
    templates: object = None         # class raster templates for the reconstruction energy
    canon: str = ""                  # stroke-level canonicalisation applied before recognition, e.g. "corner45+join"
    name: str = "v2"
    meta: dict = field(default_factory=dict)

    @property
    def feat_fn(self):
        return feature_fn(self.feat)

    # ------------------------------------------------------------------ candidates
    def score_candidates(self, es: ExprSummary, extra: list = ()):
        cands, cstats = generate_candidates(es, self.cand)
        have = set(cands)
        cands = cands + [tuple(c) for c in extra if tuple(c) not in have]
        n = len(es.strokes)
        if not cands:
            return {"cands": [], "stats": cstats, "n": n}
        fn = self.feat_fn
        lp = self.clf.log_posterior(np.array([fn(es, g) for g in cands]))
        j = self.clf.classes.index(JUNK)
        log_sym = np.log1p(-np.minimum(np.exp(lp[:, j]), 1 - 1e-12))
        lp_cls = lp.copy()
        lp_cls[:, j] = -np.inf
        lp_cls -= log_sym[:, None]
        lm, ls = pair_logps(es, self.pair_clf)
        sc = np.zeros(len(cands))
        terms = []
        for c, g in enumerate(cands):
            gs = set(g)
            pair = self.w_pair * sum((lm[k] if k + 1 in gs else (ls[k] if k + 1 < n else 0.0)) for k in g)
            bias = self.bias[len(g) - 1] if len(g) <= len(self.bias) else 0.0
            et = self.search.lambda_t * np.log1p(time_gap(g))
            ec = self.search.lambda_size * (len(g) - 1)
            sc[c] = log_sym[c] + bias + pair - et - ec
            terms.append({"E_symbol": -float(log_sym[c]), "E_pair": -float(pair), "E_time": float(et),
                          "E_complexity": float(ec - bias)})
        ue = np.array([self.w_pair * (ls[k] if k + 1 < n else 0.0) for k in range(n)])
        return {"cands": cands, "index": {g: c for c, g in enumerate(cands)}, "log_sym": log_sym, "lp_cls": lp_cls,
                "scores": sc, "ue": ue, "terms": terms, "stats": cstats, "n": n}

    def _hyp(self, es, pool, c, label=None):
        order = np.argsort(-pool["lp_cls"][c])[: self.alt_k]
        alts = tuple((self.clf.classes[k], float(pool["lp_cls"][c, k])) for k in order)
        if label is not None and label in self.clf.classes:
            lpl = float(pool["lp_cls"][c, self.clf.classes.index(label)])
            alts = ((label, lpl),) + tuple(a for a in alts if a[0] != label)
        return SymHyp(0, pool["cands"][c], alts[0][0], alts[0][1], group_bbox(es, pool["cands"][c]), alts,
                      float(pool["log_sym"][c]))

    def segmentations(self, es, pool, forced=(), forbidden=None, labels=None, top_k=None):
        if not pool["cands"]:
            return [], {}
        cfg = self.search if top_k is None else SearchConfig(**{**self.search.__dict__, "top_k": top_k})
        covers, st = kbest_covers(pool["n"], [s is not None for s in es.strokes], pool["cands"], pool["scores"], cfg,
                                  pool["ue"], forced, forbidden)
        out = []
        for score, used, un in covers:
            syms = [self._hyp(es, pool, c, (labels or {}).get(c)) for c in sorted(used, key=lambda c: pool["cands"][c])]
            for k, s in enumerate(syms):
                s.sid = k
            out.append((score, syms, un))
        return out, st

    # ------------------------------------------------------------------ joint inference
    def _parse(self, seg):
        seg_score, syms, unexpl = seg
        if not syms:
            return []
        parser = Parser(self.rel, self.parse_cfg)
        out = []
        for node in parser.parse(syms):
            cls = sum(s.logp for s in syms)
            rec = self._recon(syms) if self.w_rec else 0.0
            total = seg_score + self.w_cls * cls + self.w_rel * node.score + self.w_rec * rec
            out.append({"total": total, "node": node, "parser": parser, "syms": syms, "unexpl": unexpl,
                        "seg": seg_score, "cls": cls, "rel": node.score, "rec": rec})
        return out

    def _recon(self, syms):
        return self.templates.score_symbols(self._cur, syms) if self.templates is not None else 0.0

    @staticmethod
    def canonical_key(c):
        """Canonical equivalence class of a derivation = its normalised symLG sets."""
        from ..data.symlg import SymLG
        tree = c["parser"].to_lnode(c["node"])
        pn, pr = SymLG(labels=tree.labels(), edges=list(tree.edges())).as_sets()
        return frozenset(pn), frozenset(pr)

    @staticmethod
    def derivation_key(c):
        from ..grammar.parser import tree_signature
        return (frozenset((s.strokes, s.label) for s in c["syms"]), tree_signature(c["node"]))

    def _select(self, cands):
        if self.marginal_T <= 0 or len(cands) < 2:
            return max(cands, key=lambda c: c["total"]), {}
        T = self.marginal_T
        classes, seen = {}, set()
        for c in cands:
            dk = self.derivation_key(c)
            if dk in seen:                     # identical derivations must not be counted twice
                continue
            seen.add(dk)
            classes.setdefault(self.canonical_key(c), []).append(c)
        def lse(v):
            v = np.array(v) / T
            return T * (v.max() + np.log(np.exp(v - v.max()).sum()))
        best = max(classes.values(), key=lambda m: lse([c["total"] for c in m]))
        return max(best, key=lambda c: c["total"]), {"n_classes": len(classes), "n_derivations": len(seen),
                                                     "class_size": len(best)}

    def recognize_summary(self, es: ExprSummary, oracle_symbols: list | None = None, trace: bool = False) -> Recognition:
        stats = {}
        if self.canon and oracle_symbols is None:      # recognise the geometry-defined pieces, not the writer's strokes
            from .canon import canonical
            cv = canonical(es, self.canon)
            es = cv.es
            stats["canon_members"] = cv.members
            stats["canon_info"] = dict(cv.info)
        self._cur = es
        fixed_labels = oracle_symbols is not None and all(len(s.alts) <= 1 for s in oracle_symbols)
        pool = None
        if oracle_symbols is not None:
            segs = [(0.0, oracle_symbols, [])]
        else:
            pool = self.score_candidates(es)
            segs, st = self.segmentations(es, pool)
            stats.update(n_candidates=len(pool["cands"]), cand_stats=pool["stats"], search=st)
        cands = [c for seg in segs for c in self._parse(seg)]
        if not cands:
            return Recognition(None, [], -np.inf, list(range(len(es.strokes))), ["<no parse>"], [], stats)
        best, mst = self._select(cands)
        stats.update(mst)
        if pool is not None and self.forced_moves:
            best = self._forced_moves(es, pool, best, cands, stats)
        if pool is not None and self.inverse:
            from .inverse import feedback
            best = feedback(self, es, pool, best, stats)
        syms, parser, node = best["syms"], best["parser"], best["node"]
        total, relabelled = best["total"], 0
        if self.lm is not None and self.w_lm > 0 and not fixed_labels:
            new = self.lm.relabel(parser.to_lnode(node), {s.sid: s.alts for s in syms}, self.w_cls, self.w_lm)
            changed = [s for s in syms if new[s.sid] != s.label]
            if changed:
                relabelled = len(changed)
                for s in syms:
                    s.logp = dict(s.alts)[new[s.sid]]
                    s.label = new[s.sid]
                parser = Parser(self.rel, self.parse_cfg)
                node = parser.parse(syms)[0]
                total = best["seg"] + self.w_cls * sum(s.logp for s in syms) + self.w_rel * node.score
        assert check_tree(node), "parser reused or dropped a symbol"
        tree = parser.to_lnode(node)
        deriv = [f"total={total:.2f} = seg {best['seg']:.2f} + {self.w_cls}*cls {sum(s.logp for s in syms):.2f} + "
                 f"{self.w_rel}*rel {node.score:.2f} + {self.w_rec}*rec {best['rec']:.2f}; unexplained={best['unexpl']}"]
        deriv += parser.derivation(node)
        cands.sort(key=lambda c: -c["total"])
        topk = [(float(c["total"]), to_latex(lnode_to_slt(c["parser"].to_lnode(c["node"])))) for c in cands[:5]]
        stats.update(n_seg=len(segs), n_cands=len(cands), relabelled=relabelled,
                     energy={"seg": best["seg"], "cls": best["cls"], "rel": best["rel"], "rec": best["rec"]})
        if trace:
            stats["all"] = cands
            stats["pool"] = pool
        return Recognition(tree, syms, float(total), best["unexpl"], deriv, topk, stats)

    def _forced_moves(self, es, pool, best, cands, stats):
        """Joint-parsing MVP: structure-aware local search.  The M best-scoring candidate supports that the
        current interpretation does not use are forced one at a time; the cover is re-optimised around
        each and re-parsed; the move is accepted when the TOTAL energy (incl. layout) improves."""
        tried, accepted = 0, 0
        for _ in range(2):
            used = {s.strokes for s in best["syms"]}
            order = [c for c in np.argsort(-pool["scores"]) if pool["cands"][c] not in used][: self.forced_moves]
            improved = False
            for c in order:
                segs, _ = self.segmentations(es, pool, forced=[int(c)], top_k=1)
                tried += 1
                for seg in segs:
                    for alt in self._parse(seg):
                        cands.append(alt)
                        if alt["total"] > best["total"] + 1e-9:
                            best, improved = alt, True
                            accepted += 1
            if not improved:
                break
        stats["forced_moves"] = {"tried": tried, "accepted": accepted}
        return best

    def save(self, path):
        with open(path, "wb") as fh:
            pickle.dump(self, fh)


def from_v01(rec, **kw) -> SystemV2:
    """A SystemV2 carrying the v0.1 models and tuned weights (the control configuration)."""
    d = dict(clf=rec.clf, rel=rec.rel, pair_clf=rec.pair_clf, lm=rec.lm, feat="v01",
             cand=CandConfig(mode="time", max_strokes=4, gap=rec.seg_cfg.gap),
             search=SearchConfig(top_k=rec.seg_cfg.top_k, unexplained=rec.seg_cfg.unexplained),
             parse_cfg=rec.parse_cfg, bias=tuple(rec.seg_cfg.bias), w_pair=rec.seg_cfg.w_pair, w_cls=rec.w_cls,
             w_rel=rec.w_rel, w_lm=rec.w_lm, alt_k=rec.seg_cfg.alt_k)
    d.update(kw)
    return SystemV2(**d)
