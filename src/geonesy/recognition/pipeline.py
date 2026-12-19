"""End-to-end online recogniser:  InkInput -> primitives -> symbols -> layout.

The ONLY accepted input type is ``InkInput`` (strokes).  Passing anything
carrying ground truth raises ``LeakageError``.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field

import numpy as np

from ..data.inkml import InkInput
from ..data.symlg import write_symlg
from ..geometry.fitting import FitConfig
from ..grammar.parser import Parser, ParserConfig, check_tree
from ..grammar.relations import RelationModel
from ..grammar.rules import LNode, lnode_to_slt, to_latex
from .segment import SegmenterConfig, segment
from .summary import ExprSummary, summarise
from .symbols import GaussianMixtureClassifier


class LeakageError(TypeError):
    pass


@dataclass
class Recognition:
    tree: LNode | None
    symbols: list
    score: float
    unexplained: list
    derivation: list
    topk: list = field(default_factory=list)          # [(score, latex)]
    stats: dict = field(default_factory=dict)

    @property
    def slt(self):
        return lnode_to_slt(self.tree)

    @property
    def latex(self) -> str:
        return to_latex(self.slt)

    def edges(self):
        return list(self.tree.edges()) if self.tree else []

    def labels(self):
        return {k: ("COMMA" if v == "," else v) for k, v in self.tree.labels().items()} if self.tree else {}

    def symlg(self, uid="") -> str:
        return write_symlg(self.labels(), self.edges(), uid)


@dataclass
class Recognizer:
    clf: GaussianMixtureClassifier
    rel: RelationModel
    fit_cfg: FitConfig = field(default_factory=FitConfig)
    seg_cfg: SegmenterConfig = field(default_factory=SegmenterConfig)
    parse_cfg: ParserConfig = field(default_factory=ParserConfig)
    w_cls: float = 1.0
    w_rel: float = 1.0
    w_lm: float = 1.0
    pair_clf: object = None        # stroke-pair merge/split model (optional)
    lm: object = None              # LabelBigram (optional)
    meta: dict = field(default_factory=dict)

    def recognize(self, ink: InkInput, summary: ExprSummary | None = None) -> Recognition:
        if type(ink) is not InkInput:
            raise LeakageError(f"recognize() accepts InkInput only, got {type(ink).__name__}")
        es = summary if summary is not None else summarise(ink, self.fit_cfg)
        return self.recognize_summary(es)

    def recognize_summary(self, es: ExprSummary, oracle_symbols: list | None = None) -> Recognition:
        """``oracle_symbols`` (list[SymHyp]) is for diagnostic experiments with
        ground-truth segmentation ONLY; never used by ``recognize``."""
        fixed_labels = oracle_symbols is not None and all(len(s.alts) <= 1 for s in oracle_symbols)
        if oracle_symbols is not None:
            segs = [(0.0, oracle_symbols, [])]
        else:
            segs = segment(es, self.clf, self.seg_cfg, self.pair_clf)
        cands = []
        for seg_score, syms, unexpl in segs:
            if not syms:
                continue
            parser = Parser(self.rel, self.parse_cfg)
            for node in parser.parse(syms):
                total = seg_score + self.w_cls * sum(s.logp for s in syms) + self.w_rel * node.score
                cands.append((total, node, parser, syms, unexpl, seg_score))
        if not cands:
            return Recognition(None, [], -np.inf, list(range(len(es.strokes))), ["<no parse>"])
        cands.sort(key=lambda c: -c[0])
        total, node, parser, syms, unexpl, seg_score = cands[0]
        relabelled = 0
        if self.lm is not None and self.w_lm > 0 and not fixed_labels:
            # tree max-product over label alternatives, then ONE structural re-parse
            new = self.lm.relabel(parser.to_lnode(node), {s.sid: s.alts for s in syms}, self.w_cls, self.w_lm)
            changed = [s for s in syms if new[s.sid] != s.label]
            if changed:
                relabelled = len(changed)
                for s in syms:
                    s.logp = dict(s.alts)[new[s.sid]]
                    s.label = new[s.sid]
                parser = Parser(self.rel, self.parse_cfg)
                node = parser.parse(syms)[0]
                total = seg_score + self.w_cls * sum(s.logp for s in syms) + self.w_rel * node.score
        assert check_tree(node), "parser reused or dropped a symbol"
        tree = parser.to_lnode(node)
        deriv = [f"total={total:.2f} = seg {seg_score:.2f} + {self.w_cls}*cls {sum(s.logp for s in syms):.2f} "
                 f"+ {self.w_rel}*rel {node.score:.2f}; unexplained strokes={unexpl}"] + parser.derivation(node)
        topk = []
        for t, n, p, sy, _, _ in cands[:5]:
            topk.append((float(t), to_latex(lnode_to_slt(p.to_lnode(n)))))
        return Recognition(tree, syms, float(total), unexpl, deriv, topk,
                           {"n_seg": len(segs), "n_cands": len(cands), "expansions": parser.expansions,
                            "relabelled": relabelled})

    def save(self, path):
        with open(path, "wb") as fh:
            pickle.dump(self, fh)

    @staticmethod
    def load(path) -> "Recognizer":
        with open(path, "rb") as fh:
            return pickle.load(fh)
