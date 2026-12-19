"""Candidate (hyper)graph data structures shared by segmenter and parser."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class SymHyp:
    """A symbol hypothesis = terminal candidate node."""
    sid: int
    strokes: tuple                 # source support (stroke indices) – evidence id
    label: str
    logp: float                    # log posterior of the label given the group
    bbox: tuple
    alts: tuple = ()               # ((label, logp), ...) top-k alternatives
    seg_score: float = 0.0

    @property
    def support(self) -> frozenset:
        return frozenset(self.strokes)


@dataclass
class ParseNode:
    """A parse hypothesis for a set of symbols (hyperedge head).

    memo key = (covered support, nonterminal type, head interface); geometry
    id alone is never used to merge states."""
    kind: str                      # nonterminal: "Row"
    support: frozenset
    head: int
    roles: dict                    # sid -> role w.r.t. head
    children: dict                 # role -> ParseNode
    score: float
    role_logp: dict = field(default_factory=dict)

    def key(self):
        return (self.support, self.kind)
