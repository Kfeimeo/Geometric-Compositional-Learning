"""Provenance: Object = (N(e), Provenance(e)),  Restore(N(e), Prov) = e.

A rewrite history is a list of local steps (rule, path, before, after).
Thanks to hash-consing each step stores two (shared) sub-DAG references, not
a copy of the whole expression.  Geometry identity (Expr.id) and evidence
identity (SourceSupport) are deliberately separate: two observations can
share one geometric expression but never share support.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .expression import Expr


@dataclass(frozen=True)
class Step:
    rule: str
    level: str
    path: tuple
    before: Expr
    after: Expr


@dataclass(frozen=True)
class SourceSupport:
    """Evidence: which raw observations an object explains."""
    sample_id: str
    stroke_id: int
    lo: int            # first raw point index (inclusive)
    hi: int            # last raw point index (inclusive)

    def key(self):
        return (self.sample_id, self.stroke_id, self.lo, self.hi)


@dataclass
class Provenance:
    steps: list = field(default_factory=list)
    support: tuple = ()                 # tuple[SourceSupport, ...]
    reversed_flag: bool = False         # orientation canonicalisation record
    rotation: int = 0                   # closed-curve start canonicalisation
    alternatives: list = field(default_factory=list)  # other derivations

    def restore(self, normal: Expr) -> Expr:
        """Replay the history backwards; verifies every step."""
        e = normal
        for st in reversed(self.steps):
            if e.at(st.path) is not st.after:
                raise ValueError(f"provenance mismatch at step {st.rule}")
            e = e.replace_at(st.path, st.before)
        return e

    def rules_used(self) -> list[str]:
        return [s.rule for s in self.steps]


@dataclass(frozen=True)
class Observed:
    """A geometric expression together with its own evidence."""
    expr: Expr
    prov: Provenance

    @property
    def geometry_id(self) -> str:
        return self.expr.id

    @property
    def evidence_id(self) -> tuple:
        return tuple(s.key() for s in self.prov.support)
