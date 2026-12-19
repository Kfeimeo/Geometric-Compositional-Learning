"""Groups keep member identity, geometry extent and (optional) relations.

OrderedGroup   – sequence semantics; order is significant.
UnorderedGroup – set semantics; duplicates (same canonical key) collapse.
MultisetGroup  – bag semantics; order irrelevant, multiplicity kept
                 (e.g. the same geometry drawn twice = two pieces of evidence).
Groups are *not* Curves; they have bounds() and canonical_key() only.
"""
from __future__ import annotations

from typing import Any, Sequence


def _bounds_union(members):
    bs = [m.bounds() for m in members]
    return (min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs))


class _Group:
    kind = "Group"

    def __init__(self, members: Sequence[Any], relations: Sequence[tuple] = ()):
        self.members = tuple(members)
        self.relations = tuple(relations)

    def bounds(self):
        return _bounds_union(self.members)

    def __len__(self):
        return len(self.members)

    def __iter__(self):
        return iter(self.members)

    def construction_record(self) -> tuple:
        """Everything needed to invert the grouping (Type-A exact inverse)."""
        return (self.kind, self.members, self.relations)


class OrderedGroup(_Group):
    kind = "OrderedGroup"

    def canonical_key(self):
        return (self.kind, tuple(m.canonical_key() for m in self.members))


class MultisetGroup(_Group):
    kind = "MultisetGroup"

    def canonical_key(self):
        return (self.kind, tuple(sorted((m.canonical_key() for m in self.members), key=repr)))


class UnorderedGroup(_Group):
    kind = "UnorderedGroup"

    def __init__(self, members, relations=()):
        seen, uniq = set(), []
        for m in members:
            k = repr(m.canonical_key())
            if k not in seen:
                seen.add(k)
                uniq.append(m)
        super().__init__(uniq, relations)

    def canonical_key(self):
        return (self.kind, tuple(sorted((m.canonical_key() for m in self.members), key=repr)))
