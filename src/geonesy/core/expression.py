"""Immutable, hash-consed symbolic expressions over geometric objects.

``Expr`` is the *syntax*; ``to_curve`` / ``to_object`` give the *semantics*
(a runtime geometry object).  Two structurally identical expressions are the
same Python object (hash-consing => shared DAG, O(1) equality, memoisation).

Identity of floats is exact (IEEE hex strings inside ``params``); symbolic
parameters are plain strings; tolerance clustering is a separate, explicitly
approximate operation (``canonical.normalizer.quantize``).
``Expr.id`` is a Merkle SHA-256 prefix: deterministic across processes
(never Python's randomised ``hash``).
"""
from __future__ import annotations

import hashlib
from typing import Any, Iterator

import numpy as np

from .backend import fkey

LEAF_OPS = ("Dot", "Seg", "Arc", "Bez", "Opaque")
CURVE_OPS = LEAF_OPS + ("Rev", "Slice", "Join", "Xform")
REGION_OPS = ("Region", "Union", "Inter", "Diff")
GROUP_OPS = ("OGroup", "UGroup", "MGroup")


class Expr:
    __slots__ = ("op", "params", "args", "id", "_size", "__weakref__")
    _table: dict[tuple, "Expr"] = {}
    stats = {"requests": 0, "created": 0}

    def __new__(cls, op: str, args: tuple = (), params: tuple = ()):
        args = tuple(args)
        key = (op, params, tuple(a.id for a in args))
        Expr.stats["requests"] += 1
        hit = Expr._table.get(key)
        if hit is not None:
            return hit
        self = object.__new__(cls)
        self.op, self.params, self.args = op, params, args
        h = hashlib.sha256(repr(key).encode()).hexdigest()[:20]
        self.id = h
        self._size = 1 + sum(a._size for a in args)
        Expr._table[key] = self
        Expr.stats["created"] += 1
        return self

    def __setattr__(self, k, v):
        if hasattr(self, "_size"):
            raise AttributeError("Expr is immutable")
        object.__setattr__(self, k, v)

    def __reduce__(self):
        return (Expr, (self.op, self.args, self.params))

    def __hash__(self):
        return int(self.id[:15], 16)

    def __eq__(self, other):
        return self is other

    def __lt__(self, other):
        return self.id < other.id

    @property
    def size(self) -> int:
        """Tree size (nodes counted with multiplicity)."""
        return self._size

    def dag_size(self) -> int:
        seen = set()
        stack = [self]
        while stack:
            e = stack.pop()
            if e.id not in seen:
                seen.add(e.id)
                stack.extend(e.args)
        return len(seen)

    def subterms(self) -> Iterator["Expr"]:
        yield self
        for a in self.args:
            yield from a.subterms()

    def replace_at(self, path: tuple, new: "Expr") -> "Expr":
        if not path:
            return new
        i = path[0]
        args = list(self.args)
        args[i] = args[i].replace_at(path[1:], new)
        return Expr(self.op, tuple(args), self.params)

    def at(self, path: tuple) -> "Expr":
        e = self
        for i in path:
            e = e.args[i]
        return e

    def pretty(self, short: bool = True) -> str:
        if self.op in LEAF_OPS:
            if short:
                return f"{self.op}#{self.id[:5]}"
            return f"{self.op}{self.params}"
        p = ""
        if self.op == "Slice":
            p = "[%.3g,%.3g]" % tuple(float.fromhex(x) for x in self.params)
        elif self.op == "Xform":
            from ..operators.transform import Similarity
            T = Similarity.from_key(self.params)
            p = "[s=%.3g,th=%.3g%s,b=(%.3g,%.3g)]" % (T.s, T.theta, ",refl" if T.reflect else "", T.bx, T.by)
        return f"{self.op}{p}(" + ", ".join(a.pretty(short) for a in self.args) + ")"

    __repr__ = pretty


# ---------------------------------------------------------------------------
# constructors
_OPAQUE: dict[str, Any] = {}


def Rev(f: Expr) -> Expr:
    return Expr("Rev", (f,))


def Slice(f: Expr, a: float, b: float) -> Expr:
    return Expr("Slice", (f,), (fkey(a), fkey(b)))


def Join(*parts: Expr) -> Expr:
    return Expr("Join", tuple(parts))


def Xform(T, f: Expr) -> Expr:
    return Expr("Xform", (f,), T.key())


def RegionOf(f: Expr) -> Expr:
    return Expr("Region", (f,))


def UnionE(*rs: Expr) -> Expr:
    return Expr("Union", tuple(rs))


def InterE(*rs: Expr) -> Expr:
    return Expr("Inter", tuple(rs))


def DiffE(a: Expr, b: Expr) -> Expr:
    return Expr("Diff", (a, b))


def from_curve(c: Any) -> Expr:
    """Reify a runtime geometry object as an expression (lossless)."""
    from ..geometry import Arc, Bezier, Dot, Segment
    from ..geometry.curve import _pkey
    from ..operators import Joined, Reversed, Sliced, Transformed
    from ..core.backend import to_numpy
    if isinstance(c, Dot):
        return Expr("Dot", (), (_pkey(c.p), c.radius.key()))
    if isinstance(c, Segment):
        return Expr("Seg", (), (_pkey(c.A), _pkey(c.B), c.radius.key()))
    if isinstance(c, Arc):
        return Expr("Arc", (), (_pkey(c.C), fkey(c.R), fkey(c.theta0), fkey(c.dtheta), c.radius.key()))
    if isinstance(c, Bezier):
        P = to_numpy(c.P)
        return Expr("Bez", (), (tuple((fkey(p[0]), fkey(p[1])) for p in P), c.radius.key()))
    if isinstance(c, Reversed):
        return Rev(from_curve(c.f))
    if isinstance(c, Sliced):
        return Slice(from_curve(c.f), c.a, c.b)
    if isinstance(c, Transformed):
        return Xform(c.T, from_curve(c.f))
    if isinstance(c, Joined):
        return Join(*[from_curve(p) for p in c.parts])
    # unknown curve type: opaque leaf keyed by its canonical key
    name = hashlib.sha256(repr(c.canonical_key()).encode()).hexdigest()[:20]
    _OPAQUE[name] = c
    return Expr("Opaque", (), (name,))


def _pt(k):
    return np.array([float.fromhex(k[0]), float.fromhex(k[1])])


_curve_memo: dict[str, Any] = {}


def to_curve(e: Expr) -> Any:
    """Semantics of a curve / region / group expression as a runtime object."""
    hit = _curve_memo.get(e.id)
    if hit is not None:
        return hit
    from ..geometry import Arc, Bezier, Dot, Segment, radius_from_key
    from ..operators import (Difference, Intersection, Joined, MultisetGroup, OrderedGroup, Reversed, Similarity,
                             Sliced, StrokeRegion, Transformed, Union, UnorderedGroup)
    f = float.fromhex
    op, p = e.op, e.params
    if op == "Dot":
        out = Dot(_pt(p[0]), radius_from_key(p[1]))
    elif op == "Seg":
        out = Segment(_pt(p[0]), _pt(p[1]), radius_from_key(p[2]))
    elif op == "Arc":
        out = Arc(_pt(p[0]), f(p[1]), f(p[2]), f(p[3]), radius_from_key(p[4]))
    elif op == "Bez":
        out = Bezier(np.array([_pt(q) for q in p[0]]), radius_from_key(p[1]))
    elif op == "Opaque":
        out = _OPAQUE[p[0]]
    elif op == "Rev":
        out = Reversed(to_curve(e.args[0]))
    elif op == "Slice":
        out = Sliced(to_curve(e.args[0]), f(p[0]), f(p[1]))
    elif op == "Xform":
        out = Transformed(Similarity.from_key(p), to_curve(e.args[0]))
    elif op == "Join":
        out = Joined([to_curve(a) for a in e.args])
    elif op == "Region":
        out = StrokeRegion(to_curve(e.args[0]))
    elif op == "Union":
        out = Union(*[to_curve(a) for a in e.args])
    elif op == "Inter":
        out = Intersection(*[to_curve(a) for a in e.args])
    elif op == "Diff":
        out = Difference(to_curve(e.args[0]), to_curve(e.args[1]))
    elif op == "OGroup":
        out = OrderedGroup([to_curve(a) for a in e.args])
    elif op == "UGroup":
        out = UnorderedGroup([to_curve(a) for a in e.args])
    elif op == "MGroup":
        out = MultisetGroup([to_curve(a) for a in e.args])
    else:
        raise ValueError(f"no geometric semantics for op {op}")
    if len(_curve_memo) < 200000:
        _curve_memo[e.id] = out
    return out
