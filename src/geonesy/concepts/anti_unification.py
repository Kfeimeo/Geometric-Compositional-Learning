"""First-order anti-unification (least general generalisation) and matching.

lgg(a, b): the most specific pattern p with substitutions s1, s2 such that
p[s1] = a and p[s2] = b.  Disagreeing sub-terms become typed variables
Var(i, sort); the same pair of sub-terms always maps to the same variable
(so repeated structure is captured as a shared parameter).
"""
from __future__ import annotations

from ..core.expression import Expr
from .programs import SORT


def Var(i: int, sort: str) -> Expr:
    return Expr("Var", (), (int(i), sort))


def sort_of(e: Expr) -> str:
    if e.op == "Var":
        return e.params[1]
    return SORT.get(e.op, "Any")


def anti_unify(a: Expr, b: Expr):
    """-> (pattern, bindings_a, bindings_b) or (None, .., ..) when the two
    terms have different sorts at the root."""
    table: dict[tuple, Expr] = {}

    def go(x, y):
        if x is y:
            return x
        if x.op == y.op and x.params == y.params and len(x.args) == len(y.args):
            return Expr(x.op, tuple(go(p, q) for p, q in zip(x.args, y.args)), x.params)
        if sort_of(x) != sort_of(y):
            raise ValueError("sort clash")
        key = (x.id, y.id)
        if key not in table:
            table[key] = (Var(len(table), sort_of(x)), x, y)
        return table[key][0]

    try:
        pat = go(a, b)
    except ValueError:
        return None, {}, {}
    return pat, {v.params[0]: x for v, x, _ in table.values()}, {v.params[0]: y for v, _, y in table.values()}


def match(pattern: Expr, term: Expr, bind: dict | None = None):
    """One-way matching: bindings {var index: sub-term} or None."""
    bind = {} if bind is None else bind
    if pattern.op == "Var":
        i, sort = pattern.params
        if sort_of(term) != sort and sort != "Any":
            return None
        if i in bind:
            return bind if bind[i] is term else None
        bind[i] = term
        return bind
    if pattern.op != term.op or pattern.params != term.params or len(pattern.args) != len(term.args):
        return None
    for p, t in zip(pattern.args, term.args):
        if match(p, t, bind) is None:
            return None
    return bind


def substitute(pattern: Expr, bind: dict) -> Expr:
    if pattern.op == "Var":
        return bind[pattern.params[0]]
    if not pattern.args:
        return pattern
    return Expr(pattern.op, tuple(substitute(a, bind) for a in pattern.args), pattern.params)


def variables(pattern: Expr) -> list:
    seen = {}
    for s in pattern.subterms():
        if s.op == "Var":
            seen[s.params[0]] = s
    return [seen[k] for k in sorted(seen)]


def renumber(pattern: Expr) -> Expr:
    """Canonical variable numbering (first occurrence order) so that
    alpha-equivalent patterns are the same hash-consed object."""
    mapping = {}

    def go(e):
        if e.op == "Var":
            if e.params[0] not in mapping:
                mapping[e.params[0]] = len(mapping)
            return Var(mapping[e.params[0]], e.params[1])
        if not e.args:
            return e
        return Expr(e.op, tuple(go(a) for a in e.args), e.params)
    return go(pattern)
