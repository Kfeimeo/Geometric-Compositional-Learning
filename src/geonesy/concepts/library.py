"""Concept library: typed, parameterised, expandable abstractions.

Concept = (name, typed arguments, body pattern, composition structure,
           usage statistics, provenance of the invention).
A use of a concept in a program is ``Call[name](arg_0, ..., arg_k)``.
``fragment`` concepts abstract a contiguous window of a flat Join; their
expansion is spliced back into the surrounding Join, so

        expand(compress(p)) is p        (lossless; tested).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from ..core.expression import Expr
from .anti_unification import match, substitute, variables


@dataclass
class Concept:
    name: str
    body: Expr                       # pattern with Var leaves
    fragment: bool = False           # True: body is Join(...) matched as a window
    arg_sorts: tuple = ()
    uses: int = 0
    gain_bits: float = 0.0
    val_gain_bits: float = 0.0
    where: Counter = field(default_factory=Counter)   # class label -> uses
    origin: str = ""                 # how it was invented

    @property
    def arity(self) -> int:
        return len(self.arg_sorts)

    def signature(self) -> str:
        out = "Curve*" if self.fragment else "Curve"
        return f"{self.name}({', '.join(self.arg_sorts)}) -> {out}"

    def describe(self) -> str:
        from .programs import show
        return f"{self.signature()} := {show(self.body)}"


def Call(name: str, args) -> Expr:
    return Expr("Call", tuple(args), (name,))


@dataclass
class Library:
    concepts: list = field(default_factory=list)

    def get(self, name: str) -> Concept:
        return next(c for c in self.concepts if c.name == name)

    def add(self, c: Concept):
        self.concepts.append(c)

    def spliceable(self, name: str) -> bool:
        """Does a Call to ``name`` stand for a Join *window* (to be spliced)?"""
        c = self.get(name)
        if c.fragment:
            return True
        return c.body.op == "Call" and self.spliceable(c.body.params[0])

    # ---- rewriting -----------------------------------------------------------
    def compress(self, e: Expr, only: list | None = None) -> Expr:
        cs = self.concepts if only is None else only
        memo: dict[str, Expr] = {}

        def go(t: Expr) -> Expr:
            hit = memo.get(t.id)
            if hit is not None:
                return hit
            out = t
            for c in cs:                         # library order = invention order
                out = _rewrite_root(c, out)
            if out.args:
                out = Expr(out.op, tuple(go(a) for a in out.args), out.params)
            memo[t.id] = out
            return out
        return go(e)

    def expand(self, e: Expr) -> Expr:
        def go(t: Expr) -> Expr:
            args = tuple(go(a) for a in t.args)
            if t.op == "Call":
                c = self.get(t.params[0])
                return go(substitute(c.body, dict(enumerate(args))))
            if t.op == "Join":                   # splice fragment expansions
                flat = []
                for orig, a in zip(t.args, args):
                    if orig.op == "Call" and a.op == "Join" and self.spliceable(orig.params[0]):
                        flat.extend(a.args)
                    else:
                        flat.append(a)
                args = tuple(flat)
            return Expr(t.op, args, t.params) if args or t.args else t
        return go(e)

    def count_uses(self, e: Expr) -> Counter:
        c = Counter()
        for s in e.subterms():
            if s.op == "Call":
                c[s.params[0]] += 1
        return c


def _rewrite_root(c: Concept, t: Expr) -> Expr:
    if not c.fragment:
        b = match(c.body, t, {})
        if b is not None:
            return Call(c.name, [b[i] for i in range(c.arity)])
        return t
    if t.op != "Join":
        return t
    k = len(c.body.args)
    args = list(t.args)
    i = 0
    changed = False
    while i + k <= len(args):
        window = Expr("Join", tuple(args[i:i + k]))
        b = match(c.body, window, {})
        if b is not None and not (k == len(args) and False):
            args[i:i + k] = [Call(c.name, [b[j] for j in range(c.arity)])]
            changed = True
            i += 1
        else:
            i += 1
    if not changed:
        return t
    return args[0] if len(args) == 1 and False else Expr("Join", tuple(args))
