"""Typed 2-D layout grammar (Symbol Layout Tree – NOT a semantic AST).

Operators (all produce type ``Expr``-layout; arity / child types in RULES):

  Sym(label)                       terminal
  Seq(e1, ..., en)                 horizontal baseline, n >= 2
  Sup(base, script)  Sub(base, script)
  Frac(num, bar, den)              bar is the '-' terminal acting as FractionBar
  Root(radical, body, index|Nil)
  UnderOver(base, under|Nil, over|Nil)
  Delimited(open, body|Nil, close)

Every operator has a forward construction (here), an exact *target
decomposition* (``decompose`` – Type-A inverse: the node stores its children),
a SymLG serialisation (``slt_to_edges``) and a LaTeX rendering.  Nothing here
rewrites by mathematical value: x-x stays x-x.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from ..core.expression import Expr

NIL = Expr("Nil")
OPEN = {"(": ")", "[": "]", "\\{": "\\}"}
CLOSE = set(OPEN.values())

RULES = {
    "Sym": dict(arity=0, inputs=(), output="Atom", spatial=()),
    "Seq": dict(arity="n>=2", inputs=("Item",) * 2, output="Row", spatial=("Right(e_i, e_{i+1})",)),
    "Sup": dict(arity=2, inputs=("Item", "Row"), output="Item", spatial=("Superscript(base, script)",)),
    "Sub": dict(arity=2, inputs=("Item", "Row"), output="Item", spatial=("Subscript(base, script)",)),
    "Frac": dict(arity=3, inputs=("Row", "Bar", "Row"), output="Item", spatial=("Above(num, bar)", "Below(den, bar)")),
    "Root": dict(arity=3, inputs=("Radical", "Row", "Row|Nil"), output="Item", spatial=("Inside(body, radical)",)),
    "UnderOver": dict(arity=3, inputs=("Item", "Row|Nil", "Row|Nil"), output="Item",
                      spatial=("Below(under, base)", "Above(over, base)")),
    "Delimited": dict(arity=3, inputs=("Open", "Row|Nil", "Close"), output="Item", spatial=("Right chain",)),
}


def Sym(label: str) -> Expr:
    return Expr("Sym", (), (label,))


def Seq(*items: Expr) -> Expr:
    items = tuple(i for i in items if i is not NIL)
    if not items:
        return NIL
    return items[0] if len(items) == 1 else Expr("Seq", items)


def Sup(b, s): return Expr("Sup", (b, s))
def Sub(b, s): return Expr("Sub", (b, s))
def Frac(n, bar, d): return Expr("Frac", (n, bar, d))
def Root(rad, body, index=NIL): return Expr("Root", (rad, body, index))
def UnderOver(base, under=NIL, over=NIL): return Expr("UnderOver", (base, under, over))
def Delimited(o, body, c): return Expr("Delimited", (o, body, c))


def decompose(e: Expr) -> tuple:
    """Exact inverse of every constructor: (operator, children)."""
    return e.op, e.args


# ---------------------------------------------------------------------------
@dataclass
class LNode:
    """Relation tree node (the SymLG view): one symbol + labelled children."""
    sid: object
    label: str
    children: dict = field(default_factory=dict)     # rel -> LNode

    def nodes(self):
        yield self
        for c in self.children.values():
            yield from c.nodes()

    def edges(self):
        for r, c in self.children.items():
            yield (self.sid, c.sid, r)
            yield from c.edges()

    def labels(self) -> dict:
        return {n.sid: n.label for n in self.nodes()}


def lnode_to_slt(n: Optional[LNode], delimiters: bool = True) -> Expr:
    """Baseline chain starting at n -> SLT expression."""
    if n is None:
        return NIL
    items = []
    while n is not None:
        ch = n.children
        item = Sym(n.label)
        ab, be, ins = ch.get("Above"), ch.get("Below"), ch.get("Inside")
        if n.label == "-" and ab is not None and be is not None:
            item = Frac(lnode_to_slt(ab), item, lnode_to_slt(be))
            ab = be = None
        elif n.label == "\\sqrt" and (ins is not None or ab is not None):
            item = Root(item, lnode_to_slt(ins), lnode_to_slt(ab))
            ab = ins = None
        # whatever is left is rendered generically so that no symbol is ever dropped
        if ab is not None or be is not None:
            item = UnderOver(item, lnode_to_slt(be), lnode_to_slt(ab))
        if ins is not None:
            item = Root(item, lnode_to_slt(ins), NIL)
        if "Sub" in ch:
            item = Sub(item, lnode_to_slt(ch["Sub"]))
        if "Sup" in ch:
            item = Sup(item, lnode_to_slt(ch["Sup"]))
        items.append(item)
        n = ch.get("Right")
    if delimiters:
        items = _group_delimiters(items)
    return Seq(*items)


def _group_delimiters(items):
    """Stack matching of plain bracket terminals -> Delimited nodes."""
    out, stack = [], []
    for it in items:
        lab = it.params[0] if it.op == "Sym" else None
        if lab in OPEN:
            stack.append((len(out), lab))
            out.append(it)
        elif lab in CLOSE and stack and OPEN[stack[-1][1]] == lab:
            i, _ = stack.pop()
            body = Seq(*out[i + 1:])
            out[i:] = [Delimited(out[i], body, it)]
        else:
            out.append(it)
    return out


def slt_to_lnode(e: Expr, counter=None):
    """Inverse of lnode_to_slt: SLT -> relation tree (ids = preorder ints).
    Returns (head LNode, last baseline LNode)."""
    counter = counter if counter is not None else [0]

    def new(label):
        counter[0] += 1
        return LNode(counter[0], label)

    def attach(parent, rel, sub):
        if sub is not NIL:
            parent.children[rel] = slt_to_lnode(sub, counter)[0]

    def item(e):
        if e.op == "Sym":
            n = new(e.params[0])
            return n, n
        if e.op in ("Sup", "Sub"):
            h, last = item(e.args[0])
            attach(last, e.op, e.args[1])
            return h, last
        if e.op == "Frac":
            n = new(e.args[1].params[0])
            attach(n, "Above", e.args[0]); attach(n, "Below", e.args[2])
            return n, n
        if e.op == "Root":
            h, last = item(e.args[0])
            attach(last, "Inside", e.args[1]); attach(last, "Above", e.args[2])
            return h, last
        if e.op == "UnderOver":
            h, last = item(e.args[0])
            attach(last, "Below", e.args[1]); attach(last, "Above", e.args[2])
            return h, last
        if e.op == "Delimited":
            h, _ = item(e.args[0])
            cur = h
            if e.args[1] is not NIL:
                bh, bl = slt_to_lnode(e.args[1], counter)
                cur.children["Right"] = bh
                cur = bl
            ch, cl = item(e.args[2])
            cur.children["Right"] = ch
            return h, cl
        if e.op == "Seq":
            return slt_to_lnode(e, counter)
        raise ValueError(e.op)

    if e.op == "Seq":
        head = last = None
        for a in e.args:
            h, l = item(a)
            if head is None:
                head = h
            else:
                last.children["Right"] = h
            last = l
        return head, last
    return item(e)


def to_latex(e: Expr) -> str:
    """Normalised LaTeX (space-separated tokens, explicit braces)."""
    if e is NIL:
        return ""
    op, a = e.op, e.args
    if op == "Sym":
        return "," if e.params[0] == "COMMA" else e.params[0]
    if op == "Seq":
        return " ".join(to_latex(x) for x in a)
    if op == "Sup":
        return f"{to_latex(a[0])} ^ {{ {to_latex(a[1])} }}"
    if op == "Sub":
        return f"{to_latex(a[0])} _ {{ {to_latex(a[1])} }}"
    if op == "Frac":
        return f"\\frac {{ {to_latex(a[0])} }} {{ {to_latex(a[2])} }}"
    if op == "Root":
        idx = f" [ {to_latex(a[2])} ]" if a[2] is not NIL else ""
        return f"{to_latex(a[0])}{idx} {{ {to_latex(a[1])} }}"
    if op == "UnderOver":
        s = to_latex(a[0])
        if a[1] is not NIL:
            s += f" _ {{ {to_latex(a[1])} }}"
        if a[2] is not NIL:
            s += f" ^ {{ {to_latex(a[2])} }}"
        return s
    if op == "Delimited":
        return " ".join(x for x in (to_latex(a[0]), to_latex(a[1]), to_latex(a[2])) if x)
    raise ValueError(op)


def normalize_latex(s: str) -> str:
    """Token-level normalisation of a ground-truth LaTeX string (for display
    and loose comparison only; the benchmark metric is SymLG-based)."""
    import re
    s = s.strip().strip("$").replace("\\left", "").replace("\\right", "").replace("\\limits", "")
    s = s.replace("\\lbrack", "[").replace("\\rbrack", "]").replace("\\dots", "\\ldots")
    toks = re.findall(r"\\[A-Za-z]+|\\.|[^\s]", s)
    return " ".join(toks)
