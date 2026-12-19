"""Qualitative symbol programs (the corpus for concept invention).

A symbol instance is abstracted to a discrete, hash-consed term:

  Strokes(stroke_1, ..., stroke_n)             ordered group of strokes
  stroke := prim | Join(prim, prim, ...)       flat (canonical) Join
  prim   := Dot | Seg(Dir) | Arc(Dir, Turn, Sweep) | Bez(Dir, Dir, Turn)
  Dir(k)   k in 0..7   start (or end) tangent direction, 45 degree bins
  Turn(s)  s in {cw, ccw, s}        Sweep(q) q in 1..4 (quarter turns)

Continuous parameters are dropped here on purpose (they are coded
separately in the MDL objective); the abstraction is many-to-one and is NOT
used as an equivalence relation on geometry.
"""
from __future__ import annotations

import numpy as np

from ..core.expression import Expr


def Dir(k): return Expr("Dir", (), (int(k) % 8,))
def Turn(s): return Expr("Turn", (), (s,))
def Sweep(q): return Expr("Sweep", (), (int(q),))


SORT = {"Dir": "Dir", "Turn": "Turn", "Sweep": "Sweep", "Dot": "Curve", "Seg": "Curve", "Arc": "Curve",
        "Bez": "Curve", "Join": "Curve", "Strokes": "Symbol", "Call": "Curve"}


def _dir8(v) -> int:
    return int(np.round(np.arctan2(v[1], v[0]) / (np.pi / 4))) % 8


def prim_token(p) -> Expr:
    """PrimSummary -> qualitative primitive term."""
    pts = p.pts
    if p.kind == 0:
        return Expr("Dot")
    d0 = _dir8(pts[1] - pts[0])
    if p.kind == 1:
        return Expr("Seg", (Dir(d0),))
    turn = "cw" if p.turning < 0 else "ccw"
    if p.kind == 2:
        q = int(np.clip(np.ceil(abs(p.turning) / (np.pi / 2)), 1, 4))
        return Expr("Arc", (Dir(d0), Turn(turn), Sweep(q)))
    d1 = _dir8(pts[-1] - pts[-2])
    if abs(p.turning) < 0.5:
        turn = "s"
    return Expr("Bez", (Dir(d0), Dir(d1), Turn(turn)))


def stroke_program(s) -> Expr:
    toks = [prim_token(p) for p in s.prims]
    return toks[0] if len(toks) == 1 else Expr("Join", tuple(toks))


def symbol_program(es, idx) -> Expr:
    return Expr("Strokes", tuple(stroke_program(es.strokes[i]) for i in idx if es.strokes[i] is not None))


def show(e: Expr) -> str:
    """Readable rendering of qualitative programs / concept bodies."""
    if e.op == "Var":
        return f"?{e.params[0]}:{e.params[1]}"
    if e.op == "Dir":
        return "→↘↓↙←↖↑↗"[e.params[0]]
    if e.op in ("Turn", "Sweep"):
        return str(e.params[0]) + ("q" if e.op == "Sweep" else "")
    if e.op == "Call":
        return f"{e.params[0]}(" + ", ".join(show(a) for a in e.args) + ")"
    if not e.args:
        return e.op
    return f"{e.op}(" + ", ".join(show(a) for a in e.args) + ")"


def n_prims(e: Expr) -> int:
    """Number of primitive-level constituents of a pattern (Calls count 1)."""
    return sum(1 for s in e.subterms() if s.op in ("Dot", "Seg", "Arc", "Bez", "Call"))
