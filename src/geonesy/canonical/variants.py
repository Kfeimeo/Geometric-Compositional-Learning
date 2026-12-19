"""Random semantics-preserving de-normalisations (for tests and Experiment B)."""
from __future__ import annotations

import random

from ..core.expression import Expr, Join, Rev, Slice, Xform
from ..operators import Rotate, Translate, UniformScale
from .normalizer import N


def random_variant(e: Expr, rng: random.Random, depth: int = 3, exact: bool = True) -> Expr:
    """exact=True: only steps that are exactly invertible in floating point
    (dyadic translations/scalings, re-association, double reversal, ...).
    exact=False additionally uses rotations (T^-1 o T != I by ~1e-16) and
    splitting of Seg/Arc primitives into two pieces."""
    for _ in range(depth):
        k = rng.randrange(6)
        if k == 0:
            e = Rev(Rev(e))
        elif k == 1:
            e = Slice(e, 0.0, 1.0)
        elif k == 2:
            if exact:
                T = Translate(rng.choice([0.5, -2.0, 4.0]), rng.choice([1.0, -0.25])).compose(
                    UniformScale(rng.choice([0.5, 2.0, 4.0])))
            else:
                T = Rotate(rng.uniform(-1, 1), (rng.uniform(-1, 1), 0.5)).compose(UniformScale(rng.uniform(0.5, 2)))
            e = Xform(T.inverse(), Xform(T, e))
        elif k == 3 and e.op == "Join" and len(e.args) >= 3:
            i = rng.randrange(1, len(e.args) - 1)
            e = Join(Join(*e.args[:i]), Join(*e.args[i:])) if rng.random() < 0.5 else Join(e.args[0], Join(*e.args[1:]))
        elif k == 4 and e.op == "Join":
            e = Rev(Join(*[Rev(a) for a in reversed(e.args)]))
        elif k == 5 and e.op == "Join" and not exact:
            j = rng.randrange(len(e.args))
            a = e.args[j]
            if a.op in ("Seg", "Arc"):
                u = rng.choice([0.25, 0.5, 0.75])
                e = Join(*e.args[:j], N(Slice(a, 0.0, u)), N(Slice(a, u, 1.0)), *e.args[j + 1:])
    return e
