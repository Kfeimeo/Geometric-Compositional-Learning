"""Compact, picklable summary of fitted primitives for one expression.

This is Level 1 of the hierarchy (Dot/Segment/Arc/Bezier) in array form: all
later stages (features, predicates, parser) read ONLY these primitives, never
the raw ink – the primitive layer is the actual intermediate representation.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core.backend import to_numpy
from ..data.inkml import InkInput
from ..geometry.fitting import FitConfig, expression_unit, extract_primitives

KINDS = ("Dot", "Segment", "Arc", "Bezier")
K_SAMPLES = 9


@dataclass
class PrimSummary:
    kind: int                 # index into KINDS
    pts: np.ndarray           # (K_SAMPLES, 2) arc-length-uniform centerline samples [unit]
    length: float             # [unit]
    turning: float            # signed total turning [rad]
    rms: float
    params: tuple             # primitive parameters (for rebuilding the Curve)


@dataclass
class StrokeSummary:
    prims: list
    bbox: tuple               # of the fitted primitives
    cost: float
    n_raw: int
    max_err: float = 0.0


@dataclass
class ExprSummary:
    unit: float
    origin: np.ndarray
    strokes: list             # list[StrokeSummary] in time order (empty strokes kept as None)
    trace_ids: tuple = ()


def _summarise_prim(p) -> PrimSummary:
    from ..geometry.arclength import arc_length_param
    c = p.curve
    kind = KINDS.index(p.kind)
    if p.kind == "Bezier":
        al = arc_length_param(c, n=24)
        pts = to_numpy(al.evaluate(np.linspace(0, 1, K_SAMPLES)))[:, :2]
        d = np.diff(to_numpy(c.sample(33))[:, :2], axis=0)
        ang = np.arctan2(d[:, 1], d[:, 0])
        turning = float(np.sum((np.diff(ang) + np.pi) % (2 * np.pi) - np.pi))
        params = (np.asarray(c.P),)
    else:
        pts = to_numpy(c.sample(K_SAMPLES))[:, :2]
        turning = float(c.dtheta) if p.kind == "Arc" else 0.0
        params = {"Dot": lambda: (c.p,), "Segment": lambda: (c.A, c.B),
                  "Arc": lambda: (c.C, c.R, c.theta0, c.dtheta)}[p.kind]()
    return PrimSummary(kind, pts, float(c.length()), turning, p.rms, params)


def summarise(ink: InkInput, cfg: FitConfig = FitConfig()) -> ExprSummary:
    strokes = [s for s in ink.strokes]
    nonempty = [s for s in strokes if len(s)]
    if not nonempty:
        return ExprSummary(1.0, np.zeros(2), [None] * len(strokes), ink.trace_ids)
    unit, origin = expression_unit(nonempty)
    out = []
    for sid, s in enumerate(strokes):
        if len(s) == 0:
            out.append(None)
            continue
        fit = extract_primitives(s, unit, origin, sid, cfg)[0]
        prims = [_summarise_prim(p) for p in fit.prims]
        allp = np.concatenate([q.pts for q in prims])
        out.append(StrokeSummary(prims, (allp[:, 0].min(), allp[:, 1].min(), allp[:, 0].max(), allp[:, 1].max()),
                                 fit.cost, fit.n_raw, fit.max_err))
    return ExprSummary(unit, origin, out, ink.trace_ids)


def group_bbox(es: ExprSummary, idx) -> tuple:
    bs = [es.strokes[i].bbox for i in idx if es.strokes[i] is not None]
    return (min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs))
