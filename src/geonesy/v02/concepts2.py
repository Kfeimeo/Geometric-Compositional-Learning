"""Experiment M – structural concept instances (not counts).

A concept detector returns INSTANCES with geometry and provenance.  All detectors run on the canonical
merged geometry of a symbol hypothesis (``features2.canonical_paths`` + raster holes), so equivalent
segmentations of the same ink yield the same instances (canonical by construction).
Higher concepts call lower ones: ``double_loop`` takes two Loop instances and returns their relation.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import features2 as F2

KINDS = ("Loop", "Stem", "Bar", "Arc", "Bend", "Dot")


@dataclass
class ConceptInstance:
    kind: str
    support: tuple            # stroke indices contributing ink to the instance
    center: tuple             # symbol-normalised coordinates ([-.5,.5]^2, y down)
    size: float               # Loop: sqrt(hole area); paths: arc length
    boundary: tuple           # bbox (x0, y0, x1, y1), normalised
    orientation: float        # paths: undirected chord angle in [0, pi); Arc: direction the opening faces
    ports: tuple = ()         # attachment points (junctions / path ends), normalised
    confidence: float = 1.0
    derivation: str = ""

    def key(self):            # canonical identity (segmentation independent)
        return (self.kind, round(self.center[0], 2), round(self.center[1], 2), round(self.size, 2))


def _ctx(es, idx):
    N = F2._collect(es, idx)
    if not N:
        return None, []
    _, ctx = F2.integral_block(N)
    owners = []
    nodes = F2.expr_nodes(es)
    for i in idx:
        if nodes[i] is not None:
            owners += [(i, pn) for pn in nodes[i]]
    return ctx, owners


def instances(es, idx) -> list:
    from scipy import ndimage as ndi
    ctx, owners = _ctx(es, idx)
    if ctx is None:
        return []
    C, size, curves, dots = ctx
    out = []
    n = F2.RASTER
    img = F2.raster(ctx)
    lab, k = ndi.label(~img)
    border = set(lab[0]) | set(lab[-1]) | set(lab[:, 0]) | set(lab[:, -1])
    sc = n - 8
    for h in range(1, k + 1):
        m = lab == h
        if h in border or m.sum() < 6:
            continue
        ys, xs = np.nonzero(m)
        ring = ndi.binary_dilation(m, iterations=3)
        sup = sorted({i for i, pn in owners if pn.kind and ring[tuple(np.clip(np.round((pn.poly - C) / size * sc + n / 2).astype(int)[:, ::-1], 0, n - 1).T)].any()})
        cen = ((xs.mean() - n / 2) / sc, (ys.mean() - n / 2) / sc)
        out.append(ConceptInstance("Loop", tuple(sup), cen, float(np.sqrt(m.sum()) / sc),
                                   ((xs.min() - n / 2) / sc, (ys.min() - n / 2) / sc, (xs.max() - n / 2) / sc, (ys.max() - n / 2) / sc),
                                   0.0, (), float(min(1.0, m.sum() / 40.0)), f"hole of the merged raster ({m.sum()} px of {n}x{n}, pen {F2.PEN})"))
    for q in F2.ctx_paths(ctx):
        seg = np.linalg.norm(np.diff(q, axis=0), axis=1)
        L = float(seg.sum())
        chord = q[-1] - q[0]
        cl = float(np.linalg.norm(chord))
        mid = q[len(q) // 2]
        cen = tuple(q.mean(0))
        bb = (q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max())
        ang = float(np.arctan2(chord[1], chord[0]) % np.pi)
        dev = np.abs((q - q[0]) @ np.array([-chord[1], chord[0]]) / max(cl, 1e-9)).max() if cl > 1e-9 else L
        sup = tuple(sorted({i for i, pn in owners if pn.kind and np.linalg.norm(((pn.poly - C) / size)[:, None] - q[None], axis=-1).min() < 0.03}))
        if cl > 0.9 * L and dev < 0.08 * max(L, 1e-9) + 0.01:
            vertical = abs(ang - np.pi / 2) < np.pi / 5
            horizontal = min(ang, np.pi - ang) < np.pi / 5
            kind = "Stem" if vertical else "Bar" if horizontal else "Stem" if abs(chord[1]) > abs(chord[0]) else "Bar"
            out.append(ConceptInstance(kind, sup, cen, L, bb, ang, (tuple(q[0]), tuple(q[-1])), float(cl / max(L, 1e-9)),
                                       f"straight canonical path (chord/length {cl / max(L, 1e-9):.2f}, max deviation {dev:.3f})"))
        else:
            d = np.diff(q, axis=0)
            a = np.arctan2(d[:, 1], d[:, 0])
            turn = np.abs((np.diff(a) + np.pi) % (2 * np.pi) - np.pi)
            smooth = turn.max() < 1.0 if len(turn) else True
            open_dir = (q[0] + q[-1]) / 2 - mid
            out.append(ConceptInstance("Arc" if smooth else "Bend", sup, cen, L, bb,
                                       float(np.arctan2(open_dir[1], open_dir[0])), (tuple(q[0]), tuple(q[-1])),
                                       float(min(1.0, turn.sum() / np.pi)) if len(turn) else 0.0,
                                       f"curved canonical path (turning {turn.sum():.2f} rad, max step {turn.max() if len(turn) else 0:.2f})"))
    for i, pn in owners:
        if pn.kind == 0:
            c = tuple((pn.ends[0] - C) / size)
            out.append(ConceptInstance("Dot", (i,), c, 0.0, c + c, 0.0, (), 1.0, "Dot primitive"))
    return out


def double_loop(a: ConceptInstance, b: ConceptInstance) -> dict:
    """DoubleLoop := Loop x Loop with their spatial relation (used by 8, B, g, %, \\infty ...)."""
    top, bot = (a, b) if a.center[1] <= b.center[1] else (b, a)
    return {"dx": bot.center[0] - top.center[0], "dy": bot.center[1] - top.center[1],
            "log_size_ratio": float(np.log(max(top.size, 1e-3) / max(bot.size, 1e-3))),
            "stacked": float(abs(bot.center[0] - top.center[0]) < 0.2 and bot.center[1] - top.center[1] > 0.15),
            "side_by_side": float(abs(bot.center[1] - top.center[1]) < 0.15 and abs(bot.center[0] - top.center[0]) > 0.2)}


M2_NAMES = ([f"n_{k}" for k in KINDS] + ["loop1_x", "loop1_y", "loop1_size", "loop2_x", "loop2_y", "loop2_size",
            "dl_dx", "dl_dy", "dl_log_size_ratio", "stem_x", "stem_top", "stem_bottom", "bar_y", "bar_len",
            "arc_open_cos", "arc_open_sin", "arc_len"])
M3_NAMES = ["P_double_loop_stacked", "P_double_loop_side", "P_stem_left_of_loop", "P_stem_right_of_loop", "P_loop_top",
            "P_loop_bottom", "P_loop_large", "P_bar_above_centre", "P_bar_crosses_stem", "P_arc_opens_right",
            "P_arc_opens_left", "P_arc_opens_up", "P_arc_opens_down", "P_dot_above"]


def concept_features(es, idx):
    """-> (M2 structural matching features, M3 predicate features, instances)."""
    inst = instances(es, idx)
    by = {k: sorted((i for i in inst if i.kind == k), key=lambda i: -i.size) for k in KINDS}
    f2, f3 = np.zeros(len(M2_NAMES)), np.zeros(len(M3_NAMES))
    for j, k in enumerate(KINDS):
        f2[j] = min(len(by[k]), 3) / 3.0
    L = by["Loop"]
    for j, l in enumerate(L[:2]):
        f2[6 + 3 * j: 9 + 3 * j] = l.center[0], l.center[1], l.size
    if len(L) >= 2:
        d = double_loop(L[0], L[1])
        f2[12:15] = d["dx"], d["dy"], d["log_size_ratio"]
        f3[0], f3[1] = d["stacked"], d["side_by_side"]
    if by["Stem"]:
        s = by["Stem"][0]
        f2[15:18] = s.center[0], s.boundary[1], s.boundary[3]
        if L:
            f3[2], f3[3] = float(s.center[0] < L[0].center[0] - 0.05), float(s.center[0] > L[0].center[0] + 0.05)
    if L:
        f3[4], f3[5], f3[6] = float(L[0].center[1] < -0.08), float(L[0].center[1] > 0.08), float(L[0].size > 0.45)
    if by["Bar"]:
        b = by["Bar"][0]
        f2[18:20] = b.center[1], b.size
        f3[7] = float(b.center[1] < -0.1)
        if by["Stem"]:
            s = by["Stem"][0]
            f3[8] = float(b.boundary[0] < s.center[0] < b.boundary[2] and s.boundary[1] < b.center[1] < s.boundary[3])
    arcs = by["Arc"] + by["Bend"]
    if arcs:
        a = max(arcs, key=lambda i: i.size)
        f2[20:23] = np.cos(a.orientation), np.sin(a.orientation), a.size
        f3[9], f3[10] = float(np.cos(a.orientation) > 0.6), float(np.cos(a.orientation) < -0.6)
        f3[11], f3[12] = float(np.sin(a.orientation) < -0.6), float(np.sin(a.orientation) > 0.6)
    if by["Dot"]:
        f3[13] = float(by["Dot"][0].center[1] < -0.15)
    return f2, f3, inst


def path_descriptors(es, idx) -> np.ndarray:
    """Per canonical path: (cx, cy, chord dx, chord dy (undirected), length, bbox w, bbox h, turning) – the raw
    material from which M4 templates are discovered automatically (k-means prototypes)."""
    ctx, _ = _ctx(es, idx)
    if ctx is None:
        return np.zeros((0, 8))
    rows = []
    for q in F2.ctx_paths(ctx):
        d = np.diff(q, axis=0)
        a = np.arctan2(d[:, 1], d[:, 0])
        ch = q[-1] - q[0]
        if ch[0] < 0 or (ch[0] == 0 and ch[1] < 0):
            ch = -ch
        rows.append([q[:, 0].mean(), q[:, 1].mean(), ch[0], ch[1], np.linalg.norm(d, axis=1).sum(), np.ptp(q[:, 0]), np.ptp(q[:, 1]),
                     np.abs((np.diff(a) + np.pi) % (2 * np.pi) - np.pi).sum() / np.pi])
    return np.array(rows).reshape(-1, 8)


def template_histogram(desc: np.ndarray, protos: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """M4: soft assignment of every path to the discovered prototypes -> count vector + residual."""
    h = np.zeros(len(protos) + 1)
    if len(desc):
        D = (((desc[:, None] - protos[None]) / scale) ** 2).sum(-1)
        w = np.exp(-0.5 * (D - D.min(1, keepdims=True)))
        h[:-1] = (w / w.sum(1, keepdims=True)).sum(0)
        h[-1] = np.sqrt(D.min(1)).mean()
    return h
