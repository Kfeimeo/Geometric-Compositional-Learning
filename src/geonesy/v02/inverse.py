"""Stage IV / section 16 – inverse (unapply) operators inside the recogniser.

A high-level concept C with forward map  apply_C : parts -> whole  gets a set-valued inverse
    unapply_C(whole hypothesis) = constraint set on the lower-level variables (supports, labels).
The hypotheses come ONLY from the model's own candidates (label posteriors of single strokes + layout
geometry) – no ground truth is involved.  The constraint set is intersected with the candidate cover
space (the feasible set), the cover search is re-run inside it, the result is re-parsed, and the proposal
is accepted iff the total energy improves by more than ``inverse_margin``.

Honest scope: this is constraint propagation + constrained re-search (a Type-D "preimage as constraint
set" inverse in the v0.1 taxonomy).  It is NOT the full inverse-learning theory: no parameters are
updated, and without the margin it can only repair search errors (optima missed by the bounded beam and
supports missing from the candidate generator), never model errors.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Constraint:
    op: str
    why: str
    forced: list                     # [(support tuple, label or None)]
    forbid: object = None            # callable(support tuple) -> bool


def _single_logp(sysm, pool, i, label):
    c = pool["index"].get((i,))
    if c is None or label not in sysm.clf.classes:
        return -np.inf
    return float(pool["lp_cls"][c, sysm.clf.classes.index(label)])


def _flat_bar(es, i, min_w=0.0):
    s = es.strokes[i]
    if s is None:
        return False
    w, h = s.bbox[2] - s.bbox[0], s.bbox[3] - s.bbox[1]
    return w >= max(min_w, 0.15) and h <= 0.35 * w


def unapply_equal(sysm, es, pool, best) -> list:
    """EqualSign.unapply: '=' := two stacked, roughly parallel bars -> the two strokes are ONE symbol."""
    used = {s.strokes for s in best["syms"]}
    n, out = len(es.strokes), []
    bars = [i for i in range(n) if _flat_bar(es, i) and _single_logp(sysm, pool, i, "-") > np.log(0.02)]
    for x, a in enumerate(bars):
        for b in bars[x + 1:]:
            A, B = es.strokes[a].bbox, es.strokes[b].bbox
            wa, wb = A[2] - A[0], B[2] - B[0]
            ov = (min(A[2], B[2]) - max(A[0], B[0])) / max(min(wa, wb), 1e-6)
            dy = abs((A[1] + A[3]) - (B[1] + B[3])) / 2
            if ov < 0.5 or min(wa, wb) / max(wa, wb) < 0.5 or not (0.05 < dy < 0.9 * max(wa, wb)):
                continue
            lo, hi = min(A[3], B[3]), max(A[1], B[1])       # nothing between the two bars
            x0, x1 = max(A[0], B[0]), min(A[2], B[2])
            if any(k not in (a, b) and es.strokes[k] is not None and es.strokes[k].bbox[0] < x1 and
                   es.strokes[k].bbox[2] > x0 and es.strokes[k].bbox[1] < hi and es.strokes[k].bbox[3] > lo
                   for k in range(n)):
                continue
            S = tuple(sorted((a, b)))
            if S not in used:
                out.append(Constraint("equal", f"strokes {a},{b}: stacked parallel bars (overlap {ov:.2f}, dy {dy:.2f})",
                                      [(S, "=")]))
    return out


def unapply_frac(sysm, es, pool, best) -> list:
    """Frac.unapply: Frac(num, den) := a long bar with material directly above AND below ->
    the bar is its own symbol '-', and no symbol may mix numerator and denominator strokes."""
    n, out = len(es.strokes), []
    tree = best["parser"].to_lnode(best["node"])
    is_frac = set()                                           # supports that already head a fraction
    by_sid = {s.sid: s for s in best["syms"]}

    def walk(nd):
        if nd.label == "-" and "Above" in nd.children and "Below" in nd.children:
            is_frac.add(by_sid[nd.sid].strokes)
        for c in nd.children.values():
            walk(c)
    walk(tree)
    for b in range(n):
        if not _flat_bar(es, b, 0.8) or (b,) in is_frac or _single_logp(sysm, pool, b, "-") < np.log(0.02):
            continue
        B = es.strokes[b].bbox
        cy, m = (B[1] + B[3]) / 2, 0.1 * (B[2] - B[0])
        above, below = [], []
        for k in range(n):
            s = es.strokes[k]
            if k == b or s is None:
                continue
            cx = (s.bbox[0] + s.bbox[2]) / 2
            if not (B[0] - m <= cx <= B[2] + m):
                continue
            if s.bbox[3] <= cy + 0.1 and cy - s.bbox[3] < 1.5:
                above.append(k)
            elif s.bbox[1] >= cy - 0.1 and s.bbox[1] - cy < 1.5:
                below.append(k)
        if not above or not below:
            continue
        A_, B_ = set(above), set(below)
        forbid = lambda S, A_=A_, B_=B_, b=b: (b in S and len(S) > 1) or (bool(A_ & set(S)) and bool(B_ & set(S)))
        out.append(Constraint("frac", f"stroke {b}: bar with {len(above)} strokes above and {len(below)} below",
                              [((b,), "-")], forbid))
    return out


OPS = {"equal": unapply_equal, "frac": unapply_frac}


def feedback(sysm, es, pool, best, stats, max_constraints: int = 6):
    """Apply the unapply operators of the current best interpretation; -> possibly improved interpretation."""
    log = []
    for _round in range(2):
        cons = [c for op in sysm.inverse for c in OPS[op](sysm, es, pool, best)][:max_constraints]
        improved = False
        for con in cons:
            extra = [S for S, _ in con.forced if S not in pool["index"]]
            p2 = sysm.score_candidates(es, extra) if extra else pool
            forced = [p2["index"][S] for S, _ in con.forced]
            labels = {p2["index"][S]: lab for S, lab in con.forced if lab}
            forbidden = (lambda c, p2=p2, con=con: con.forbid(p2["cands"][c])) if con.forbid else None
            segs, _ = sysm.segmentations(es, p2, forced=forced, forbidden=forbidden, labels=labels)
            alts = [a for seg in segs for a in sysm._parse(seg)]
            entry = {"op": con.op, "why": con.why, "new_support": bool(extra), "feasible": len(alts),
                     "energy_before": float(best["total"]), "accepted": False}
            if alts:
                alt = max(alts, key=lambda a: a["total"])
                entry["energy_after"] = float(alt["total"])
                if alt["total"] > best["total"] + sysm.inverse_margin:
                    entry["accepted"] = True
                    entry["modification"] = {"before": sorted((s.strokes, s.label) for s in best["syms"]
                                                              if set(s.strokes) & {i for S, _ in con.forced for i in S}),
                                             "after": sorted((S, lab) for S, lab in con.forced)}
                    best, pool, improved = alt, p2, True
            log.append(entry)
            if improved:
                break
        if not improved:
            break
    stats["inverse"] = log
    return best
