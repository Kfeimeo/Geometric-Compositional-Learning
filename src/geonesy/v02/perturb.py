"""Segmentation perturbations with provenance (Experiment H).

Every function returns a ``Variant``: the perturbed primitive summary plus
``members[new_stroke] = tuple(original stroke indices)`` (evidence mapping),
whether the geometry is exactly preserved, and the transform parameters.
Two injection levels:
  * summary level (H-A): exact operations on fitted primitives, no refit;
  * raw level (H-B): operate on raw ink points, then refit (``summarise``).
Negative controls change the geometry on purpose (uses ground truth ONLY to
choose what to damage; the recogniser never sees it).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..data.inkml import InkInput
from ..recognition.summary import ExprSummary, StrokeSummary, summarise
from . import geom as G


@dataclass
class Variant:
    es: ExprSummary
    members: list                    # new stroke index -> tuple of original stroke indices
    name: str
    exact: bool                      # geometry (point set) preserved exactly by construction
    level: str                       # "summary" | "raw" | "control"
    info: dict = field(default_factory=dict)

    def map_group(self, idx) -> tuple:
        s = set(idx)
        return tuple(i for i, m in enumerate(self.members) if m and set(m) <= s)


def _mk(es, strokes, members, name, exact, level, **info):
    return Variant(ExprSummary(es.unit, es.origin, strokes, tuple(range(len(strokes)))), members, name, exact, level, info)


def _cuts(k, mode, rng):
    if mode == "random":
        c = np.sort(rng.uniform(0.05, 0.95, k - 1))
        return np.concatenate([[0.0], c, [1.0]])
    return np.linspace(0, 1, k + 1)


def identity(es):
    return _mk(es, list(es.strokes), [(i,) for i in range(len(es.strokes))], "identity", True, "summary")


def sub_prims(es, k: int, mode: str = "uniform", rng=None):
    """H1: cut every primitive into k exact slices (uniform in parameter, random, or uniform in arc length)."""
    out = []
    for s in es.strokes:
        if s is None:
            out.append(None); continue
        prims = []
        for p in s.prims:
            if p.kind == G.DOT or p.length < 1e-6:
                prims.append(p); continue
            c = _cuts(k, mode, rng)
            if mode == "arclen":
                c = G.arclen_to_param(p.kind, p.params, c)
            prims.extend(G.slice_prim(p, a, b) for a, b in zip(c[:-1], c[1:]) if b - a > 1e-9)
        out.append(G.stroke_from_prims(prims, s))
    return _mk(es, out, [(i,) for i in range(len(out))], f"sub_prims_k{k}_{mode}", True, "summary", k=k, mode=mode)


def split_strokes(es, k: int, rng=None, mode="uniform"):
    """H2 (exact): cut every stroke into k strokes at arc-length fractions; primitives are sliced exactly."""
    out, mem = [], []
    for i, s in enumerate(es.strokes):
        if s is None or all(p.kind == G.DOT for p in s.prims):
            out.append(s); mem.append((i,)); continue
        L = np.array([p.length for p in s.prims])
        cum = np.concatenate([[0], np.cumsum(L)])
        cuts = _cuts(k, mode, rng) * cum[-1]
        for a, b in zip(cuts[:-1], cuts[1:]):
            prims = []
            for j, p in enumerate(s.prims):
                lo, hi = max(a, cum[j]), min(b, cum[j + 1])
                if hi - lo <= 1e-9 * max(cum[-1], 1e-9):
                    continue
                fa, fb = (lo - cum[j]) / L[j], (hi - cum[j]) / L[j]
                if fa <= 1e-12 and fb >= 1 - 1e-12:
                    prims.append(p)
                else:
                    ta, tb = G.arclen_to_param(p.kind, p.params, [fa, fb])
                    prims.append(G.slice_prim(p, float(ta), float(tb)))
            if prims:
                out.append(G.stroke_from_prims(prims, s)); mem.append((i,))
    return _mk(es, out, mem, f"split_strokes_k{k}_exact", True, "summary", k=k)


def reverse(es, which: str = "all", rng=None):
    """H4: reverse stroke direction (exact: same point set)."""
    n = len(es.strokes)
    if which == "all":
        sel = set(range(n))
    elif which == "one":
        sel = {int(rng.integers(n))}
    else:
        sel = {i for i in range(n) if rng.random() < 0.5}
    out = [s if (s is None or i not in sel) else G.stroke_from_prims([G.reverse_prim(p) for p in s.prims[::-1]], s)
           for i, s in enumerate(es.strokes)]
    return _mk(es, out, [(i,) for i in range(n)], f"reverse_{which}", True, "summary", n_reversed=len(sel))


def permutation(es, mode: str, rng=None):
    n = len(es.strokes)
    perm = list(range(n))
    if mode == "adjacent" and n > 1:
        i = int(rng.integers(n - 1)); perm[i], perm[i + 1] = perm[i + 1], perm[i]
    elif mode == "local":
        for a in range(0, n, 3):
            blk = perm[a:a + 3]; rng.shuffle(blk); perm[a:a + 3] = blk
    elif mode == "global":
        perm = [int(x) for x in rng.permutation(n)]
    elif mode == "dots_bars_last":           # delayed strokes: dots and single short flat segments go last
        def late(s):
            if s is None:
                return False
            if all(p.kind == G.DOT for p in s.prims):
                return True
            w, h = s.bbox[2] - s.bbox[0], s.bbox[3] - s.bbox[1]
            return len(s.prims) == 1 and s.prims[0].kind == G.SEG and h < 0.25 * max(w, 1e-9)
        perm = [i for i in range(n) if not late(es.strokes[i])] + [i for i in range(n) if late(es.strokes[i])]
    return perm


def permute(es, mode: str, rng=None):
    """H5: stroke order permutation (exact: fits are per stroke and the unit is order-free)."""
    perm = permutation(es, mode, rng)
    disp = float(np.mean(np.abs(np.array(perm) - np.arange(len(perm))))) if perm else 0.0
    return _mk(es, [es.strokes[i] for i in perm], [(i,) for i in perm], f"permute_{mode}", True, "summary",
               mean_displacement=disp, moved=int(sum(i != j for j, i in enumerate(perm))))


def merge_within(es, groups, rng=None):
    """H6 exact: remove the pen lift between consecutive strokes of the same (ground-truth) symbol by
    concatenating their primitive lists; no bridge is added, the point set is unchanged."""
    owner = {i: g for g, idx in enumerate(groups) for i in idx}
    out, mem, i, n, k = [], [], 0, len(es.strokes), 0
    while i < n:
        s = es.strokes[i]
        if (s is not None and i + 1 < n and es.strokes[i + 1] is not None and i in owner
                and owner.get(i + 1) == owner[i]):
            out.append(G.stroke_from_prims(list(s.prims) + list(es.strokes[i + 1].prims), s)); mem.append((i, i + 1))
            i += 2; k += 1
        else:
            out.append(s); mem.append((i,)); i += 1
    return _mk(es, out, mem, "merge_exact", True, "summary", n_merged=k)


def _to_bezier(p):
    if p.kind == G.SEG:
        A, B = np.asarray(p.params[0], float)[:2], np.asarray(p.params[1], float)[:2]
        return G.make_prim(G.BEZ, (np.stack([A, A + (B - A) / 3, A + 2 * (B - A) / 3, B]),), p.rms), 0.0
    if p.kind == G.ARC and abs(p.params[3]) <= np.pi / 2 + 1e-9:
        e, d, _ = G.ev(p.kind, p.params, [0.0, 1.0])
        kq = 4.0 / 3.0 * np.tan(abs(p.params[3]) / 4) / max(abs(p.params[3]), 1e-12)
        P = np.stack([e[0], e[0] + kq * d[0], e[1] - kq * d[1], e[1]])
        q = G.make_prim(G.BEZ, (P,), p.rms)
        err = float(np.abs(np.linalg.norm(G.dense(G.BEZ, (P,), 33) - np.asarray(p.params[0], float)[:2], axis=1)
                           - abs(p.params[1])).max())
        return q, err
    return p, 0.0


def substitute(es, mode: str = "seg2bez", rng=None):
    """H7: equivalent primitive substitution. seg2bez is exact (degenerate cubic); arc2bez is the
    standard cubic approximation of arcs <= 90 deg (radial error recorded, typ. < 3e-4 R)."""
    out, worst, n = [], 0.0, 0
    for s in es.strokes:
        if s is None:
            out.append(None); continue
        prims = []
        for p in s.prims:
            if (mode == "seg2bez" and p.kind == G.SEG) or (mode == "arc2bez" and p.kind == G.ARC):
                q, e = _to_bezier(p); worst = max(worst, e); n += q is not p
                prims.append(q)
            else:
                prims.append(p)
        out.append(G.stroke_from_prims(prims, s))
    return _mk(es, out, [(i,) for i in range(len(out))], f"substitute_{mode}", mode == "seg2bez", "summary",
               n_substituted=n, max_radial_error=worst)


def duplicate(es, rng=None, p: float = 0.3):
    """H8: retrace – a reversed copy of a stroke is inserted right after it (point set unchanged, length doubled)."""
    out, mem = [], []
    for i, s in enumerate(es.strokes):
        out.append(s); mem.append((i,))
        if s is not None and rng.random() < p:
            out.append(G.stroke_from_prims([G.reverse_prim(q) for q in s.prims[::-1]], s)); mem.append((i,))
    return _mk(es, out, mem, "duplicate_retrace", True, "summary", n_dup=len(out) - len(es.strokes))


# ---------------------------------------------------------------- raw level
def _arcpos(P):
    return np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])


def _resample(P, n):
    s = _arcpos(P)
    if len(P) < 2 or s[-1] <= 0:
        return P.copy()
    u = np.linspace(0, s[-1], n)
    return np.stack([np.interp(u, s, P[:, 0]), np.interp(u, s, P[:, 1])], 1)


def raw_variant(ink: InkInput, kind: str, rng=None, fit_cfg=None, **kw):
    """H2-refit / H3 / H4-refit / H6-inexact on raw ink -> refit -> Variant (es0 not needed)."""
    from ..geometry.fitting import FitConfig
    strokes, mem = [], []
    S = [np.asarray(s, float)[:, :2] for s in ink.strokes]
    if kind == "split":
        k = kw["k"]
        for i, P in enumerate(S):
            s = _arcpos(P) if len(P) else np.zeros(1)
            if len(P) < 2 * k or s[-1] <= 0:
                strokes.append(P); mem.append((i,)); continue
            cuts = np.searchsorted(s, np.linspace(0, s[-1], k + 1)[1:-1])
            cuts = sorted(set(int(c) for c in cuts if 0 < c < len(P) - 1))
            for a, b in zip([0] + cuts, cuts + [len(P) - 1]):
                strokes.append(P[a:b + 1]); mem.append((i,))
    elif kind == "resample":
        for i, P in enumerate(S):
            strokes.append(_resample(P, max(2, int(round(len(P) * kw["factor"])))) if len(P) > 1 else P); mem.append((i,))
    elif kind == "reverse":
        for i, P in enumerate(S):
            strokes.append(P[::-1].copy()); mem.append((i,))
    elif kind == "permute":
        perm = kw["perm"]
        strokes, mem = [S[i] for i in perm], [(i,) for i in perm]
    elif kind == "merge":                     # inexact: pen stays down between the two strokes (adds a bridge)
        owner = {i: g for g, idx in enumerate(kw["groups"]) for i in idx}
        i = 0
        while i < len(S):
            if i + 1 < len(S) and len(S[i]) and len(S[i + 1]) and i in owner and owner.get(i + 1) == owner[i]:
                strokes.append(np.concatenate([S[i], S[i + 1]])); mem.append((i, i + 1)); i += 2
            else:
                strokes.append(S[i]); mem.append((i,)); i += 1
    else:
        raise ValueError(kind)
    ink2 = InkInput(tuple(strokes), tuple(str(i) for i in range(len(strokes))))
    es = summarise(ink2, fit_cfg or FitConfig())
    name = f"raw_{kind}" + "".join(f"_{k}{v}" for k, v in kw.items() if k in ("k", "factor"))
    return Variant(es, mem, name, False, "raw", {k: v for k, v in kw.items() if k in ("k", "factor")})


# ---------------------------------------------------------------- negative controls
def _shift_prim(p, d):
    d = np.asarray(d, float)
    if p.kind == G.SEG:
        pr = (np.asarray(p.params[0], float)[:2] + d, np.asarray(p.params[1], float)[:2] + d)
    elif p.kind == G.ARC:
        pr = (np.asarray(p.params[0], float)[:2] + d,) + tuple(p.params[1:])
    else:
        pr = (np.asarray(p.params[0], float)[..., :2] + d,)
    q = G.make_prim(p.kind, pr, p.rms) if p.kind != G.DOT else type(p)(p.kind, p.pts + d, 0.0, 0.0, p.rms, pr)
    return q


def control(es, kind: str, gt, edges=None, rng=None):
    """H10 negative controls. gt: list of (label, stroke idx tuple, id); edges: [(parent id, child id, rel)].
    Returns None when the expression has no applicable site."""
    n = len(es.strokes)
    strokes = list(es.strokes)
    drop, hit = set(), 0
    if kind in ("del_plus_bar", "del_eq_bar"):
        lab = "+" if kind == "del_plus_bar" else "="
        for l, idx, _ in gt:
            if l == lab and len(idx) >= 2:
                drop.add(idx[-1]); hit += 1
    elif kind == "del_frac_bar":
        kids = {}
        for p, c, r in edges or ():
            kids.setdefault(p, set()).add(r)
        for l, idx, h in gt:
            if l == "-" and {"Above", "Below"} <= kids.get(h, set()):
                drop.update(idx); hit += 1
    elif kind == "open_closed":
        for l, idx, _ in gt:
            if l in ("0", "o", "O") and len(idx) == 1 and strokes[idx[0]] is not None:
                v = split_strokes(ExprSummary(es.unit, es.origin, [strokes[idx[0]]]), 3)
                keep = [p for s in v.es.strokes[:2] for p in s.prims]
                strokes[idx[0]] = G.stroke_from_prims(keep, strokes[idx[0]]); hit += 1
    elif kind == "sup_to_baseline":
        by = {h: idx for _, idx, h in gt}
        kids = {}
        for p, c, r in edges or ():
            kids.setdefault(p, []).append((c, r))
        from ..recognition.summary import group_bbox
        for p, c, r in edges or ():
            if r != "Sup" or p not in by or c not in by:
                continue
            sub, stack = [], [c]
            while stack:
                x = stack.pop(); sub.append(x); stack.extend(k for k, _ in kids.get(x, ()))
            idx = [i for x in sub if x in by for i in by[x]]
            dy = group_bbox(es, by[p])[3] - group_bbox(es, idx)[3]
            for i in idx:
                strokes[i] = G.stroke_from_prims([_shift_prim(q, (0.0, dy)) for q in strokes[i].prims], strokes[i])
            hit += 1
    else:
        raise ValueError(kind)
    if not hit:
        return None
    keep = [i for i in range(n) if i not in drop]
    return Variant(ExprSummary(es.unit, es.origin, [strokes[i] for i in keep], tuple(range(len(keep)))),
                   [(i,) for i in keep], f"control_{kind}", False, "control", {"sites": hit})


# ---------------------------------------------------------------- geometry error
def _polys(es):
    """dense polylines (65 pts / primitive) as a segment soup + isolated points, in es units."""
    A, B = [], []
    for st in es.strokes:
        if st is None:
            continue
        for p in st.prims:
            q = G.dense(p.kind, p.params, 65) if p.kind else np.repeat(np.asarray(p.params[0], float)[None, :2], 2, 0)
            A.append(q[:-1]); B.append(q[1:])
    return (np.concatenate(A), np.concatenate(B)) if A else (np.zeros((0, 2)), np.zeros((0, 2)))


def _pt_seg(P, A, B):
    from scipy.spatial import cKDTree
    k = min(4, len(A))
    _, j = cKDTree((A + B) / 2).query(P, k=k)
    j = j.reshape(len(P), k)
    a, b = A[j], B[j]
    ab = b - a
    t = np.clip(((P[:, None] - a) * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-300), 0, 1)
    return np.linalg.norm(P[:, None] - (a + t[..., None] * ab), axis=-1).min(1)


def geometry_error(es_a, es_b) -> dict:
    """Symmetric Chamfer / Hausdorff distance between the two centerline geometries (point-to-polyline,
    polyline step = 1/64 primitive), in units of es_a.  Raw-level variants are mapped through their own
    unit/origin.  Discretisation floor ~1e-5 units."""
    Aa, Ab = _polys(es_a)
    Ba, Bb = _polys(es_b)
    if not len(Aa) or not len(Ba):
        return {"chamfer": float("nan"), "hausdorff": float("nan")}
    f = lambda X: (X * es_b.unit + es_b.origin - es_a.origin) / es_a.unit
    Ba, Bb = f(Ba), f(Bb)
    da = _pt_seg(np.concatenate([Aa[::4], Ab[-1:]]), Ba, Bb)
    db = _pt_seg(np.concatenate([Ba[::4], Bb[-1:]]), Aa, Ab)
    return {"chamfer": float((da.mean() + db.mean()) / 2), "hausdorff": float(max(da.max(), db.max()))}
