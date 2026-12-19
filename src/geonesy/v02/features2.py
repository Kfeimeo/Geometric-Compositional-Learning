"""Segmentation-invariant symbol features (Stage II).

Blocks (all named, nothing learned):
  I  additive integral statistics  – line integrals over the centerline measure ds; additive under
     Slice, invariant to primitive/stroke subdivision, direction, stroke order, parameter speed.
  T  canonical topology            – graph of the merged geometry with degree-2 vertices ignored.
  R  region features               – raster of the merged geometry (artificial pen width).
  D  temporal auxiliary evidence   – the order/direction dependent coordinates of the v0.1 vector.
"""
from __future__ import annotations

import numpy as np

from ..recognition import features as F1
from ..recognition.summary import ExprSummary
from . import geom as G

_CACHE: dict = {}


def expr_nodes(es: ExprSummary) -> list:
    """per stroke: list[PrimNodes] (cached per ExprSummary object)."""
    hit = _CACHE.get(id(es))
    if hit is not None and hit[0] is es:
        return hit[1]
    out = [None if s is None else [G.prim_nodes(p.kind, p.params) for p in s.prims] for s in es.strokes]
    if len(_CACHE) > 256:
        _CACHE.clear()
    _CACHE[id(es)] = (es, out)
    return out


# ----------------------------------------------------------------------------- topology
def _seg_intersections(A0, A1, B0, B1):
    """all proper intersections between segment sets -> (ia, ib, ta, tb) with ta,tb in [0,1)."""
    r, s = (A1 - A0)[:, None], (B1 - B0)[None]
    den = r[..., 0] * s[..., 1] - r[..., 1] * s[..., 0]
    qp = B0[None] - A0[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (qp[..., 0] * s[..., 1] - qp[..., 1] * s[..., 0]) / den
        u = (qp[..., 0] * r[..., 1] - qp[..., 1] * r[..., 0]) / den
    ok = (np.abs(den) > 1e-14) & (t >= 0) & (t < 1) & (u >= 0) & (u < 1)
    ia, ib = np.nonzero(ok)
    return ia, ib, t[ia, ib], u[ia, ib]


class _UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def canonical_paths(polys: list, step: float = 0.04) -> list:
    """Dissolve degree-2 exact joins: polylines that share an end point with exactly one other end are
    concatenated into maximal paths, then resampled at a fixed arc-length step.  The result does not
    depend on how a path was cut into primitives or strokes (up to chord error of the input polylines)."""
    m = len(polys)
    ends = np.array([p[0] for p in polys] + [p[-1] for p in polys])
    De = np.linalg.norm(ends[:, None] - ends[None], axis=-1) < 1e-7
    np.fill_diagonal(De, False)
    partner = {int(a): int(np.nonzero(De[a])[0][0]) for a in range(2 * m) if De[a].sum() == 1}
    partner = {a: b for a, b in partner.items() if partner.get(b) == a and a % m != b % m}
    used, out = [False] * m, []
    def walk(i, end):                     # leave polyline i through ``end`` (0 start / 1 end)
        chain = []
        while True:
            nxt = partner.get(end * m + i)
            if nxt is None or used[nxt % m]:
                return chain
            i, e_in = nxt % m, nxt // m
            used[i] = True
            chain.append(polys[i] if e_in == 0 else polys[i][::-1])
            end = 1 - e_in
    for i in range(m):
        if used[i]:
            continue
        used[i] = True
        fwd = walk(i, 1)
        bwd = walk(i, 0)
        parts = [q[::-1] for q in bwd[::-1]] + [polys[i]] + fwd
        P = np.concatenate([parts[0]] + [q[1:] for q in parts[1:]])
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        n = int(np.clip(np.ceil(s[-1] / step), 8, 128)) + 1
        u = np.linspace(0, s[-1], n)
        Q = np.stack([np.interp(u, s, P[:, 0]), np.interp(u, s, P[:, 1])], 1)
        if (Q[0, 0], Q[0, 1]) > (Q[-1, 0], Q[-1, 1]):       # canonical orientation
            Q = Q[::-1]
        out.append(Q)
    out.sort(key=lambda Q: (Q[0, 0], Q[0, 1], Q[-1, 0], Q[-1, 1]))
    return out


def stroke_graph(polys: list, tol: float, n_dots: int = 0, merge: bool = True) -> dict:
    """Graph of a set of polylines.  Vertices = path ends, crossings and end-to-interior contacts,
    clustered within ``tol``; edges = path pieces between consecutive vertices.  With ``merge`` the
    polylines are first canonicalised (``canonical_paths``), so cutting a path does not change the
    result; counts ignore degree-2 vertices by construction."""
    tol = max(tol, 1e-7)
    if merge and polys:
        polys = canonical_paths(polys)
    m = len(polys)
    if m == 0:
        return {"components": n_dots, "cycle_rank": 0, "endpoints": 0, "junctions": 0, "crossings": 0,
                "end_xy": np.zeros((0, 2)), "junc_xy": np.zeros((0, 2)), "deg2": []}
    Ks = [len(p) - 1 for p in polys]
    S0 = np.concatenate([p[:-1] for p in polys])
    S1 = np.concatenate([p[1:] for p in polys])
    pid = np.repeat(np.arange(m), Ks)
    loc = np.concatenate([np.arange(k) for k in Ks])
    ends = np.array([p[0] for p in polys] + [p[-1] for p in polys])   # vertex i: start of i, m+i: end of i
    verts = [e for e in ends]
    cuts = [[(0.0, i), (float(Ks[i]), m + i)] for i in range(m)]
    ia, ib, ta, tb = _seg_intersections(S0, S1, S0, S1)
    keep = (ia < ib) & ~((pid[ia] == pid[ib]) & (np.abs(loc[ia] - loc[ib]) <= 1))
    for a, b, t, u in zip(ia[keep], ib[keep], ta[keep], tb[keep]):
        x = S0[a] + t * (S1[a] - S0[a])
        if np.linalg.norm(ends - x, axis=1).min() < tol:
            continue                                       # handled by the endpoint logic below
        verts.append(x)
        cuts[pid[a]].append((loc[a] + t, len(verts) - 1))
        cuts[pid[b]].append((loc[b] + u, len(verts) - 1))
    d = S1 - S0
    dd = np.maximum((d * d).sum(1), 1e-300)
    seglen = np.sqrt(dd)
    for v in range(2 * m):
        e, j, atend = ends[v], v % m, v >= m
        t = np.clip(((e - S0) * d).sum(1) / dd, 0, 1)
        dist = np.linalg.norm(S0 + t[:, None] * d - e, axis=1)
        own = np.nonzero(pid == j)[0]                      # exclude the neighbourhood of e on its own path
        L = seglen[own]
        arc = np.cumsum(L[::-1])[::-1] - L if atend else np.cumsum(L) - L
        dist[own[arc < 4 * tol]] = np.inf
        for i in range(m):
            sel = np.nonzero(pid == i)[0]
            k = sel[np.argmin(dist[sel])]
            if dist[k] >= tol:
                continue
            x = S0[k] + t[k] * d[k]
            if min(np.linalg.norm(ends[i] - x), np.linalg.norm(ends[m + i] - x)) < tol:
                continue                                   # end-to-end: clustering below links them
            verts.append(x)
            cuts[i].append((loc[k] + t[k], len(verts) - 1))
    V = np.array(verts)
    uf = _UF(len(V))
    D = np.linalg.norm(V[:, None] - V[None], axis=-1) < tol
    for a, b in zip(*np.nonzero(np.triu(D, 1))):
        uf.union(int(a), int(b))
    edges, o = [], 0
    for i in range(m):
        cum = np.concatenate([[0], np.cumsum(seglen[o:o + Ks[i]])]); o += Ks[i]
        cs = sorted(cuts[i])
        for (pa, va), (pb, vb) in zip(cs[:-1], cs[1:]):
            ca, cb = uf.find(va), uf.find(vb)
            ell = np.interp(pb, np.arange(Ks[i] + 1), cum) - np.interp(pa, np.arange(Ks[i] + 1), cum)
            if ca == cb and ell < 3 * tol:
                continue
            edges.append((ca, cb))
    deg, comp = {}, _UF(len(V))
    for a, b in edges:
        deg[a] = deg.get(a, 0) + 1
        deg[b] = deg.get(b, 0) + 1
        comp.union(a, b)
    nv = len(deg)
    ncomp = len({comp.find(a) for a in deg})
    members, allm = {}, {}
    for v in range(len(V)):
        allm.setdefault(uf.find(v), []).append(v)
        if v < 2 * m:
            members.setdefault(uf.find(v), []).append(v)
    cen = lambda c: V[allm[c]].mean(0)
    return {"components": ncomp + n_dots, "cycle_rank": len(edges) - nv + ncomp,
            "endpoints": sum(1 for v in deg.values() if v == 1),
            "junctions": sum(1 for v in deg.values() if v >= 3),
            "crossings": sum(1 for v in deg.values() if v >= 4),
            "end_xy": np.array([cen(c) for c, v in deg.items() if v == 1]).reshape(-1, 2),
            "junc_xy": np.array([cen(c) for c, v in deg.items() if v >= 3]).reshape(-1, 2),
            "deg2": [mm for c, mm in members.items() if deg.get(c) == 2 and len(mm) == 2 and len(allm[c]) == 2]}


# ----------------------------------------------------------------------------- blocks
def _names():
    I = ["aspect_w/(w+h)", "log_len/size", "log_w_units", "log_h_units", "centroid_x", "centroid_y",
         "cov_xx", "cov_yy", "cov_xy", "radial_m4", "dir_c2", "dir_s2", "dir_c4", "dir_s4"]
    I += [f"dct{b}{a}_{h}" for b in range(4) for a in range(4) for h in ("len", "c2", "s2")][1:]
    I += ["abs_turning/2pi", "tv_x/size", "tv_y/size", "n_dots", "dot_x", "dot_y"]
    T = [f"{k}@{t}" for t in ("tight", "loose") for k in ("components", "cycle_rank", "endpoints", "junctions",
                                                           "crossings")]
    T += ["end_mean_x", "end_mean_y", "junc_mean_x", "junc_mean_y", "ends_TL", "ends_TR", "ends_BL", "ends_BR"]
    R = ["ink_area", "n_holes", "hole_area", "hole_x", "hole_y", "n_blobs", "mean_dt"]
    R += [f"hcross{i}" for i in range(5)] + [f"vcross{i}" for i in range(5)]
    R += [f"proj_x{i}" for i in range(6)] + [f"proj_y{i}" for i in range(6)]
    R += [f"occ{r}{c}" for r in range(5) for c in range(5)]
    return I, T, R


I_NAMES, T_NAMES, R_NAMES = _names()
D_NAMES = [n for n in F1.FEATURE_NAMES if n.startswith(("n_strokes", "dir8_", "first_", "last_", "traj"))
           or n in ("signed_turning/2pi", "frac_len_first_stroke")]
_D_IDX = [F1.FEATURE_NAMES.index(n) for n in D_NAMES]
BLOCKS = {"I": I_NAMES, "T": T_NAMES, "R": R_NAMES, "D": D_NAMES}
ALL_NAMES = [f"{b}:{n}" for b in "ITRD" for n in BLOCKS[b]]
SLICES, _o = {}, 0
for _b in "ITRD":
    SLICES[_b] = slice(_o, _o + len(BLOCKS[_b])); _o += len(BLOCKS[_b])
TOL_TIGHT, TOL_LOOSE, RASTER, PEN = 0.03, 0.10, 56, 3


def _collect(es, idx):
    nodes = expr_nodes(es)
    return [pn for i in idx if nodes[i] is not None for pn in nodes[i]]


def integral_block(N: list):
    f = np.zeros(len(I_NAMES))
    bb = np.array([n.bbox for n in N])
    x0, y0, x1, y1 = bb[:, 0].min(), bb[:, 1].min(), bb[:, 2].max(), bb[:, 3].max()
    w, h = x1 - x0, y1 - y0
    size = max(w, h, 1e-3)
    C = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    curves = [n for n in N if n.kind != G.DOT]
    dots = [n for n in N if n.kind == G.DOT]
    Ltot = sum(n.length for n in curves) / size
    f[0] = w / (w + h) if w + h > 0 else 0.5
    f[1] = np.log(Ltot + 1e-3)
    f[2], f[3] = np.log(max(w, 0.02)), np.log(max(h, 0.02))
    exact_graph = None
    if curves and Ltot > 0:
        X = (np.concatenate([n.X for n in curves]) - C) / size
        q = np.concatenate([n.w for n in curves])
        q = q / q.sum()
        phi = np.concatenate([n.phi for n in curves])
        mu = q @ X
        Z = X - mu
        f[4:6] = mu
        f[6], f[7], f[8] = q @ (Z[:, 0] ** 2), q @ (Z[:, 1] ** 2), q @ (Z[:, 0] * Z[:, 1])
        f[9] = (q @ ((Z * Z).sum(1) ** 2)) ** 0.25          # smooth (|Z| itself has a kink at the centroid)
        c2, s2 = np.cos(2 * phi), np.sin(2 * phi)
        f[10:14] = q @ c2, q @ s2, q @ np.cos(4 * phi), q @ np.sin(4 * phi)
        a = np.arange(4)[None] * np.pi
        cx, cy = np.cos(a * (X[:, :1] + 0.5)), np.cos(a * (X[:, 1:] + 0.5))
        base = np.stack([np.ones_like(c2), c2, s2], 1)
        f[14:61] = np.einsum("n,nb,na,nh->bah", q, cy, cx, base).ravel()[1:]
        # turning: smooth part + exterior angles at degree-2 joins (a tangent-continuous cut adds 0)
        turn = sum(n.absturn for n in curves)
        exact_graph = stroke_graph([(n.poly - C) / size for n in curves], 1e-6, len(dots), merge=False)
        m = len(curves)
        for va, vb in exact_graph["deg2"]:
            ta, tb = curves[va % m].tout[va // m], curves[vb % m].tout[vb // m]
            turn += np.pi - np.arccos(np.clip(ta @ tb, -1, 1))
        f[61] = turn / (2 * np.pi)
        f[62] = sum(n.tvx for n in curves) / size
        f[63] = sum(n.tvy for n in curves) / size
    if dots:
        f[64] = min(len(dots), 3) / 3.0
        f[65:67] = (np.mean([n.ends[0] for n in dots], 0) - C) / size
    return f, (C, size, curves, dots)


_PATHS: dict = {}


def ctx_paths(ctx) -> list:
    """canonical merged paths of a symbol in normalised coordinates (shared by topology and raster)."""
    hit = _PATHS.get(id(ctx))
    if hit is not None and hit[0] is ctx:
        return hit[1]
    C, size, curves, dots = ctx
    paths = canonical_paths([(n.poly - C) / size for n in curves]) if curves else []
    _PATHS.clear()
    _PATHS[id(ctx)] = (ctx, paths)
    return paths


def topo_block(ctx):
    C, size, curves, dots = ctx
    f = np.zeros(len(T_NAMES))
    paths = ctx_paths(ctx)
    g = None
    for k, tol in enumerate((TOL_TIGHT, TOL_LOOSE)):
        g = stroke_graph(paths, tol, len(dots), merge=False)
        f[5 * k:5 * k + 5] = [min(g[n], 4) / 4.0 for n in ("components", "cycle_rank", "endpoints", "junctions",
                                                           "crossings")]
    E, J = g["end_xy"], g["junc_xy"]
    if len(E):
        f[10:12] = E.mean(0)
        for q, (sx, sy) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1))):
            f[14 + q] = min(int(((E[:, 0] * sx > 0) & (E[:, 1] * sy > 0)).sum()), 2) / 2.0
    if len(J):
        f[12:14] = J.mean(0)
    return f


def raster(ctx, n: int = RASTER, pen: int = PEN) -> np.ndarray:
    """Binary image of the merged geometry (the pen width is an artificial rendering choice)."""
    from PIL import Image, ImageDraw
    C, size, curves, dots = ctx
    im = Image.new("L", (n, n), 0)
    dr = ImageDraw.Draw(im)
    sc = (n - 8) / 1.0
    to = lambda P: [tuple(v) for v in (np.round(P * sc * 4) / 4 + n / 2)]
    for q in ctx_paths(ctx):
        dr.line(to(q), fill=255, width=pen)
    for d in dots:
        x, y = to((d.ends[:1] - C) / size)[0]
        dr.ellipse([x - pen / 2, y - pen / 2, x + pen / 2, y + pen / 2], fill=255)
    return np.asarray(im) > 0


def region_block(ctx, pen: int = PEN):
    from scipy import ndimage as ndi
    f = np.zeros(len(R_NAMES))
    img = raster(ctx, RASTER, pen)
    n = RASTER
    tot = max(img.sum(), 1)
    f[0] = img.mean()
    lab, k = ndi.label(~img)
    border = set(lab[0]) | set(lab[-1]) | set(lab[:, 0]) | set(lab[:, -1])
    holes = [i for i in range(1, k + 1) if i not in border and (lab == i).sum() >= 6]
    hm = np.isin(lab, holes)
    f[1] = min(len(holes), 3) / 3.0
    f[2] = hm.mean()
    if hm.any():
        ys, xs = np.nonzero(hm)
        f[3], f[4] = xs.mean() / n - 0.5, ys.mean() / n - 0.5
    f[5] = min(ndi.label(img, structure=np.ones((3, 3)))[1], 4) / 4.0
    f[6] = ndi.distance_transform_edt(~img).mean() / n
    ys, xs = np.nonzero(img)
    if len(ys):
        y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
        runs = lambda v: int((np.diff(np.concatenate([[0], v.astype(int)])) == 1).sum())
        for i, fr in enumerate((0.1, 0.3, 0.5, 0.7, 0.9)):
            f[7 + i] = min(runs(img[int(round(y0 + fr * (y1 - y0)))]), 4) / 4.0
            f[12 + i] = min(runs(img[:, int(round(x0 + fr * (x1 - x0)))]), 4) / 4.0
    core = img[4:n - 4, 4:n - 4]
    f[17:23] = core.sum(0).reshape(6, -1).sum(1) / tot
    f[23:29] = core.sum(1).reshape(6, -1).sum(1) / tot
    occ = img[3:n - 3, 3:n - 3].reshape(5, 10, 5, 10).mean((1, 3))
    f[29:54] = occ.ravel()
    return f


def features_all(es: ExprSummary, idx, blocks: str = "ITRD", pen: int = PEN) -> np.ndarray:
    """Concatenation of the requested blocks, laid out as ALL_NAMES (unrequested blocks stay zero)."""
    out = np.zeros(len(ALL_NAMES))
    N = _collect(es, idx)
    if not N:
        return out
    fi, ctx = integral_block(N)
    if "I" in blocks:
        out[SLICES["I"]] = fi
    if "T" in blocks:
        out[SLICES["T"]] = topo_block(ctx)
    if "R" in blocks:
        out[SLICES["R"]] = region_block(ctx, pen)
    if "D" in blocks:
        out[SLICES["D"]] = F1.symbol_features(es, idx)[_D_IDX]
    return out


def columns(blocks: str) -> np.ndarray:
    return np.concatenate([np.arange(SLICES[b].start, SLICES[b].stop) for b in blocks])
