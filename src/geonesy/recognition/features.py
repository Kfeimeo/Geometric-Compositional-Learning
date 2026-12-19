"""Explicit geometric feature vector of a symbol hypothesis (= ordered group
of strokes, each a sequence of fitted primitives).

Every coordinate has a name and a geometric meaning (see ``FEATURE_NAMES``);
nothing is learned here.  Invariances are explicit:
  translation: yes (bbox centre);  scale: yes (max bbox side) – the absolute
  size relative to the expression unit is kept as 2 separate features;
  rotation: NO (6/9, +/x must stay distinct);  stroke width: n/a (unknown);
  direction/order: NOT invariant in the trajectory block (handled by the
  mixture components of the classifier), invariant in zoning blocks.
"""
from __future__ import annotations

import numpy as np

from .summary import K_SAMPLES, ExprSummary

N_TRAJ = 12


def _names():
    n = [f"n_strokes=={k}" for k in (1, 2, 3)] + ["n_strokes>=4"]
    n += ["n_dot", "n_seg", "n_arc", "n_bez", "n_prims"]
    n += ["aspect_w/(w+h)", "log_len/size", "log_w_units", "log_h_units"]
    n += [f"zone{r}{c}_dir{d}" for r in range(3) for c in range(3) for d in range(4)]
    n += [f"dir8_{d}" for d in range(8)]
    n += ["first_start_x", "first_start_y", "first_end_x", "first_end_y",
          "last_start_x", "last_start_y", "last_end_x", "last_end_y"]
    n += ["signed_turning/2pi", "abs_turning/2pi", "min_closure", "frac_len_curved", "frac_len_first_stroke"]
    n += [f"traj{i}_{a}" for i in range(N_TRAJ) for a in "xy"]
    n += [f"dens{r}{c}" for r in range(4) for c in range(4)]
    return n


FEATURE_NAMES = _names()
DIM = len(FEATURE_NAMES)


def symbol_features(es: ExprSummary, idx) -> np.ndarray:
    strokes = [es.strokes[i] for i in idx if es.strokes[i] is not None]
    f = np.zeros(DIM)
    if not strokes:
        return f
    prims = [p for s in strokes for p in s.prims]
    P = np.stack([p.pts for p in prims])                       # (m, K, 2)
    x0, y0 = P[..., 0].min(), P[..., 1].min()
    x1, y1 = P[..., 0].max(), P[..., 1].max()
    w, h = x1 - x0, y1 - y0
    size = max(w, h, 1e-3)
    C = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    Pn = (P - C) / size                                        # in [-.5,.5]^2
    L = np.array([p.length for p in prims])
    Ltot = max(L.sum(), 1e-6)
    o = 0
    ns = len(strokes)
    f[o + min(ns, 4) - 1] = 1; o += 4
    for k in range(4):
        f[o + k] = min(sum(1 for p in prims if p.kind == k), 4) / 4.0
    f[o + 4] = min(len(prims), 8) / 8.0; o += 5
    f[o] = w / (w + h) if w + h > 0 else 0.5
    f[o + 1] = np.log(Ltot / size + 1e-3)
    f[o + 2] = np.log(max(w, 0.02)); f[o + 3] = np.log(max(h, 0.02)); o += 4
    # sub-segment midpoints, directions and weights
    d = Pn[:, 1:] - Pn[:, :-1]                                  # (m, K-1, 2)
    mid = (Pn[:, 1:] + Pn[:, :-1]) / 2
    wgt = np.repeat((L / (K_SAMPLES - 1))[:, None], K_SAMPLES - 1, 1) / Ltot
    isdot = np.array([p.kind == 0 for p in prims])
    ang = np.arctan2(d[..., 1], d[..., 0])
    # 3x3 zoning x 4 unoriented directions (soft angular binning)
    cell = np.clip(((mid + 0.5) * 3).astype(int), 0, 2)
    a4 = (ang % np.pi) / (np.pi / 4)
    lo = np.floor(a4).astype(int) % 4
    fr = a4 - np.floor(a4)
    zz = np.zeros((3, 3, 4))
    valid = ~np.repeat(isdot[:, None], K_SAMPLES - 1, 1)
    np.add.at(zz, (cell[..., 1][valid], cell[..., 0][valid], lo[valid]), (wgt * (1 - fr))[valid])
    np.add.at(zz, (cell[..., 1][valid], cell[..., 0][valid], (lo[valid] + 1) % 4), (wgt * fr)[valid])
    f[o:o + 36] = zz.ravel(); o += 36
    a8 = (ang % (2 * np.pi)) / (np.pi / 4)
    lo8 = np.floor(a8).astype(int) % 8
    fr8 = a8 - np.floor(a8)
    h8 = np.zeros(8)
    np.add.at(h8, lo8[valid], (wgt * (1 - fr8))[valid])
    np.add.at(h8, (lo8[valid] + 1) % 8, (wgt * fr8)[valid])
    f[o:o + 8] = h8; o += 8
    def ends(s):
        a = (s.prims[0].pts[0] - C) / size
        b = (s.prims[-1].pts[-1] - C) / size
        return a, b
    a, b = ends(strokes[0]); f[o:o + 2] = a; f[o + 2:o + 4] = b
    a2, b2 = ends(strokes[-1]); f[o + 4:o + 6] = a2; f[o + 6:o + 8] = b2; o += 8
    turn = np.array([p.turning for p in prims])
    f[o] = turn.sum() / (2 * np.pi); f[o + 1] = np.abs(turn).sum() / (2 * np.pi)
    f[o + 2] = min(np.linalg.norm(np.subtract(*ends(s))) for s in strokes)
    f[o + 3] = L[[p.kind >= 2 for p in prims]].sum() / Ltot
    f[o + 4] = sum(p.length for p in strokes[0].prims) / Ltot; o += 5
    # arc-length aligned trajectory over the concatenated primitives (pen-up skipped)
    seglen = np.repeat((L / (K_SAMPLES - 1))[:, None], K_SAMPLES - 1, 1).ravel()
    cum = np.concatenate([[0.0], np.cumsum(seglen)])
    A_, B_ = Pn[:, :-1].reshape(-1, 2), Pn[:, 1:].reshape(-1, 2)
    s = np.linspace(0, cum[-1], N_TRAJ)
    j = np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(seglen) - 1)
    u = np.where(seglen[j] > 0, (s - cum[j]) / np.maximum(seglen[j], 1e-12), 0.0)[:, None]
    f[o:o + 2 * N_TRAJ] = (A_[j] + u * (B_[j] - A_[j])).ravel(); o += 2 * N_TRAJ
    dens = np.zeros((4, 4))
    c4 = np.clip(((mid + 0.5) * 4).astype(int), 0, 3)
    wd = np.where(valid, wgt, 0.0)
    np.add.at(dens, (c4[..., 1], c4[..., 0]), wd)
    if isdot.any():
        cd = np.clip(((Pn[isdot, 0] + 0.5) * 4).astype(int), 0, 3)
        np.add.at(dens, (cd[:, 1], cd[:, 0]), 0.05)
    f[o:o + 16] = dens.ravel()
    return f
