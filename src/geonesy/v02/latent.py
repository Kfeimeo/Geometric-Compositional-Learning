"""Stage III – symbol grouping as a latent variable.

* ``generate_candidates``: candidate supports from a spatial evidence graph (strokes = nodes, edge when
  the two strokes are spatially close) – connected stroke sets, not necessarily contiguous in time and
  not limited to 4 strokes; or the v0.1 time-contiguous generator with a configurable size limit.
* ``kbest_covers``: K-best segmentation = K-best exact cover of the stroke set by candidates (plus
  explicit "unexplained" strokes), by frontier beam search.  With time-contiguous candidates every state
  at frontier j covers exactly the prefix [0, j) and the search IS the v0.1 dynamic programme.
* time is soft evidence:  E_time(S) = lambda_t * log(1 + gap(S)),  gap(S) = span(S) - |S|.
No 2^n enumeration: every budget is explicit and every pruning event is counted.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field

import numpy as np

from ..recognition.dataset import near
from ..recognition.summary import ExprSummary


@dataclass
class CandConfig:
    mode: str = "spatial"            # "time" (v0.1 generator) | "spatial"
    max_strokes: int = 6
    gap: float = 0.6                 # bbox gate / adjacency threshold [unit] (same value as v0.1)
    max_time_gap: int | None = None  # hard limit on gap(S) (None = no temporal constraint at all)
    max_per_seed: int = 40
    max_total: int = 2500
    max_extent: float = 5.0          # bbox diagonal gate [unit]


def bbox_gap(a, b) -> float:
    return max(b[0] - a[2], a[0] - b[2], b[1] - a[3], a[1] - b[3], 0.0)


def evidence_graph(es: ExprSummary, gap: float):
    n = len(es.strokes)
    adj = [[] for _ in range(n)]
    for i in range(n):
        if es.strokes[i] is None:
            continue
        for j in range(i + 1, n):
            if es.strokes[j] is None:
                continue
            d = bbox_gap(es.strokes[i].bbox, es.strokes[j].bbox)
            if d <= gap:
                adj[i].append((j, d)); adj[j].append((i, d))
    return adj


def generate_candidates(es: ExprSummary, cfg: CandConfig):
    """-> (list of sorted stroke-index tuples, stats).  Every stroke is always a candidate on its own."""
    n = len(es.strokes)
    stats = {"pruned_size": 0, "pruned_budget_seed": 0, "pruned_budget_total": 0, "pruned_extent": 0,
             "pruned_time_gap": 0, "n_noncontiguous": 0}
    if cfg.mode == "time":
        out = []
        for i in range(n):
            if es.strokes[i] is None:
                continue
            for k in range(1, cfg.max_strokes + 1):
                idx = tuple(range(i, i + k))
                if i + k > n or any(es.strokes[j] is None for j in idx):
                    break
                if k > 1 and not near(es, idx, cfg.gap):
                    continue
                out.append(idx)
        stats["n"] = len(out)
        return out, stats
    adj = evidence_graph(es, cfg.gap)
    out, seen = [], set()
    for seed in range(n):
        if es.strokes[seed] is None:
            continue
        # best-first growth of connected sets whose smallest member is ``seed``; priority = total link length
        heap, cnt = [(0.0, (seed,))], 0
        local = {(seed,)}
        while heap:
            cost, S = heapq.heappop(heap)
            if cnt >= cfg.max_per_seed:
                stats["pruned_budget_seed"] += 1 + len(heap); break
            if len(out) >= cfg.max_total:
                stats["pruned_budget_total"] += 1 + len(heap); break
            if S not in seen:
                seen.add(S); out.append(S); cnt += 1
                stats["n_noncontiguous"] += (S[-1] - S[0] + 1) != len(S)
            if len(S) >= cfg.max_strokes:
                stats["pruned_size"] += 1; continue
            bb = [es.strokes[i].bbox for i in S]
            x0, y0, x1, y1 = min(b[0] for b in bb), min(b[1] for b in bb), max(b[2] for b in bb), max(b[3] for b in bb)
            for i in S:
                for j, d in adj[i]:
                    if j <= seed or j in S:
                        continue
                    T = tuple(sorted(S + (j,)))
                    if T in local:
                        continue
                    local.add(T)
                    b = es.strokes[j].bbox
                    if np.hypot(max(x1, b[2]) - min(x0, b[0]), max(y1, b[3]) - min(y0, b[1])) > cfg.max_extent:
                        stats["pruned_extent"] += 1; continue
                    if cfg.max_time_gap is not None and (T[-1] - T[0] + 1) - len(T) > cfg.max_time_gap:
                        stats["pruned_time_gap"] += 1; continue
                    heapq.heappush(heap, (cost + d + 1e-3 * len(T), T))
    stats["n"] = len(out)
    return out, stats


def time_gap(S) -> int:
    return (S[-1] - S[0] + 1) - len(S)


@dataclass
class SearchConfig:
    top_k: int = 3
    beam: int = 24                   # states (distinct cover masks) kept per frontier
    unexplained: float = -14.0
    lambda_t: float = 0.0
    lambda_size: float = 0.0         # complexity prior per extra stroke in a symbol


def kbest_covers(n: int, alive: list, cands: list, scores: np.ndarray, cfg: SearchConfig, unexpl_extra=None,
                 forced: list = (), forbidden=None):
    """K-best exact covers.  alive[i]: stroke i must be explained or paid for; cands[c]: sorted tuple;
    scores[c]: additive score of using candidate c.  ``forced`` candidate indices must be used;
    ``forbidden(c) -> bool`` removes candidates (both used by the inverse feedback).
    -> (list of (score, [candidate indices], [unexplained strokes]) best first, stats)."""
    by_min = [[] for _ in range(n)]
    forced_strokes = {}
    for c in forced:
        for i in cands[c]:
            forced_strokes[i] = c
    for c, S in enumerate(cands):
        if forbidden is not None and c not in forced and forbidden(c):
            continue
        if any(i in forced_strokes and forced_strokes[i] != c for i in S):
            continue
        by_min[S[0]].append(c)
    masks = [sum(1 << i for i in S) for S in cands]
    # optimistic per-stroke value (for comparing states with different look-ahead coverage)
    h = np.full(n, cfg.unexplained, float)
    for c, S in enumerate(cands):
        v = scores[c] / len(S)
        for i in S:
            if v > h[i]:
                h[i] = v
    h = np.where(np.array(alive, bool), h, 0.0)
    suffix = np.concatenate([np.cumsum(h[::-1])[::-1], [0.0]])
    full = (1 << n) - 1
    states = {0: {0: [(0.0, None)]}}          # frontier -> mask -> k-best [(score, back)]
    stats = {"expanded": 0, "beam_pruned": 0}
    final = []

    def frontier(mask, j):
        while j < n and (mask >> j) & 1:
            j += 1
        return j

    for j in range(n + 1):
        layer = states.pop(j, None)
        if not layer:
            continue
        for lst in layer.values():             # final order of every list is fixed here, before it is referenced
            lst.sort(key=lambda e: -e[0])
            del lst[cfg.top_k:]
        def prio(mask):
            est = layer[mask][0][0] + sum(h[i] for i in range(j, n) if not (mask >> i) & 1)
            return est
        keys = sorted(layer, key=prio, reverse=True)
        stats["beam_pruned"] += max(0, len(keys) - cfg.beam)
        for mask in keys[:cfg.beam]:
            entries = layer[mask]
            if j == n:
                final += [(s, (mask, r)) for r, (s, _) in enumerate(entries)]
                continue
            stats["expanded"] += 1
            opts = []
            if not alive[j]:
                opts.append((0.0, None, mask | (1 << j)))
            else:
                if j not in forced_strokes:
                    opts.append((cfg.unexplained + (unexpl_extra[j] if unexpl_extra is not None else 0.0), -1, mask | (1 << j)))
                for c in by_min[j]:
                    if masks[c] & mask:
                        continue
                    opts.append((scores[c], c, mask | masks[c]))
            for sc, c, m2 in opts:
                j2 = frontier(m2, j + 1)
                tgt = states.setdefault(j2, {}).setdefault(m2, [])
                for r, (s, _) in enumerate(entries):
                    tgt.append((s + sc, (j, mask, r, c)))
        for j2 in list(states):
            for m2, lst in states[j2].items():
                if len(lst) > 4 * cfg.top_k:
                    lst.sort(key=lambda e: -e[0])
                    del lst[cfg.top_k:]
        states[j] = layer                      # keep for back-tracking
    final.sort(key=lambda e: -e[0])
    out = []
    for s, (mask, r) in final[:cfg.top_k]:
        used, un, j = [], [], n
        while True:
            back = states[j][mask][r][1]
            if back is None:
                break
            pj, pmask, pr, c = back
            if c == -1:
                un.append(pj)
            elif c is not None:
                used.append(c)
            j, mask, r = pj, pmask, pr
        out.append((float(s), used[::-1], sorted(un)))
    return out, stats
