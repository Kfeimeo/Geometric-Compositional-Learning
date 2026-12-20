"""Concept invention: canonical sub-tree / Join-window mining +
anti-unification + greedy MDL selection (DreamCoder/Stitch-inspired, MDL).

Algorithm (one round, repeated greedily):
  1. count every sub-tree and every contiguous Join window (length 2..W) of
     the (already canonical, hash-consed) corpus, weighted by multiplicity;
  2. generalise: anti-unify pairs of frequent candidates of equal shape ->
     parameterised patterns with typed variables;
  3. score every candidate by its exact MDL gain on the corpus (matching all
     programs), keep the best if gain > 0;
  4. rewrite the corpus with it and repeat.
Afterwards each concept is validated on held-out programs (frozen library):
concepts whose held-out gain is not positive are rejected.
Programs are grouped by identity (hash-consing) – concepts never see sample
IDs, only structure and counts.
"""
from __future__ import annotations

import logging
import time
from collections import Counter
from dataclasses import dataclass, field

from ..core.expression import Expr
from .anti_unification import anti_unify, match, renumber, variables
from .library import Concept, Library, _rewrite_root
from .programs import n_prims
from .mdl import corpus_dl, gain_bits, vocabulary

log = logging.getLogger("geonesy.concepts")


@dataclass
class MiningConfig:
    max_concepts: int = 12
    window: int = 3
    top_candidates: int = 60
    min_uses: int = 20
    min_body: int = 3
    max_arity: int = 2
    min_prims: int = 2          # a concept must relate >= 2 primitive constituents


def _candidates(corpus: Counter, cfg: MiningConfig):
    sub, win = Counter(), Counter()
    for prog, n in corpus.items():
        seen = set()
        for s in prog.subterms():
            if s.id in seen:
                continue
            seen.add(s.id)
            if s.op in ("Dir", "Turn", "Sweep", "Var", "Strokes"):
                continue
            if s.size >= cfg.min_body:
                sub[s] += n
            if s.op == "Join":
                for k in range(2, min(cfg.window, len(s.args) - 1) + 1):
                    for i in range(len(s.args) - k + 1):
                        win[Expr("Join", s.args[i:i + k])] += n
    return sub, win


def _count_uses(c: Concept, corpus: Counter) -> tuple[int, Counter]:
    uses = 0
    for prog, n in corpus.items():
        seen = {}
        k = 0
        stack = [prog]
        while stack:
            t = stack.pop()
            r = _rewrite_root(c, t)
            if r is not t:
                k += sum(1 for a in r.subterms() if a.op == "Call" and a.params[0] == c.name) if c.fragment else 1
                if not c.fragment:
                    stack.extend(r.args)      # bound arguments may contain further uses
                    continue
            stack.extend(t.args)
        uses += k * n
    return uses, Counter()


def mine(corpus: Counter, cfg: MiningConfig = MiningConfig(), labels: dict | None = None) -> tuple[Library, list]:
    """corpus: Counter {program Expr: multiplicity}.  labels: optional
    {program: Counter(class)} used only to *report* where concepts are reused.
    Returns (library, history)."""
    lib = Library()
    cur = Counter(corpus)
    history = []
    V = len(vocabulary(list(cur))) + cfg.max_concepts + 1
    import math
    bits = math.log2(V)
    base = sum(n * e.size for e, n in cur.items()) * bits
    history.append({"round": 0, "programs_bits": base, "library_bits": 0.0, "total_bits": base, "concept": None})
    for rnd in range(1, cfg.max_concepts + 1):
        t0 = time.time()
        sub, win = _candidates(cur, cfg)
        pool = []
        for src, frag in ((sub, False), (win, True)):
            top = [e for e, _ in src.most_common(cfg.top_candidates)]
            for e in top:
                pool.append((e, frag, "repeated " + ("window" if frag else "subtree")))
            # anti-unification of frequent same-shape pairs -> parameterised patterns
            for i in range(min(len(top), 30)):
                for j in range(i + 1, min(len(top), 30)):
                    a, b = top[i], top[j]
                    if a.op != b.op or len(a.args) != len(b.args):
                        continue
                    pat, _, _ = anti_unify(a, b)
                    if pat is None or pat.op == "Var":
                        continue
                    pat = renumber(pat)
                    nv = len(variables(pat))
                    if 0 < nv <= cfg.max_arity and pat.size - nv >= cfg.min_body - 1:
                        pool.append((pat, frag, "anti-unification"))
        best = None
        seen = set()
        for pat, frag, origin in pool:
            if (pat.id, frag) in seen or n_prims(pat) < cfg.min_prims:
                continue
            seen.add((pat.id, frag))
            vs = variables(pat)
            c = Concept(f"C{rnd}", pat, frag, tuple(v.params[1] for v in vs), origin=origin)
            uses, _ = _count_uses(c, cur)
            if uses < cfg.min_uses:
                continue
            g = gain_bits(uses, pat.size, len(vs), bits)
            if best is None or g > best[0]:
                best = (g, c, uses)
        if best is None or best[0] <= 0:
            break
        g, c, uses = best
        c.uses, c.gain_bits = uses, g
        lib.add(c)
        new = Counter()
        for prog, n in cur.items():
            new[lib.compress(prog, only=[c])] += n
        cur = new
        pb = sum(n * e.size for e, n in cur.items()) * bits
        lb = sum(x.body.size + 1 for x in lib.concepts) * bits
        history.append({"round": rnd, "concept": c.describe(), "uses": uses, "predicted_gain_bits": g,
                        "programs_bits": pb, "library_bits": lb, "total_bits": pb + lb,
                        "origin": c.origin, "seconds": time.time() - t0})
        log.info("round %d: %s uses=%d gain=%.0f bits", rnd, c.describe(), uses, g)
    if labels:
        for prog, n in corpus.items():
            comp = lib.compress(prog)
            for name, k in lib.count_uses(comp).items():
                for lab, m in labels.get(prog, {}).items():
                    lib.get(name).where[lab] += k * m
    return lib, history


def validate(lib: Library, heldout: Counter, vocab_size: int) -> Library:
    """Keep only concepts that also compress held-out programs."""
    import math
    bits = math.log2(vocab_size)
    kept = Library()
    cur = Counter(heldout)
    for c in lib.concepts:
        new = Counter()
        for prog, n in cur.items():
            new[lib.compress(prog, only=[c])] += n
        before = sum(n * e.size for e, n in cur.items())
        after = sum(n * e.size for e, n in new.items())
        c.val_gain_bits = (before - after) * bits
        if after < before:
            kept.add(c)
            cur = new
    return kept
