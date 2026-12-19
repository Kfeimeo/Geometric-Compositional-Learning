"""Two-part MDL objective for library learning.

  L(Library) + sum_i L(program_i | Library) + lambda * sum_i L(residual_i)

Code: every node is one token from a uniform code over the current
vocabulary V (base operators + attribute values + concepts + Var), i.e.
log2|V| bits per node.  The continuous residual term (fit error / parameter
bits) is unchanged by abstraction (abstractions are lossless on the
qualitative program), so it cancels in every gain and is reported separately.
"""
from __future__ import annotations

import math
from collections import Counter

from ..core.expression import Expr


def vocabulary(corpus, library=None) -> set:
    v = set()
    for e in corpus:
        for s in e.subterms():
            v.add((s.op, s.params))
    if library is not None:
        for c in library.concepts:
            v.add(("Call", (c.name,)))
            for s in c.body.subterms():
                v.add((s.op, s.params) if s.op != "Var" else ("Var", ()))
    return v


def dl_term(e: Expr, bits_per_token: float) -> float:
    return e.size * bits_per_token


def corpus_dl(corpus, counts=None, library=None, vocab_size: int | None = None) -> dict:
    """corpus: list of Expr; counts: multiplicity of each (default 1)."""
    V = vocab_size or len(vocabulary(corpus, library))
    bits = math.log2(max(V, 2))
    counts = counts or [1] * len(corpus)
    prog = sum(n * e.size for e, n in zip(corpus, counts)) * bits
    lib = sum(c.body.size + 1 for c in library.concepts) * bits if library else 0.0
    return {"vocab": V, "bits_per_token": bits, "programs_bits": prog, "library_bits": lib, "total_bits": prog + lib}


def gain_bits(n_uses: int, body_size: int, arity: int, bits: float) -> float:
    """Saving of abstracting a body of ``body_size`` nodes (variables count as
    nodes) with ``arity`` holes, used n times:
        each use:   (body_size - arity) tokens  ->  1 Call token
        library:    body_size + 1 tokens (paid once)."""
    return bits * (n_uses * (body_size - arity - 1) - (body_size + 1))
