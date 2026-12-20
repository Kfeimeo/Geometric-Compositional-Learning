"""Section 12 – reconstruction energies.

* Unconstrained reconstruction ("can the interpretation redraw the ink?") is DEGENERATE: every
  interpretation that uses all strokes reproduces the ink exactly, so its error is identical for all of
  them (``unconstrained_error`` returns the same value); it cannot rank segmentations.
* Template-constrained reconstruction: a symbol hypothesis (support, label) may only redraw the ink with a
  prototype raster of its LABEL.  The energy is the distance between the support's raster and the nearest
  class prototype, in units of the typical training distance.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import features2 as F2

GRID = 14


def symbol_raster(es, idx) -> np.ndarray | None:
    N = F2._collect(es, idx)
    if not N:
        return None
    _, ctx = F2.integral_block(N)
    img = F2.raster(ctx).astype(float)
    k = F2.RASTER // GRID
    return img.reshape(GRID, k, GRID, k).mean((1, 3)).ravel()


def unconstrained_error(n_alive: int, syms, unexplained) -> float:
    """Fraction of ink not redrawn by the interpretation (supports are redrawn exactly)."""
    return len(unexplained) / max(n_alive, 1)


@dataclass
class Templates:
    protos: dict = field(default_factory=dict)      # label -> (k, GRID*GRID) prototype rasters
    scale: float = 1.0

    def fit(self, rasters: np.ndarray, labels: list, k_max: int = 6, seed: int = 0):
        rng = np.random.default_rng(seed)
        labels = np.array(labels)
        dmin = []
        for lab in sorted(set(labels)):
            X = rasters[labels == lab]
            k = int(np.clip(len(X) // 60, 1, k_max))
            C = X[rng.choice(len(X), k, replace=False)]
            for _ in range(10):
                a = np.argmin(((X[:, None] - C[None]) ** 2).sum(-1), 1)
                C = np.array([X[a == j].mean(0) if (a == j).any() else C[j] for j in range(k)])
            self.protos[lab] = C
            dmin.append(((X[:, None] - C[None]) ** 2).mean(-1).min(1))
        self.scale = float(np.concatenate(dmin).mean())
        return self

    def energy(self, raster, label) -> float:
        C = self.protos.get(label)
        if C is None or raster is None:
            return 3.0
        return float(((C - raster[None]) ** 2).mean(1).min() / self.scale)

    def score_symbols(self, es, syms) -> float:
        return -sum(self.energy(symbol_raster(es, s.strokes), s.label) for s in syms)
