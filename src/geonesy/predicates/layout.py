"""Layout predicates on bounding boxes (x0, y0, x1, y1), y pointing DOWN
(InkML convention).  All residuals are in units of a reference size S so
they are scale free.  ``layout_residuals`` is the full signed residual vector
used by the relation model (grammar.relations)."""
from __future__ import annotations

import numpy as np

from .base import Predicate, bbox_of

RES_NAMES = ("dx_gap", "dx_center", "dy_center", "dy_top", "dy_bottom", "log_h_ratio", "log_size_ratio", "h_overlap")


def ref_size(p) -> float:
    b = bbox_of(p)
    return float(max(b[3] - b[1], b[2] - b[0], 0.3))


def layout_residuals(p, c) -> np.ndarray:
    """Signed geometric offsets of child box c relative to parent box p."""
    p, c = bbox_of(p), bbox_of(c)
    S = ref_size(p)
    hp, hc = max(p[3] - p[1], 0.05), max(c[3] - c[1], 0.05)
    wp, wc = max(p[2] - p[0], 0.05), max(c[2] - c[0], 0.05)
    ov = (min(p[2], c[2]) - max(p[0], c[0])) / min(wp, wc)
    return np.array([
        (c[0] - p[2]) / S,                              # horizontal gap (neg = overlap)
        ((c[0] + c[2]) - (p[0] + p[2])) / (2 * S),      # centre offset x
        ((c[1] + c[3]) - (p[1] + p[3])) / (2 * S),      # centre offset y (pos = lower)
        (c[1] - p[1]) / S,                              # top offset
        (c[3] - p[3]) / S,                              # bottom offset
        np.log(hc / hp),
        np.log(max(hc, wc) / max(hp, wp)),
        float(np.clip(ov, -2, 1)),
    ])


class _Box(Predicate):
    def residual(self, a, b):
        raise NotImplementedError


class LeftOf(_Box):
    """residual = max(0, a.x1 - b.x0) / S   (a ends before b starts)."""
    name = "LeftOf"

    def residual(self, a, b):
        A, B = bbox_of(a), bbox_of(b)
        return max(0.0, A[2] - B[0]) / ref_size(a)


class RightOf(_Box):
    """residual = max(0, b.x1 - a.x0) / S."""
    name = "RightOf"

    def residual(self, a, b):
        A, B = bbox_of(a), bbox_of(b)
        return max(0.0, B[2] - A[0]) / ref_size(a)


class Above(_Box):
    """residual = max(0, a.y1 - b.y0) / S   (y down: a's bottom above b's top)."""
    name = "Above"

    def residual(self, a, b):
        A, B = bbox_of(a), bbox_of(b)
        return max(0.0, A[3] - B[1]) / ref_size(a)


class Below(_Box):
    """residual = max(0, b.y1 - a.y0) / S."""
    name = "Below"

    def residual(self, a, b):
        A, B = bbox_of(a), bbox_of(b)
        return max(0.0, B[3] - A[1]) / ref_size(a)


class Inside(_Box):
    """residual = fraction of a's box area lying outside b's box."""
    name = "Inside"
    sigma = 0.15

    def residual(self, a, b):
        A, B = bbox_of(a), bbox_of(b)
        w = max(A[2] - A[0], 1e-9)
        h = max(A[3] - A[1], 1e-9)
        iw = max(0.0, min(A[2], B[2]) - max(A[0], B[0]))
        ih = max(0.0, min(A[3], B[3]) - max(A[1], B[1]))
        return 1.0 - (iw * ih) / (w * h)


class Overlap(_Box):
    """residual = 1 - IoU of the two boxes."""
    name = "Overlap"
    sigma = 0.3

    def residual(self, a, b):
        A, B = bbox_of(a), bbox_of(b)
        iw = max(0.0, min(A[2], B[2]) - max(A[0], B[0]))
        ih = max(0.0, min(A[3], B[3]) - max(A[1], B[1]))
        inter = iw * ih
        ua = (A[2] - A[0]) * (A[3] - A[1]) + (B[2] - B[0]) * (B[3] - B[1]) - inter
        return 1.0 - (inter / ua if ua > 0 else 0.0)


class Aligned(_Box):
    """residual = |cy_a - cy_b| / S  (horizontal alignment of centres)."""
    name = "Aligned"

    def residual(self, a, b):
        A, B = bbox_of(a), bbox_of(b)
        return ((A[1] + A[3]) - (B[1] + B[3])) / (2 * ref_size(a))

    def project(self, target, context):
        """Min-change vertical translation of the latent box ``target``."""
        A, B = bbox_of(context), bbox_of(target)
        dy = ((A[1] + A[3]) - (B[1] + B[3])) / 2
        return B + np.array([0, dy, 0, dy])


class Superscript(_Box):
    """residual = ((s.x0 - b.x1)/S - mu_x, (s.cy - b.y0)/S - mu_y): the script's
    centre sits near the base's top-right corner.  mu, sigma are learnable."""
    name = "Superscript"
    sigma = 0.35
    mu = np.array([0.1, 0.0])

    def residual(self, base, s):
        A, B = bbox_of(base), bbox_of(s)
        S = ref_size(base)
        return np.array([(B[0] - A[2]) / S, ((B[1] + B[3]) / 2 - A[1]) / S]) - self.mu


class Subscript(_Box):
    """residual = ((s.x0 - b.x1)/S - mu_x, (s.cy - b.y1)/S - mu_y) (bottom-right corner)."""
    name = "Subscript"
    sigma = 0.35
    mu = np.array([0.1, 0.0])

    def residual(self, base, s):
        A, B = bbox_of(base), bbox_of(s)
        S = ref_size(base)
        return np.array([(B[0] - A[2]) / S, ((B[1] + B[3]) / 2 - A[3]) / S]) - self.mu
