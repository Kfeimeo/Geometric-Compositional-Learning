"""NumPy / PyTorch dual backend shim.

All geometry code is written against this tiny namespace so that the same
formulas run on ``numpy.ndarray`` (float64, no gradient) and on
``torch.Tensor`` (gradient preserved w.r.t. both ``t`` and curve parameters).
Rule: if *any* argument is a torch tensor, the torch path is used.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

try:  # torch is optional
    import torch
except Exception:  # pragma: no cover
    torch = None  # type: ignore


def is_torch(x: Any) -> bool:
    return torch is not None and isinstance(x, torch.Tensor)


class _NP:
    name = "numpy"
    pi = math.pi

    @staticmethod
    def asarray(x):
        return np.asarray(x, dtype=float)

    cos = staticmethod(np.cos)
    sin = staticmethod(np.sin)
    sqrt = staticmethod(np.sqrt)
    abs = staticmethod(np.abs)
    where = staticmethod(np.where)

    @staticmethod
    def stack(xs, axis=-1):
        return np.stack(np.broadcast_arrays(*xs), axis=axis)

    @staticmethod
    def cat(xs, axis=-1):
        return np.concatenate(xs, axis=axis)

    @staticmethod
    def clip(x, lo, hi):
        return np.clip(x, lo, hi)

    @staticmethod
    def zeros_like(x):
        return np.zeros_like(x, dtype=float)

    @staticmethod
    def ones_like(x):
        return np.ones_like(x, dtype=float)


class _TH:
    name = "torch"
    pi = math.pi

    @staticmethod
    def asarray(x):
        if is_torch(x):
            return x if x.is_floating_point() else x.double()
        return torch.as_tensor(np.asarray(x, dtype=float), dtype=torch.float64)

    @staticmethod
    def cos(x):
        return torch.cos(x)

    @staticmethod
    def sin(x):
        return torch.sin(x)

    @staticmethod
    def sqrt(x):
        return torch.sqrt(x)

    @staticmethod
    def abs(x):
        return torch.abs(x)

    @staticmethod
    def where(c, a, b):
        return torch.where(c, a, b)

    @staticmethod
    def stack(xs, axis=-1):
        xs = torch.broadcast_tensors(*[_TH.asarray(x) for x in xs])
        return torch.stack(xs, dim=axis)

    @staticmethod
    def cat(xs, axis=-1):
        return torch.cat([_TH.asarray(x) for x in xs], dim=axis)

    @staticmethod
    def clip(x, lo, hi):
        return torch.clamp(x, lo, hi)

    @staticmethod
    def zeros_like(x):
        return torch.zeros_like(x)

    @staticmethod
    def ones_like(x):
        return torch.ones_like(x)


def backend_of(*xs: Any):
    """Return the array namespace implied by the arguments."""
    for x in xs:
        if is_torch(x):
            return _TH
        if isinstance(x, (tuple, list)) and any(is_torch(v) for v in x):
            return _TH
    return _NP


def to_numpy(x: Any) -> np.ndarray:
    if is_torch(x):
        return x.detach().cpu().numpy().astype(float)
    return np.asarray(x, dtype=float)


def fkey(x: Any) -> str:
    """Exact, run-stable textual identity of a float (IEEE hex)."""
    v = float(to_numpy(x))
    if v == 0.0:
        v = 0.0  # merge -0.0 and +0.0
    return v.hex()
