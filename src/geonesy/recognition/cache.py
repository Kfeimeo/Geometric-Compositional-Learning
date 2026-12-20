"""Parallel pre-computation of primitive summaries (Phase 1) with a disk cache."""
from __future__ import annotations

import os
import pickle
from multiprocessing import Pool
from pathlib import Path

from ..data.crohme import Item, iter_items
from ..data.inkml import read_ink
from ..geometry.fitting import FitConfig
from .summary import summarise

_CFG = FitConfig()


def _one(path):
    try:
        return summarise(read_ink(path), _CFG)
    except Exception as e:  # corrupted file: keep the slot, report later
        return e


def load_summaries(split: str, cache_dir: str, limit: int | None = None, workers: int = 4,
                   subsets=None, cfg: FitConfig | None = None, tag: str = "") -> tuple[list, list]:
    """-> (items, summaries); summaries[i] is an ExprSummary or an Exception."""
    global _CFG
    items = list(iter_items(split, subsets=subsets))
    if limit:
        items = items[:limit]
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    fn = Path(cache_dir) / f"summ_{split}_{len(items)}{tag}.pkl"
    if fn.exists():
        with open(fn, "rb") as fh:
            return items, pickle.load(fh)
    if cfg is not None:
        _CFG = cfg
    with Pool(workers) as pool:
        out = pool.map(_one, [it.inkml for it in items], chunksize=32)
    with open(fn, "wb") as fh:
        pickle.dump(out, fh)
    return items, out
