"""Shared helpers for the v0.2 experiments (results under results/v02/, caches under results/cache/)."""
from __future__ import annotations

import csv, gzip, hashlib, json, os, pickle, platform, resource, subprocess, sys, time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # one BLAS thread per worker process
    os.environ.setdefault(_v, "1")
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "results" / "v02"
CACHE = str(ROOT / "results" / "cache")
MODEL = ROOT / "results" / "model.pkl"
DEV_SUBSET = "CROHME2023_val"          # development set of v0.2 (official validation subset)
TEST_SUBSET = "CROHME2023_test"        # touched once, after all decisions are fixed


def out_dir(name: str) -> Path:
    p = OUT / name
    p.mkdir(parents=True, exist_ok=True)
    return p


def jdump(path, obj):
    def default(o):
        if isinstance(o, (np.floating, np.integer, np.bool_)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1, default=default)
    print(f"[saved {Path(path).relative_to(ROOT)}]")


def write_rows(path, rows: list, fields=None):
    if not rows:
        return
    fields = fields or list(rows[0].keys())
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "wt", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"[saved {Path(path).relative_to(ROOT)}: {len(rows)} rows]")


def read_rows(path) -> list:
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt", newline="") as fh:
        return list(csv.DictReader(fh))


def load_split(split: str, subset: str | None = None):
    """-> items, summaries (cached primitive fits), restricted to one official subset if given."""
    from geonesy.recognition.cache import load_summaries
    items, summ = load_summaries(split, CACHE)
    if subset:
        keep = [i for i, it in enumerate(items) if it.subset == subset]
        items, summ = [items[i] for i in keep], [summ[i] for i in keep]
    return items, summ


def load_gt(split: str, items, summaries, subset: str | None = None):
    """Ground truth for EVALUATION and for constructing diagnostic perturbations only (cached):
    per item {'groups': [(label, stroke idx, id)], 'labels': {id: label}, 'edges': [(p, c, rel)], 'ok': bool}."""
    fn = Path(CACHE) / f"gt_{split}_{subset or 'all'}_{len(items)}.pkl"
    if fn.exists():
        return pickle.load(open(fn, "rb"))
    from geonesy.data.inkml import read_annotated
    from geonesy.data.symlg import read_symlg
    from geonesy.recognition.dataset import gt_groups
    out = []
    for it, es in zip(items, summaries):
        d = {"groups": [], "labels": {}, "edges": [], "ok": False, "n_gt_symbols": 0}
        if not isinstance(es, Exception):
            ann = read_annotated(it.inkml)
            d["groups"] = gt_groups(ann, es)
            d["n_gt_symbols"] = len(ann.symbols)
            if it.lg is not None:
                g = read_symlg(it.lg)
                d["labels"], d["edges"], d["ok"] = dict(g.labels), list(g.edges), True
        out.append(d)
    pickle.dump(out, open(fn, "wb"))
    return out


def sets_of(labels: dict, edges: list):
    """Normalised symLG sets (label paths + relation paths) – never compare strings."""
    from geonesy.data.symlg import SymLG
    pn, pr = SymLG(labels=dict(labels), edges=list(edges)).as_sets()
    return frozenset(pn), frozenset(pr)


def rec_sets(r):
    return sets_of(r.labels(), r.edges())


def paired_bootstrap(a, b=None, n_boot: int = 2000, seed: int = 0, groups=None):
    """mean and 95 % CI of a (or of a-b, paired); resampling unit = expression (``groups`` gives the
    expression id of every row when rows are finer than expressions)."""
    a = np.asarray(a, float)
    d = a if b is None else a - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    if groups is not None:
        ug, inv = np.unique(np.asarray(groups), return_inverse=True)
        s, c = np.bincount(inv, d, len(ug)), np.bincount(inv, minlength=len(ug)).astype(float)
        idx = rng.integers(0, len(ug), (n_boot, len(ug)))
        bs = s[idx].sum(1) / np.maximum(c[idx].sum(1), 1)
    else:
        if len(d) == 0:
            return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
        bs = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    return {"mean": float(d.mean()) if len(d) else float("nan"), "lo": float(np.percentile(bs, 2.5)),
            "hi": float(np.percentile(bs, 97.5)), "n": int(len(d))}


def run_meta(extra: dict | None = None) -> dict:
    import scipy
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    m = {"git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain", "--", "src")),
         "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
         "platform": platform.platform(), "cpu_count": os.cpu_count(), "time": time.strftime("%Y-%m-%d %H:%M:%S"),
         "peak_rss_mb_self": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
         "peak_rss_mb_children": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024}
    m.update(extra or {})
    return m


def dataset_fingerprint(items) -> dict:
    """Checksum of the evaluated file list and of the file contents (sha256 over sorted relative paths + bytes)."""
    h, hn, nbytes = hashlib.sha256(), hashlib.sha256(), 0
    for it in sorted(items, key=lambda i: str(i.inkml)):
        b = Path(it.inkml).read_bytes()
        h.update(b); hn.update(f"{it.subset}/{it.stem}\n".encode()); nbytes += len(b)
    return {"n_files": len(items), "sha256_inkml_bytes": h.hexdigest(), "sha256_file_list": hn.hexdigest(),
            "total_bytes": nbytes}


def stable_seed(*parts) -> int:
    return int(hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)
