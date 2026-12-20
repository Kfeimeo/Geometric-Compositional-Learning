import json, os, sys, time
from pathlib import Path

import numpy as np

RES = Path("results")
RES.mkdir(exist_ok=True)
CACHE = "results/cache"


def save(name, obj):
    def default(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)
    with open(RES / f"{name}.json", "w") as fh:
        json.dump(obj, fh, indent=1, default=default)
    print(f"[saved results/{name}.json]")


def need_data():
    from geonesy.data import crohme
    if not crohme.available():
        sys.exit("CROHME 2023 data not found; run scripts/prepare_crohme.sh (experiments on real data NOT executed)")
