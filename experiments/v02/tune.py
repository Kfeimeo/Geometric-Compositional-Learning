"""Coordinate search of the global weights of a v0.2 system on a tuning set that is disjoint from the
development set used for reporting: the first 300 expressions of val/CROHME2016_test.  Accept a proposal
only if the expression rate on the tuning set strictly improves (same rule as v0.1)."""
import argparse, copy
from common import *
from systems import get_system, _SYS
from evalsys import evaluate_system

GRID = [("search.unexplained", [-8.0, -20.0]), ("search.lambda_t", [0.5, 1.0, 2.0, 4.0]), ("search.lambda_size", [0.5, 1.0, -0.5]),
        ("w_pair", [0.25, 1.0]), ("w_cls", [0.5, 2.0]), ("w_rel", [0.5, 2.0]), ("w_lm", [1.0, 3.0])]


def setv(s, key, v):
    if "." in key:
        a, b = key.split(".")
        o = copy.copy(getattr(s, a)); setattr(o, b, v); setattr(s, a, o)
    else:
        setattr(s, key, v)


def getv(s, key):
    return getattr(getattr(s, key.split(".")[0]), key.split(".")[1]) if "." in key else getattr(s, key)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("base"); ap.add_argument("name"); ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--keys", nargs="*", help="restrict the coordinate search to these weights")
    a = ap.parse_args()
    if a.keys:
        GRID = [g for g in GRID if g[0] in a.keys]
    s = copy.deepcopy(get_system(a.base))
    tmp = "_tune_" + a.name

    def score(sysm):
        sysm.save(Path(CACHE) / f"system_{tmp}.pkl"); _SYS.pop(tmp, None)
        return evaluate_system(tmp, "val", "CROHME2016_test", a.n, save=False)[0]["expression_rate"]
    best = score(s)
    log = [{"what": "start", "rate": best}]
    print("start", best, flush=True)
    for key, values in GRID:
        if s.cand.mode == "time" and key == "search.lambda_t":
            continue
        for v in values:
            old = getv(s, key)
            setv(s, key, v)
            r = score(s)
            ok = r > best
            log.append({"what": f"{key}={v}", "rate": r, "accepted": bool(ok)})
            print(key, v, r, "accept" if ok else "reject", flush=True)
            if ok:
                best = r
            else:
                setv(s, key, old)
    s.name = a.name
    s.meta = {**s.meta, "derived_from": a.base, "changes": [f"{l['what']}" for l in log if l.get("accepted")] or ["tuned: no proposal accepted"], "tuning_log": log,
              "tuning_set": f"val/CROHME2016_test[:{a.n}]"}
    s.save(Path(CACHE) / f"system_{a.name}.pkl")
    jdump(out_dir("experiment_k") / f"tuning_{a.name}.json", {"base": a.base, "tuning_set": s.meta["tuning_set"], "log": log, "final_rate_on_tuning_set": best})
