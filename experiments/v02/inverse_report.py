"""Inverse-feedback (unapply) diagnostics from the per-expression files of system pairs.
Usage: python inverse_report.py BASE:WITH_INVERSE [BASE2:WITH2 ...] [--subset S]"""
import argparse
from collections import Counter
from common import *

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("pairs", nargs="+"); ap.add_argument("--subset", default=DEV_SUBSET)
    a = ap.parse_args()
    od = out_dir("experiment_k")
    out = []
    for pr in a.pairs:
        b, w = pr.split(":")
        B = {r["stem"]: r for r in read_rows(od / f"per_expression_{b}_{a.subset}.csv.gz")}
        W = {r["stem"]: r for r in read_rows(od / f"per_expression_{w}_{a.subset}.csv.gz")}
        ev = [s for s in W if W[s]["evaluable"] == "1"]
        f = lambda r, k: float(r.get(k) or 0)
        ops = Counter()
        for s in ev:
            for o in (W[s].get("inv_ops") or "").split(";"):
                if o:
                    ops[o] += 1
        cb, cw = np.array([f(B[s], "correct") for s in ev]), np.array([f(W[s], "correct") for s in ev])
        sb, sw = np.array([f(B[s], "seg_correct") for s in ev]), np.array([f(W[s], "seg_correct") for s in ev])
        trig = np.array([f(W[s], "inv_triggers") + f(W[s], "fm_tried") for s in ev]) > 0
        acc = np.array([f(W[s], "inv_accepted") + f(W[s], "fm_accepted") for s in ev]) > 0
        d = paired_bootstrap(cw, cb)
        out.append({"pair": f"{b} -> {w}", "base": b, "with_inverse": w, "n": len(ev),
                    "rate_before": float(cb.mean()), "rate_after": float(cw.mean()), "delta": d["mean"], "delta_lo": d["lo"], "delta_hi": d["hi"],
                    "fixed": int(((cb == 0) & (cw == 1)).sum()), "broken": int(((cb == 1) & (cw == 0)).sum()),
                    "seg_fixed": int(((sb == 0) & (sw == 1)).sum()), "seg_broken": int(((sb == 1) & (sw == 0)).sum()),
                    "expressions_with_trigger": int(trig.sum()), "trigger_rate": float(trig.mean()),
                    "expressions_with_accepted_change": int(acc.sum()),
                    "fixed_among_accepted": int(((cb == 0) & (cw == 1) & acc).sum()), "broken_among_accepted": int(((cb == 1) & (cw == 0) & acc).sum()),
                    "constraints_proposed": int(sum(f(W[s], "inv_triggers") for s in ev)), "constraints_feasible": int(sum(f(W[s], "inv_feasible") for s in ev)),
                    "constraints_accepted": int(sum(f(W[s], "inv_accepted") for s in ev)), "per_op(op:accepted)": dict(ops),
                    "forced_moves_tried": int(sum(f(W[s], "fm_tried") for s in ev)), "forced_moves_accepted": int(sum(f(W[s], "fm_accepted") for s in ev)),
                    "seconds_median_before": float(np.median([f(B[s], "seconds") for s in ev])), "seconds_median_after": float(np.median([f(W[s], "seconds") for s in ev])),
                    "seconds_p95_before": float(np.percentile([f(B[s], "seconds") for s in ev], 95)), "seconds_p95_after": float(np.percentile([f(W[s], "seconds") for s in ev], 95))})
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in out[-1].items()}, flush=True)
    jdump(od / "inverse_feedback.json", {"subset": a.subset, "pairs": out, "note": "fixed/broken = expression-level correctness changes between the two systems "
          "on the same expressions; ground truth is used for scoring only, the constraints are derived from the model's own parse.", "meta": run_meta()})
