"""Experiment E – parameter updates through inverse operators vs gradient methods.

Task (real CROHME *training* ink): learn a class prototype shared by N
single-stroke samples of one symbol class,

    points_i = T_i( Bezier_d(P)(t_1..t_n) ),   T_i a similarity (z_i, t_i in C),

    loss = sum_i | z_i * (B P) + t_i - Y_i |^2 .

Computation chain per sample:  P --Bezier sampling (linear, B)--> Q --T_i--> Y_i.
Inverse operators available:
  * T_i^{-1}                      exact inverse            (Type A)
  * preimage of B (full col rank) least squares = B^+      (Type B, unique point of the affine preimage ∩ range)
  * T_i | P fixed                 Procrustes closed form   (Type C, projection onto the similarity orbit)
The loss has a 4-dimensional gauge orbit (P, z_i, t_i) ~ (cP + d, z_i/c, t_i - z_i d/c).
"""
import time
import numpy as np
from scipy.special import comb
from common import save, need_data, CACHE
from geonesy.data.inkml import read_annotated
from geonesy.geometry.arclength import resample_polyline
from geonesy.learning.inverse import UsageLog
from geonesy.learning.normalized_gradient import minimize
from geonesy.learning.target_propagation import (levenberg_marquardt, layerwise_vs_global, pinv_composition_gap,
                                                 reachable_propagation)
from geonesy.recognition.cache import load_summaries

need_data()
N_S, N_PT, DEG = 40, 32, 5
tt = np.linspace(0, 1, N_PT)
B = np.stack([comb(DEG, k) * tt ** k * (1 - tt) ** (DEG - k) for k in range(DEG + 1)], 1)   # (n, d+1)
Bp = np.linalg.pinv(B)
K = DEG + 1


def collect(label):
    items, summ = load_summaries("train", CACHE)
    out = []
    for it, es in zip(items[::5], summ[::5]):
        if isinstance(es, Exception):
            continue
        ann = read_annotated(it.inkml)
        idx = {t: i for i, t in enumerate(ann.ink.trace_ids)}
        for s in ann.symbols:
            if s.label == label and len(s.trace_ids) == 1 and s.trace_ids[0] in idx:
                P = ann.ink.strokes[idx[s.trace_ids[0]]]
                if len(P) >= 8:
                    Q, _ = resample_polyline((P - es.origin) / es.unit, N_PT)
                    out.append(Q[:, 0] + 1j * Q[:, 1])
        if len(out) >= N_S:
            break
    return np.array(out[:N_S])


def unpack(x):
    P = x[:2 * K].view(np.complex128)
    r = x[2 * K:].reshape(-1, 4)
    return P, r[:, 0] + 1j * r[:, 1], r[:, 2] + 1j * r[:, 3]


def pack(P, z, t):
    return np.concatenate([np.asarray(P, complex).view(float), np.stack([z.real, z.imag, t.real, t.imag], 1).ravel()])


def make(Y):
    def resid_c(x):
        P, z, t = unpack(x)
        return z[:, None] * (B @ P)[None, :] + t[:, None] - Y

    def residual(x):
        r = resid_c(x).ravel()
        return np.concatenate([r.real, r.imag])

    def f(x):
        r = resid_c(x)
        return 0.5 * float(np.sum(r.real ** 2 + r.imag ** 2))

    def jac(x):
        P, z, t = unpack(x)
        n = len(Y)
        Jc = np.zeros((n * N_PT, x.size), complex)       # complex residual wrt real params
        Q = B @ P
        for i in range(n):
            rows = slice(i * N_PT, (i + 1) * N_PT)
            Jc[rows, 0:2 * K:2] = z[i] * B
            Jc[rows, 1:2 * K:2] = 1j * z[i] * B
            o = 2 * K + 4 * i
            Jc[rows, o] = Q; Jc[rows, o + 1] = 1j * Q; Jc[rows, o + 2] = 1; Jc[rows, o + 3] = 1j
        return np.vstack([Jc.real, Jc.imag])

    def grad(x):
        return jac(x).T @ residual(x)
    return f, grad, residual, jac


def hybrid(Y, x0, iters, log):
    """Alternating exact minimisation through inverse operators."""
    P, z, t = unpack(x0.copy())
    P = P.copy()
    hist = []
    f = make(Y)[0]
    hist.append(f(pack(P, z, t)))
    for _ in range(iters):
        Q = B @ P
        # Type C: T_i <- argmin |z Q + t - Y_i|  (complex linear LSQ = Procrustes with scale)
        A = np.stack([Q, np.ones_like(Q)], 1)
        sol = np.linalg.lstsq(A, Y.T, rcond=None)[0]
        z, t = sol[0], sol[1]
        log.use("C", len(Y))
        # Type A: pull every observation back through T_i^{-1};  Type B: preimage of B
        back = (Y - t[:, None]) / z[:, None]
        log.use("A", len(Y))
        w = np.abs(z) ** 2
        P = Bp @ (w @ back / w.sum())
        log.use("B", 1)
        hist.append(f(pack(P, z, t)))
        if len(hist) > 2 and hist[-2] - hist[-1] <= 1e-13 * max(1, hist[-1]):
            break
    return pack(P, z, t), hist


def gd(f, grad, x0, lr, iters):
    x = x0.copy(); hist = [f(x)]
    for _ in range(iters):
        x = x - lr * grad(x)
        v = f(x)
        hist.append(v)
        if not np.isfinite(v) or v > 1e6 * hist[0]:
            return x, hist, False
    return x, hist, True


def iters_to(hist, target):
    for k, v in enumerate(hist):
        if v <= target:
            return k
    return None


out = {"setup": {"samples_per_class": N_S, "points_per_stroke": N_PT, "bezier_degree": DEG,
                 "coordinates": "expression units (median stroke size)"}, "classes": {}}
for label in ("(", "2", "S"):
    Y = collect(label)
    f, grad, residual, jac = make(Y)
    x0 = pack(Bp @ Y[0], np.ones(len(Y), complex), np.zeros(len(Y), complex))
    res = {}
    runs = {}
    t0 = time.perf_counter(); log = UsageLog(); xh, hh = hybrid(Y, x0, 500, log)
    runs["hybrid inverse (A+B+C)"] = (hh, time.perf_counter() - t0, log.fractions(), True)
    best_gd = None
    for lr in (1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4):
        t0 = time.perf_counter(); x, h, ok = gd(f, grad, x0, lr, 3000); dt = time.perf_counter() - t0
        if ok and (best_gd is None or h[-1] < best_gd[0][-1]):
            best_gd = (h, dt, lr)
    lg = UsageLog(); lg.use("E", len(best_gd[0]) - 1)
    runs[f"GD fixed lr={best_gd[2]} (best of grid)"] = (best_gd[0], best_gd[1], lg.fractions(), True)
    J0 = jac(x0)
    diag = np.sqrt((J0 ** 2).sum(0)) + 1e-9
    for name, kw in (("normalized GD L2 + line search", dict(norm="l2")),
                     ("normalized GD L1 (coordinate)", dict(norm="l1")),
                     ("normalized GD Linf (sign)", dict(norm="linf")),
                     ("normalized GD weighted (diag GN metric)", dict(norm="weighted", metric=lambda x: np.diag(diag ** 2))),
                     ("normalized GD L2 + dimension scales", dict(norm="l2", scales=1.0 / diag)),
                     ("normalized GD L2 + trust region 0.5", dict(norm="l2", trust_region=0.5))):
        t0 = time.perf_counter(); r = minimize(f, grad, x0, max_iter=3000, **kw); dt = time.perf_counter() - t0
        lg = UsageLog(); lg.use("E", r.iterations)
        runs[name] = (r.history, dt, lg.fractions(), r.converged, r.reason)
    t0 = time.perf_counter(); r = levenberg_marquardt(residual, x0, jac, max_iter=200); dt = time.perf_counter() - t0
    lg = UsageLog(); lg.use("D", r.iterations)
    runs["damped Gauss-Newton (LM)"] = (r.history, dt, lg.fractions(), r.converged)
    t0 = time.perf_counter(); r = levenberg_marquardt(residual, x0, jac, max_iter=200, fixed_lam=0.0); dt = time.perf_counter() - t0
    lg = UsageLog(); lg.use("D", r.iterations)
    runs["pseudo-inverse GN (undamped, min-norm)"] = (r.history, dt, lg.fractions(), r.converged)
    fbest = min(min(h[0]) for h in runs.values())
    for name, v in runs.items():
        h, dt = v[0], v[1]
        res[name] = {"final_loss": h[-1], "iterations": len(h) - 1, "seconds": dt,
                     "iters_to_1pct_of_best": iters_to(h, 1.01 * fbest), "iters_to_10pct_of_best": iters_to(h, 1.10 * fbest),
                     "monotone": bool(np.all(np.diff(h) <= 1e-9 * max(h))), "converged_flag": v[3],
                     "inverse_type_fractions": v[2],
                     "loss_curve": [[int(k), float(h[k])] for k in sorted(set(np.unique(np.round(np.geomspace(1, len(h), 60)).astype(int) - 1).tolist()))]}
        print(label, f"{name:45s} final={h[-1]:.6f} it={len(h)-1:5d} t={dt:.3f}s to1%={res[name]['iters_to_1pct_of_best']}")
    # gauge / quotient structure
    sv = np.linalg.svd(jac(xh), compute_uv=False)
    P, z, t = unpack(xh)
    c, d = 1.7 * np.exp(0.6j), 0.3 - 1.1j
    xg = pack(c * P + d, z / c, t - z * d / c)
    res["_structure"] = {"n_params": int(x0.size), "n_residuals": int(2 * Y.size), "initial_loss": f(x0), "best_loss": fbest,
                         "rms_residual_units_at_best": float(np.sqrt(2 * fbest / Y.size)),
                         "jacobian_null_dim_at_solution(sv<1e-9*max)": int((sv < 1e-9 * sv[0]).sum()),
                         "loss_change_along_gauge_orbit": abs(f(xg) - f(xh))}
    print(label, res["_structure"])
    out["classes"][label] = res

# ---- linear chains: (AB)^+ vs B^+A^+, layer-wise vs global, reachable propagation ------------
rng = np.random.default_rng(0)
rows = []
for shape_name, dims in (("wide-narrow-wide 6>3>6>4", (6, 3, 6, 4)), ("full-rank square 5>5>5", (5, 5, 5)),
                         ("expanding 3>5>8", (3, 5, 8)), ("contracting 8>5>3", (8, 5, 3)), ("bottleneck 6>2>6", (6, 2, 6))):
    gaps, grev, rl, rg, rr, xgap_r = [], 0, [], [], [], []
    for _ in range(200):
        mats = [rng.normal(size=(dims[i + 1], dims[i])) for i in range(len(dims) - 1)]
        y = rng.normal(size=dims[-1])
        g = pinv_composition_gap(mats[1], mats[0])
        gaps.append(g["gap"]); grev += g["greville_holds"]
        lv = layerwise_vs_global(mats, y); rp = reachable_propagation(mats, y)
        rl.append(lv["residual_layerwise"]); rg.append(lv["residual_global"]); rr.append(rp["residual"])
        prod = mats[0]
        for A in mats[1:]:
            prod = A @ prod
        xgap_r.append(np.linalg.norm(rp["x"] - np.linalg.pinv(prod) @ y))
    rows.append({"chain": shape_name, "trials": 200, "greville_holds_frac(first two layers)": grev / 200,
                 "median |(AB)^+ - B^+A^+|": float(np.median(gaps)),
                 "mean residual global": float(np.mean(rg)), "mean residual layerwise": float(np.mean(rl)),
                 "mean residual reachable-propagation": float(np.mean(rr)),
                 "max |x_reachable - x_global|": float(np.max(xgap_r))})
    print(rows[-1])
out["linear_chains"] = rows
save("exp_e_inverse", out)
