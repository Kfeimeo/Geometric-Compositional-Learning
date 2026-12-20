"""Markdown tables for the corner-canonical hypothesis (docs/v02_findings.md, section 17) from result files."""
import sys
from common import *

OD = OUT / "experiment_k"
DESC = {"C2w": ("切+接", "时间连续 ≤8 段 / I+T+R"), "C2dw": ("切+接", "时间连续 ≤8 段 / I+T+R+D"), "C4": ("切+接", "空间 ≤6 段 / I+T+R"), "C4d": ("切+接", "空间 ≤6 段 / I+T+R+D"),
        "Cd2w": ("切+接+方向", "时间连续 / I+T+R"), "Cd2dw": ("切+接+方向", "时间连续 / I+T+R+D"), "Cd4d": ("切+接+方向", "空间 / I+T+R+D"),
        "Cx4": ("切+接+方向+顺序", "空间 / I+T+R"), "Cx4d": ("切+接+方向+顺序", "空间 / I+T+R+D"),
        "Cd2w_t": ("切+接+方向", "Cd2w 调权后"), "Cx4d_t": ("切+接+方向+顺序", "Cx4d 调权后")}


def dev():
    rows = {r["system"]: r for r in read_rows(OD / f"experiment_k_{DEV_SUBSET}.csv")}
    out = []
    for n in ["K0", "K2dw_t", "K4"] + list(DESC):
        r = rows[n]; f = lambda k: float(r[k])
        d = DESC.get(n) or ("—", {"K0": "v0.1", "K2dw_t": "第一轮：时间连续 / I+T+R+D，调权", "K4": "第一轮：空间 / I+T+R"}[n])
        delta = "—" if n == "K0" else f"{100 * f('delta_vs_K0'):+.1f} [{100 * f('delta_lo'):+.1f}, {100 * f('delta_hi'):+.1f}]"
        cr = "—" if n == "K0" else f"{f('cand_recall'):.3f}"
        out.append(f"| {n} | {d[0]} | {d[1]} | {f('expression_rate'):.4f} | {delta} | {f('seg_f1'):.3f} | {cr} | {f('seconds_median'):.2f} s |")
    return "\n".join(out)


def htab():
    cols = [("v01", "v0.1"), ("K2dw_t_quick", "K2dw_t"), ("K4_quick", "K4"), ("Cd2w0_t_quick", "Cd2w（笔内顺序未规范，修正前）"), ("Cd2w_t_quick", "Cd2w_t"), ("Cx4d_t_quick", "Cx4d_t")]
    H = {}
    for tag, lab in cols:
        p = OUT / f"experiment_h/summary_{tag}.csv"
        if p.exists():
            H[lab] = {r["variant"]: r for r in read_rows(p)}
    var = [("identity", "原始"), ("H1_subprims_uniform_k3", "图元切成 3 段"), ("H2_split_exact_k2", "每笔切成 2 笔"), ("H2_split_exact_k3", "每笔切成 3 笔"),
           ("H2_split_refit_k2", "切 2 笔后重拟合"), ("H3_resample_x2.0", "重采样 ×2（重拟合）"), ("H4_reverse_all", "全部笔画反向"), ("H5_permute_global", "全局乱序"),
           ("H5_permute_dots_bars_last", "点和横最后写"), ("H6_merge_exact", "同符号笔画合并"), ("H8_duplicate", "重复描画")]
    out = ["| 变换 | " + " | ".join(H) + " |", "|---" * (len(H) + 1) + "|"]
    for v, lab in var:
        cells = []
        for h in H.values():
            r = h.get(v)
            cells.append(f"{float(r['acc']):.3f} / {float(r['sir_expr']):.2f}" if r and r.get("acc") not in ("", None) else "—")
        out.append(f"| {lab} | " + " | ".join(cells) + " |")
    ctl = []
    for h in H.values():
        v = [float(h[c]["sir_expr"]) for c in ("H10_del_frac_bar", "H10_sup_to_baseline") if c in h]
        ctl.append(" / ".join(f"{x:.2f}" for x in v) if v else "—")
    out.append("| 阴性对照（删分数线 / 上标挪到基线）的 SIR | " + " | ".join(ctl) + " |")
    return "\n".join(out)


if __name__ == "__main__":
    print(dev() if sys.argv[1] == "dev" else htab())
