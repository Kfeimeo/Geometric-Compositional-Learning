"""Matplotlib visualisations of every intermediate representation."""
from __future__ import annotations

import numpy as np

from ..core.backend import to_numpy

KIND_COLOR = {"Dot": "#d62728", "Segment": "#1f77b4", "Arc": "#2ca02c", "Bezier": "#ff7f0e"}


def _ax(ax):
    ax.set_aspect("equal"); ax.invert_yaxis(); ax.axis("off")


def plot_ink(ax, strokes, color="k", lw=1.0, number=False):
    for i, s in enumerate(strokes):
        s = np.asarray(s)
        if len(s) == 0:
            continue
        ax.plot(s[:, 0], s[:, 1], color=color, lw=lw, marker="." if len(s) == 1 else None)
        if number:
            ax.text(s[0, 0], s[0, 1], str(i), fontsize=6, color="gray")
    _ax(ax)


def plot_fit(ax, fits, show_points=True, show_residual=False):
    """fits: list[StrokeFit] (normalised coordinates).  Primitives coloured by
    type, breakpoints as black ticks; optional raw samples / residual segments."""
    for f in fits:
        if show_points:
            ax.plot(f.points[:, 0], f.points[:, 1], ".", color="0.75", ms=2, zorder=1)
        for p in f.prims:
            c = to_numpy(p.curve.sample(40))
            if p.kind == "Dot":
                ax.plot(c[:1, 0], c[:1, 1], "o", color=KIND_COLOR["Dot"], ms=4, zorder=3)
            else:
                ax.plot(c[:, 0], c[:, 1], color=KIND_COLOR[p.kind], lw=1.6, zorder=2)
                ax.plot(c[[0, -1], 0], c[[0, -1], 1], "k|", ms=5, zorder=3)
            if show_residual and p.kind != "Dot":
                seg = f.points[p.lo:p.hi + 1]
                q = to_numpy(p.curve.sample(len(seg)))[:, :2]
                for a, b in zip(seg, q):
                    ax.plot([a[0], b[0]], [a[1], b[1]], color="r", lw=0.4, zorder=1)
    _ax(ax)


def plot_symbols(ax, es, symbols, unexplained=()):
    """Stroke grouping + labels on top of the primitive summary."""
    cmap = __import__("matplotlib").colormaps["tab10"]
    owner = {i: k for k, s in enumerate(symbols) for i in s.strokes}
    for i, st in enumerate(es.strokes):
        if st is None:
            continue
        col = "0.6" if i in unexplained or i not in owner else cmap(owner[i] % 10)
        for p in st.prims:
            ax.plot(p.pts[:, 0], p.pts[:, 1], color=col, lw=1.4, marker="o" if p.kind == 0 else None, ms=3)
    for s in symbols:
        x0, y0, x1, y1 = s.bbox
        ax.add_patch(__import__("matplotlib").patches.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="0.5", lw=0.4, ls=":"))
        ax.text(x0, y0 - 0.08, s.label, fontsize=7, color="k")
    _ax(ax)


def plot_relations(ax, symbols, edges):
    """Relation (SLT) edges between symbol centres."""
    ctr = {s.sid: ((s.bbox[0] + s.bbox[2]) / 2, (s.bbox[1] + s.bbox[3]) / 2) for s in symbols}
    col = {"Right": "0.4", "Sup": "tab:red", "Sub": "tab:blue", "Above": "tab:green", "Below": "tab:purple", "Inside": "tab:orange"}
    for p, c, r in edges:
        ax.annotate("", xy=ctr[c], xytext=ctr[p], arrowprops=dict(arrowstyle="->", color=col.get(r, "k"), lw=0.8))
        ax.text((ctr[p][0] + ctr[c][0]) / 2, (ctr[p][1] + ctr[c][1]) / 2, r, fontsize=5, color=col.get(r, "k"))


def tree_text(node, indent=0, rel="") -> str:
    """ASCII rendering of an LNode relation tree."""
    if node is None:
        return ""
    out = " " * indent + (f"-{rel}-> " if rel else "") + node.label + "\n"
    for r, c in node.children.items():
        out += tree_text(c, indent + 2, r)
    return out


def egraph_dot(eg, max_classes=60) -> str:
    """Graphviz DOT text of an e-graph (clusters = e-classes)."""
    lines = ["digraph egraph { compound=true; node [shape=box, fontsize=9];"]
    ids = list(eg.classes)[:max_classes]
    for cid in ids:
        lines.append(f'subgraph cluster_{cid} {{ label="e{cid}"; style=dashed;')
        for k, n in enumerate(eg.classes[cid]):
            op, params = n[0], n[1]
            lines.append(f'n{cid}_{k} [label="{op}{" …" if params else ""}"];')
        lines.append("}")
    for cid in ids:
        for k, n in enumerate(eg.classes[cid]):
            for ch in n[2]:
                ch = eg.find(ch)
                if ch in ids:
                    lines.append(f"n{cid}_{k} -> n{ch}_0 [lhead=cluster_{ch}];")
    lines.append("}")
    return "\n".join(lines)


def plot_loss_curves(ax, curves: dict, floor=None):
    for name, h in curves.items():
        h = np.asarray(h, float)
        ax.semilogy(np.arange(len(h)), h - (floor or 0) + 1e-12, label=name, lw=1.2)
    ax.set_xscale("symlog"); ax.set_xlabel("iteration"); ax.set_ylabel("loss - best" if floor else "loss")
    ax.legend(fontsize=6)
