import sys, os, json
sys.path.insert(0, "/home/user/Geometric-Compositional-Learning/src")
from geonesy.evaluation.metrics import symlg_compare
from geonesy.data.symlg import read_symlg
S = "/tmp/claude-0/s/072301340496/scratchpad"
G = "/home/user/data/crohme23/TC11_CROHME23/SymLG/val/CROHME2023_val"
P = sys.argv[1] if len(sys.argv) > 1 else "pred_lg"
lines = open(f"{S}/work/Results_{P}/RawMetrics.csv").read().splitlines()
off = {}
for a, b in zip(lines[0::2], lines[1::2]):
    stem = os.path.basename(a.split(",")[1])[:-3]
    f = b.split(","); off[stem] = dict(zip(f[0::2], f[1::2]))
rows = {}
for stem, m in off.items():
    o = symlg_compare(read_symlg(f"{S}/{P}/{stem}.lg"), read_symlg(f"{G}/{stem}.lg"))
    rows[stem] = dict(off_exact=int(m["D_B"]) == 0, off_struct=m["hasCorrectStructure"] == "1",
                      D_B=int(m["D_B"]), our_exact=o["exact"], our_struct=o["structure"],
                      our_err=o["path_graph_edit"])
n = len(rows)
print(n, "off exact", sum(r["off_exact"] for r in rows.values()), "off struct", sum(r["off_struct"] for r in rows.values()),
      "our exact", sum(r["our_exact"] for r in rows.values()), "our struct", sum(r["our_struct"] for r in rows.values()))
for k in ("exact", "struct"):
    d = [s for s, r in rows.items() if r["off_" + k] != r["our_" + k]]
    print(k, "disagree", len(d), "ours-only", sum(rows[s]["our_" + k] for s in d), "official-only", sum(rows[s]["off_" + k] for s in d))
    print(d[:12])
json.dump(rows, open(f"{S}/work/perfile_{P}.json", "w"), indent=0)
