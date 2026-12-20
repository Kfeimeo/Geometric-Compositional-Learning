"""Copy predicted symLG files, rewriting only the path identifier (5th O field)
to the convention used by the CROHME 2023 ground truth (R, Sup, Sub, Above, Below, Inside).
Also reports which path tokens the GT dir and the prediction dir use."""
import sys, os, re, collections
sys.path.insert(0, "/home/user/Geometric-Compositional-Learning/src")
from geonesy.data.symlg import read_symlg
src, dst, gt = sys.argv[1:4]
AB = {"Right": "R", "Sup": "Sup", "Sub": "Sub", "Above": "Above", "Below": "Below", "Inside": "Inside"}
tok = re.compile(r"Above|Below|Inside|Sup|Sub|R|A|B|I|.")
for name, d in (("gt", gt), ("pred", src)):
    c = collections.Counter()
    for f in os.listdir(d):
        g = read_symlg(os.path.join(d, f))
        for p in g.paths.values():
            c.update(tok.findall(p[1:])); c["<first:%s>" % p[:1]] += 1
    print(name, dict(c))
os.makedirs(dst, exist_ok=True)
other = collections.Counter()
for f in sorted(os.listdir(src)):
    g = read_symlg(os.path.join(src, f)); cp = g.canonical_paths()
    out = []
    for line in open(os.path.join(src, f), encoding="utf-8").read().splitlines():
        if line.startswith("O,"):
            parts = [p.strip() for p in line.split(",")]
            nid = parts[1]
            for r in cp[nid]:
                if r not in AB: other[r] += 1
            parts[-1] = "O" + "".join(AB.get(r, r) for r in cp[nid])
            line = ", ".join(parts)
        out.append(line)
    open(os.path.join(dst, f), "w", encoding="utf-8").write("\n".join(out) + "\n")
print("relations outside table:", dict(other))
