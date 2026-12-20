"""Experiment F – concept libraries: none / manual / automatic / hybrid."""
import math, time
from collections import Counter, defaultdict
import numpy as np
from common import save, need_data, CACHE
from geonesy.concepts.anti_unification import Var
from geonesy.concepts.library import Concept, Library
from geonesy.concepts.mining import MiningConfig, mine
from geonesy.concepts.programs import Dir, Sweep, Turn, show, symbol_program
from geonesy.core.expression import Expr
from geonesy.data.inkml import read_annotated
from geonesy.recognition.cache import load_summaries
from geonesy.recognition.dataset import gt_groups
from geonesy.recognition.features import symbol_features
from geonesy.recognition.symbols import GaussianMixtureClassifier

need_data()


def corpus_of(split, step, limit):
    items, summ = load_summaries(split, CACHE)
    progs, labs, feats = [], [], []
    for it, es in list(zip(items, summ))[::step][:limit]:
        if isinstance(es, Exception):
            continue
        ann = read_annotated(it.inkml)
        for lab, idx, _ in gt_groups(ann, es):
            progs.append(symbol_program(es, idx)); labs.append(lab); feats.append(symbol_features(es, idx))
    return progs, labs, np.array(feats)


tr_p, tr_l, tr_X = corpus_of("train", 3, 4000)
va_p, va_l, va_X = corpus_of("val", 1, 1702)
print("symbols:", len(tr_p), len(va_p), "unique programs:", len(set(tr_p)), len(set(va_p)))
D, T, S, C = "Dir", "Turn", "Sweep", "Curve"
seg = lambda i: Expr("Seg", (Var(i, D),))


def manual_library():
    """Hand-written Level-2 concepts (qualitative versions of the names in the spec)."""
    L = Library()
    L.add(Concept("ParallelPair", Expr("Strokes", (seg(0), seg(0))), False, (D,), origin="manual"))
    L.add(Concept("Cross", Expr("Strokes", (seg(0), seg(1))), False, (D, D), origin="manual"))
    L.add(Concept("Loop", Expr("Arc", (Var(0, D), Var(1, T), Sweep(4))), False, (D, T), origin="manual"))
    L.add(Concept("Hook", Expr("Join", (seg(0), Expr("Arc", (Var(1, D), Var(2, T), Var(3, S))))), True, (D, D, T, S), origin="manual"))
    L.add(Concept("Wave", Expr("Join", (Expr("Arc", (Var(0, D), Turn("cw"), Var(1, S))), Expr("Arc", (Var(2, D), Turn("ccw"), Var(3, S))))), True, (D, S, D, S), origin="manual"))
    L.add(Concept("Corner", Expr("Join", (seg(0), seg(1))), True, (D, D), origin="manual"))
    return L


cfg = MiningConfig(max_concepts=12, min_uses=20)
tr_c = Counter(tr_p)
t0 = time.time(); auto, hist_auto = mine(tr_c, cfg); t_auto = time.time() - t0
man = manual_library()
pre = Counter()
for p, n in tr_c.items():
    pre[man.compress(p)] += n
t0 = time.time(); extra, hist_h = mine(pre, cfg); t_h = time.time() - t0
hyb = Library(list(man.concepts))
for c in extra.concepts:
    c.name = "H" + c.name[1:]
# rename Calls inside mined bodies consistently
def ren(e):
    if e.op == "Call" and e.params[0].startswith("C") and e.params[0][1:].isdigit():
        return Expr("Call", tuple(ren(a) for a in e.args), ("H" + e.params[0][1:],))
    return Expr(e.op, tuple(ren(a) for a in e.args), e.params) if e.args else e
for c in extra.concepts:
    c.body = ren(c.body)
    hyb.add(c)
libs = {"none (fixed primitives)": Library(), "manual": man, "auto (mined)": auto, "hybrid (manual + mined)": hyb}
vocab = set()
for p in set(tr_p) | set(va_p):
    for s in p.subterms():
        vocab.add((s.op, s.params))
bits = math.log2(len(vocab) + 20)
out = {"n_train_symbols": len(tr_p), "n_val_symbols": len(va_p), "bits_per_token": bits,
       "mining_seconds": {"auto": t_auto, "hybrid": t_h}, "libraries": {}}
for name, lib in libs.items():
    r = {}
    for split, progs, labs in (("train", tr_p, tr_l), ("val_heldout", va_p, va_l)):
        memo = {}
        comp = [memo.setdefault(p, lib.compress(p)) if p not in memo else memo[p] for p in progs]
        lossless = all(lib.expand(c) is p for p, c in list(memo.items())[:3000])
        pb = sum(c.size for c in comp) * bits
        lb = sum(c.body.size + 1 for c in lib.concepts) * bits
        uses = Counter(); where = defaultdict(set)
        for c, lab in zip(comp, labs):
            for k, n in lib.count_uses(c).items():
                uses[k] += n; where[k].add(lab)
        r[split] = {"program_bits": pb, "library_bits": lb, "total_bits": pb + lb,
                    "mean_tokens_per_symbol": float(np.mean([c.size for c in comp])), "lossless_expand": bool(lossless),
                    "uses": dict(uses), "n_classes_using": {k: len(v) for k, v in where.items()}}
        r[split + "_comp"] = comp
    # recognition effect: append concept-use counts to the 110 explicit features
    names = [c.name for c in lib.concepts]
    def aug(X, comp):
        if not names:
            return X
        Z = np.zeros((len(comp), len(names)))
        for i, c in enumerate(comp):
            for k, n in lib.count_uses(c).items():
                Z[i, names.index(k)] = n
        return np.hstack([X, Z])
    Xtr, Xva = aug(tr_X, r.pop("train_comp")), aug(va_X, r.pop("val_heldout_comp"))
    clf = GaussianMixtureClassifier(per_component=30, max_components=24, shrink=0.4).fit(Xtr, tr_l)
    lp = clf.log_posterior(Xva)
    pred = np.array(clf.classes)[np.argmax(lp, 1)]
    r["val_top1_with_concept_count_features"] = float((pred == np.array(va_l)).mean())
    r["concepts"] = [c.describe() + f"   [{c.origin}]" for c in lib.concepts]
    out["libraries"][name] = r
    print(f"{name:26s} train_total={r['train']['total_bits']:.0f} val_total={r['val_heldout']['total_bits']:.0f} "
          f"tok/sym={r['val_heldout']['mean_tokens_per_symbol']:.2f} lossless={r['train']['lossless_expand']} "
          f"top1={r['val_top1_with_concept_count_features']:.4f}")
out["auto_history"] = hist_auto
save("exp_f_concepts", out)
