## A. primitive reconstruction (280 val expressions, 3979 strokes)

| types | λ | rms [u] | max-err p50 | max-err p95 | prims/stroke | params/stroke | compression | ms/stroke | top-1 recall@.08 | top-3 recall@.08 |
|---|---|---|---|---|---|---|---|---|---|---|
| Segment | 0.25 | 0.2121 | 0.0771 | 0.8138 | 1.99 | 7.90 | 10.42 | 0.41 | 50.77% | 50.84% |
| Segment | 0.5 | 0.2122 | 0.0785 | 0.8138 | 1.95 | 7.77 | 10.61 | 0.40 | 50.41% | 50.82% |
| Segment | 1.0 | 0.2124 | 0.0830 | 0.8138 | 1.90 | 7.54 | 10.92 | 0.44 | 49.21% | 50.72% |
| Segment | 2.0 | 0.2129 | 0.0891 | 0.8138 | 1.83 | 7.28 | 11.31 | 0.33 | 47.15% | 50.54% |
| Segment+Arc | 0.25 | 0.0902 | 0.0329 | 0.2680 | 1.94 | 8.97 | 9.19 | 2.13 | 78.41% | 78.54% |
| Segment+Arc | 0.5 | 0.0906 | 0.0363 | 0.2680 | 1.89 | 8.63 | 9.54 | 2.09 | 78.21% | 78.49% |
| Segment+Arc | 1.0 | 0.0913 | 0.0421 | 0.2680 | 1.81 | 8.19 | 10.06 | 2.14 | 75.72% | 77.96% |
| Segment+Arc | 2.0 | 0.0925 | 0.0504 | 0.2680 | 1.73 | 7.76 | 10.62 | 2.25 | 70.55% | 76.38% |
| Segment+Arc+Bezier | 0.25 | 0.0373 | 0.0289 | 0.1297 | 1.86 | 10.17 | 8.10 | 2.61 | 89.65% | 89.85% |
| Segment+Arc+Bezier | 0.5 | 0.0383 | 0.0336 | 0.1300 | 1.79 | 9.52 | 8.65 | 2.57 | 89.34% | 89.85% |
| Segment+Arc+Bezier | 1.0 | 0.0403 | 0.0396 | 0.1329 | 1.70 | 8.85 | 9.31 | 2.60 | 85.80% | 89.32% |
| Segment+Arc+Bezier | 2.0 | 0.0436 | 0.0486 | 0.1374 | 1.61 | 8.24 | 10.00 | 2.75 | 77.36% | 86.93% |

primitive type counts at default setting: {'Bezier': 1664, 'Arc': 2920, 'Segment': 2442, 'Dot': 101}

## B. canonicalisation (250 real stroke programs x 8 variants)

**float_exact_variants**: 2250 candidates, 18312 tree nodes

| method | unique representatives | groups fully merged | seconds | peak MB | notes |
|---|---|---|---|---|---|
| none (structural identity) | 2151 | – | – | – | – |
| hash-consing (DAG sharing) | 2151 | – | – | – | DAG nodes 8350 (sharing x2.19) |
| algebraic | 250 | 250/250 | 2.38 | 17.7 | mean size 4.39; max deviation 1.1e-14 |
| algebraic+geometric | 250 | 250/250 | 1.32 | 0.1 | mean size 4.39; max deviation 1.1e-14 |
| e-graph (250 groups) | 250 | 250/250 | 142.68 | 43.1 | e-nodes 83396; stops {'saturated': 224, 'iteration limit': 20, 'time limit': 6}; max deviation 7.1e-15 |

**inexact_variants**: 2250 candidates, 18557 tree nodes

| method | unique representatives | groups fully merged | seconds | peak MB | notes |
|---|---|---|---|---|---|
| none (structural identity) | 2177 | – | – | – | – |
| hash-consing (DAG sharing) | 2177 | – | – | – | DAG nodes 9172 (sharing x2.02) |
| algebraic | 1180 | 3/250 | 2.87 | 18.7 | mean size 5.68; max deviation 1.8e-14 |
| algebraic+geometric | 573 | 62/250 | 2.56 | 2.0 | mean size 4.39; max deviation 1.8e-14 |
| e-graph (100 groups) | 153 | 60/100 | 319.87 | 266.3 | e-nodes 370987; stops {'time limit': 72, 'node limit': 27, 'saturated': 1}; max deviation 7.1e-15 |

## C. isolated symbols (ground-truth segmentation)

| split/subset | symbols | top-1 | top-5 | top confusions (gt→pred ×n) |
|---|---|---|---|---|
| val/CROHME2016_test | 12189 | 87.71% | 98.57% | `1`→`|` ×126, `x`→`\times` ×66, `1`→`,` ×64, `2`→`z` ×42, `n`→`m` ×32, `\times`→`x` ×28 |
| val/CROHME2023_val | 5669 | 86.19% | 98.17% | `1`→`|` ×59, `1`→`(` ×34, `1`→`,` ×31, `+`→`t` ×30, `|`→`1` ×21, `\times`→`x` ×14 |
| test/CROHME2019_test | 12534 | 88.26% | 98.72% | `1`→`|` ×66, `2`→`z` ×51, `1`→`,` ×39, `+`→`t` ×35, `1`→`7` ×30, `C`→`c` ×22 |
| test/CROHME2023_test | 22914 | 87.07% | 98.39% | `1`→`|` ×295, `1`→`(` ×162, `1`→`,` ×100, `2`→`z` ×61, `1`→`/` ×59, `+`→`t` ×56 |

## D. expression-level (self-implemented SymLG-set metrics)

| split/subset/mode | n | ExpRate | structure | ≤1 err | ≤2 err | mean TED | cls acc | seg | s/expr |
|---|---|---|---|---|---|---|---|---|
| val/CROHME2016_test/auto | 1147 | 24.67% | 37.40% | 32.08% | 41.94% | 3.91 | 90.06% | 0.090 |
| val/CROHME2016_test/oracle_seg | 1147 | 40.80% | 66.96% | 56.50% | 65.82% | 2.21 | 90.05% | 0.009 |
| val/CROHME2016_test/oracle_seg+label | 1147 | 75.68% | 76.37% | 76.11% | 80.03% | 0.90 | 100.00% | 0.007 |
| val/CROHME2023_val/auto | 555 | 20.90% | 34.23% | 31.17% | 36.94% | 4.54 | 88.52% | 0.082 |
| val/CROHME2023_val/oracle_seg | 555 | 37.12% | 61.98% | 53.87% | 61.08% | 2.34 | 89.39% | 0.009 |
| val/CROHME2023_val/oracle_seg+label | 555 | 74.77% | 74.77% | 74.95% | 78.92% | 1.10 | 100.00% | 0.007 |
| test/CROHME2019_test/auto | 1199 | 25.35% | 39.12% | 34.95% | 42.79% | 3.96 | 90.31% | 0.083 |
| test/CROHME2019_test/oracle_seg | 1198 | 40.98% | 66.86% | 57.18% | 65.19% | 2.21 | 90.40% | 0.009 |
| test/CROHME2019_test/oracle_seg+label | 1198 | 75.21% | 75.29% | 75.21% | 78.80% | 1.03 | 100.00% | 0.007 |
| test/CROHME2023_test/auto | 2299 | 25.05% | 37.28% | 33.71% | 40.32% | 3.92 | 89.89% | 0.081 |
| test/CROHME2023_test/oracle_seg | 2299 | 43.15% | 65.85% | 57.94% | 64.85% | 2.21 | 90.15% | 0.008 |
| test/CROHME2023_test/oracle_seg+label | 2299 | 75.55% | 75.90% | 75.69% | 79.73% | 1.03 | 100.00% | 0.007 |

stroke-level P/R/F for test/CROHME2023_test/auto: {"symlg_symbol": {"precision": 0.4950122580099755, "recall": 0.5118220357501857, "f1": 0.5032768215904941}, "symlg_relation": {"precision": 0.733039936326607, "recall": 0.761712478715641, "f1": 0.7471012072338599}, "segmentation": {"precision": 0.8562431312875137, "recall": 0.886443199719937, "f1": 0.8710814878520748}, "symbol_seg+class": {"precision": 0.769718488460563, "recall": 0.7968667950288815, "f1": 0.7830574070092453}, "stroke_relation": {"precision": 0.6692729060349267, "recall": 0.7100988525160201, "f1": 0.6890817064352857}}

## E. inverse propagation (prototype learning on real train strokes)

**class `(`** – params 172, residuals 2560, initial loss 64729.2, best loss 1.6665 (rms 0.051 u), Jacobian null-space dim at solution 4, |Δloss| along gauge orbit 1.1e-15

| method | final loss | iterations | iters to within 1% | seconds | monotone | update types |
|---|---|---|---|---|---|---|
| hybrid inverse (A+B+C) | 1.6665 | 4 | 1 | 0.077 | True | exact 49%, set-valued 1%, geometric 49% |
| GD fixed lr=0.001 (best of grid) | 102.4019 | 3000 | – | 3.587 | True | local 100% |
| normalized GD L2 + line search | 77.6936 | 3000 | – | 3.763 | True | local 100% |
| normalized GD L1 (coordinate) | 187.7412 | 3000 | – | 3.643 | True | local 100% |
| normalized GD Linf (sign) | 78.5327 | 3000 | – | 3.685 | True | local 100% |
| normalized GD weighted (diag GN metric) | 4.6092 | 3000 | – | 4.979 | True | local 100% |
| normalized GD L2 + dimension scales | 4.6092 | 3000 | – | 3.761 | True | local 100% |
| normalized GD L2 + trust region 0.5 | 79.8879 | 3000 | – | 3.777 | True | local 100% |
| damped Gauss-Newton (LM) | 1.6665 | 7 | 4 | 4.707 | True | approximate 100% |
| pseudo-inverse GN (undamped, min-norm) | 1.6665 | 11 | 4 | 1.564 | True | approximate 100% |

**class `2`** – params 172, residuals 2560, initial loss 81065.4, best loss 11.1117 (rms 0.132 u), Jacobian null-space dim at solution 4, |Δloss| along gauge orbit 3.6e-15

| method | final loss | iterations | iters to within 1% | seconds | monotone | update types |
|---|---|---|---|---|---|---|
| hybrid inverse (A+B+C) | 11.1117 | 8 | 2 | 0.001 | True | exact 49%, set-valued 1%, geometric 49% |
| GD fixed lr=0.0003 (best of grid) | 49.4012 | 3000 | – | 3.557 | True | local 100% |
| normalized GD L2 + line search | 48.9754 | 3000 | – | 3.808 | True | local 100% |
| normalized GD L1 (coordinate) | 50.2381 | 3000 | – | 3.795 | True | local 100% |
| normalized GD Linf (sign) | 46.3827 | 3000 | – | 3.715 | True | local 100% |
| normalized GD weighted (diag GN metric) | 22.4065 | 3000 | – | 12.297 | True | local 100% |
| normalized GD L2 + dimension scales | 22.4065 | 3000 | – | 3.936 | True | local 100% |
| normalized GD L2 + trust region 0.5 | 48.9866 | 3000 | – | 3.755 | True | local 100% |
| damped Gauss-Newton (LM) | 11.1117 | 13 | 3 | 3.422 | True | approximate 100% |
| pseudo-inverse GN (undamped, min-norm) | 11.1117 | 24 | 3 | 0.633 | True | approximate 100% |

**class `S`** – params 172, residuals 2560, initial loss 9880.3, best loss 19.5562 (rms 0.175 u), Jacobian null-space dim at solution 4, |Δloss| along gauge orbit 0.0e+00

| method | final loss | iterations | iters to within 1% | seconds | monotone | update types |
|---|---|---|---|---|---|---|
| hybrid inverse (A+B+C) | 19.5562 | 6 | 1 | 0.001 | True | exact 49%, set-valued 1%, geometric 49% |
| GD fixed lr=0.003 (best of grid) | 19.5562 | 3000 | 1295 | 3.660 | False | local 100% |
| normalized GD L2 + line search | 19.5563 | 3000 | 1507 | 3.797 | True | local 100% |
| normalized GD L1 (coordinate) | 92.0529 | 3000 | – | 3.792 | True | local 100% |
| normalized GD Linf (sign) | 28.8430 | 3000 | – | 3.633 | True | local 100% |
| normalized GD weighted (diag GN metric) | 19.5562 | 2211 | 356 | 3.638 | True | local 100% |
| normalized GD L2 + dimension scales | 19.5562 | 2238 | 356 | 2.688 | True | local 100% |
| normalized GD L2 + trust region 0.5 | 19.5564 | 3000 | 1573 | 3.695 | True | local 100% |
| damped Gauss-Newton (LM) | 19.5562 | 11 | 3 | 0.278 | True | approximate 100% |
| pseudo-inverse GN (undamped, min-norm) | 19.5562 | 18 | 3 | 0.432 | True | approximate 100% |

**linear chains (200 random trials each)**

| chain | trials | greville_holds_frac(first two layers) | median |(AB)^+ - B^+A^+| | mean residual global | mean residual layerwise | mean residual reachable-propagation | max |x_reachable - x_global| |
|---|---|---|---|---|---|---|---|
| wide-narrow-wide 6>3>6>4 | 200 | 1.0000 | 6.4e-16 | 0.8642 | 1.5775 | 0.8642 | 4.3e-14 |
| full-rank square 5>5>5 | 200 | 1.0000 | 1.9e-14 | 4.2e-14 | 5.8e-14 | 1.6e-13 | 8.2e-10 |
| expanding 3>5>8 | 200 | 0.0e+00 | 0.4208 | 2.1451 | 2.5780 | 2.1451 | 2.4e-14 |
| contracting 8>5>3 | 200 | 0.0e+00 | 0.4241 | 1.3e-15 | 2.3e-15 | 4.5e-15 | 1.0e-14 |
| bottleneck 6>2>6 | 200 | 1.0000 | 2.1e-16 | 1.9289 | 1.9289 | 1.9289 | 1.4e-15 |

## F. concept libraries (39539 train / 17858 held-out val symbol programs, 5.36 bits/token)

| library | #concepts | train total bits | held-out total bits | held-out tokens/symbol | lossless | val top-1 (+concept counts) |
|---|---|---|---|---|---|---|
| none (fixed primitives) | 0 | 2154213 | 917770 | 9.59 | True | 88.01% |
| manual | 6 | 2062165 | 878847 | 9.18 | True | 87.41% |
| auto (mined) | 12 | 1891918 | 816105 | 8.52 | True | 87.08% |
| hybrid (manual + mined) | 18 | 1880126 | 804169 | 8.40 | True | 85.71% |

**auto (mined)**

| concept | train uses | held-out uses | classes using it (held-out) |
|---|---|---|---|
| `C1(Dir, Dir) -> Curve* := Join(Arc(?0:Dir, cw, 1q), Arc(?1:Dir, cw, 1q))   [anti-unification]` | 1837 | 761 | 60 |
| `C2(Dir, Dir) -> Curve* := Join(Arc(?0:Dir, ccw, 1q), Arc(?1:Dir, ccw, 1q))   [anti-unification]` | 1731 | 755 | 47 |
| `C3(Dir, Dir) -> Curve* := Join(Seg(?0:Dir), Seg(?1:Dir))   [anti-unification]` | 5015 | 1575 | 79 |
| `C4(Dir, Dir) -> Curve* := Join(Arc(?0:Dir, ccw, 1q), Seg(?1:Dir))   [anti-unification]` | 1925 | 630 | 69 |
| `C5(Dir, Dir) -> Curve* := Join(Arc(?0:Dir, cw, 1q), Seg(?1:Dir))   [anti-unification]` | 1872 | 751 | 71 |
| `C6(Dir, Dir) -> Curve* := Join(Seg(?0:Dir), Arc(?1:Dir, cw, 1q))   [anti-unification]` | 1079 | 324 | 64 |
| `C7(Dir, Dir) -> Curve* := Join(Seg(?0:Dir), Arc(?1:Dir, ccw, 1q))   [anti-unification]` | 1036 | 430 | 58 |
| `C8(Dir, Dir) -> Curve* := Join(Arc(?0:Dir, cw, 2q), Arc(?1:Dir, cw, 1q))   [anti-unification]` | 394 | 193 | 30 |
| `C9(Dir, Dir) -> Curve* := Join(Arc(?0:Dir, ccw, 2q), Arc(?1:Dir, ccw, 1q))   [anti-unification]` | 372 | 131 | 26 |
| `C10(Dir) -> Curve* := Join(Bez(?0:Dir, ↙, ccw), Seg(→))   [anti-unification]` | 427 | 197 | 7 |
| `C11(Dir, Dir) -> Curve* := Join(Bez(?0:Dir, ←, ccw), Seg(?1:Dir))   [anti-unification]` | 551 | 211 | 24 |
| `C12(Dir, Dir) -> Curve* := Join(Seg(?0:Dir), Bez(?1:Dir, ↙, ccw))   [anti-unification]` | 426 | 159 | 26 |

**hybrid (manual + mined)**

| concept | train uses | held-out uses | classes using it (held-out) |
|---|---|---|---|
| `ParallelPair(Dir) -> Curve := Strokes(Seg(?0:Dir), Seg(?0:Dir))   [manual]` | 600 | 353 | 3 |
| `Cross(Dir, Dir) -> Curve := Strokes(Seg(?0:Dir), Seg(?1:Dir))   [manual]` | 723 | 434 | 12 |
| `Loop(Dir, Turn) -> Curve := Arc(?0:Dir, ?1:Turn, 4q)   [manual]` | 1409 | 570 | 36 |
| `Hook(Dir, Dir, Turn, Sweep) -> Curve* := Join(Seg(?0:Dir), Arc(?1:Dir, ?2:Turn, ?3:Sweep))   [manual]` | 5781 | 2114 | 93 |
| `Wave(Dir, Sweep, Dir, Sweep) -> Curve* := Join(Arc(?0:Dir, cw, ?1:Sweep), Arc(?2:Dir, ccw, ?3:Sweep))   [manual]` | 792 | 449 | 52 |
| `Corner(Dir, Dir) -> Curve* := Join(Seg(?0:Dir), Seg(?1:Dir))   [manual]` | 4410 | 1348 | 79 |
| `H1(Dir, Dir) -> Curve* := Join(Arc(?0:Dir, cw, 1q), Arc(?1:Dir, cw, 1q))   [anti-unification]` | 1507 | 645 | 56 |
| `H2(Dir, Dir) -> Curve* := Join(Arc(?0:Dir, ccw, 1q), Arc(?1:Dir, ccw, 1q))   [anti-unification]` | 1266 | 564 | 42 |
| `H3(Dir, Dir) -> Curve* := Join(Arc(?0:Dir, cw, 1q), Seg(?1:Dir))   [anti-unification]` | 1463 | 616 | 66 |
| `H4(Dir, Dir) -> Curve* := Join(Arc(?0:Dir, ccw, 1q), Seg(?1:Dir))   [anti-unification]` | 1244 | 397 | 59 |
| `H5(Dir) -> Curve* := Join(Bez(?0:Dir, ↙, ccw), Seg(→))   [anti-unification]` | 423 | 195 | 7 |
| `H6(Dir, Dir) -> Curve* := Join(Bez(?0:Dir, ←, ccw), Seg(?1:Dir))   [anti-unification]` | 537 | 208 | 24 |
| `H7(Dir, Dir) -> Curve* := Join(Arc(?0:Dir, cw, 1q), Arc(?1:Dir, cw, 2q))   [anti-unification]` | 349 | 160 | 27 |
| `H8(Dir, Dir) -> Curve* := Join(Bez(?0:Dir, ?0:Dir, s), Seg(?1:Dir))   [anti-unification]` | 582 | 171 | 44 |
| `H9(Dir, Dir) -> Curve* := Join(Arc(?0:Dir, ccw, 2q), Arc(?1:Dir, ccw, 1q))   [anti-unification]` | 298 | 103 | 20 |
| `H10(Dir, Dir) -> Curve* := Join(Seg(?0:Dir), Bez(?1:Dir, ↙, ccw))   [anti-unification]` | 428 | 161 | 27 |
| `H11(Dir, Dir) -> Curve* := Join(Arc(?0:Dir, cw, 2q), Arc(?1:Dir, cw, 1q))   [anti-unification]` | 262 | 122 | 22 |
| `H12(Dir) -> Curve* := Join(Seg(↓), Bez(↑, ?0:Dir, ccw))   [anti-unification]` | 305 | 159 | 16 |

**manual**

| concept | train uses | held-out uses | classes using it (held-out) |
|---|---|---|---|
| `ParallelPair(Dir) -> Curve := Strokes(Seg(?0:Dir), Seg(?0:Dir))   [manual]` | 600 | 353 | 3 |
| `Cross(Dir, Dir) -> Curve := Strokes(Seg(?0:Dir), Seg(?1:Dir))   [manual]` | 723 | 434 | 12 |
| `Loop(Dir, Turn) -> Curve := Arc(?0:Dir, ?1:Turn, 4q)   [manual]` | 1409 | 570 | 36 |
| `Hook(Dir, Dir, Turn, Sweep) -> Curve* := Join(Seg(?0:Dir), Arc(?1:Dir, ?2:Turn, ?3:Sweep))   [manual]` | 5781 | 2114 | 93 |
| `Wave(Dir, Sweep, Dir, Sweep) -> Curve* := Join(Arc(?0:Dir, cw, ?1:Sweep), Arc(?2:Dir, ccw, ?3:Sweep))   [manual]` | 792 | 449 | 52 |
| `Corner(Dir, Dir) -> Curve* := Join(Seg(?0:Dir), Seg(?1:Dir))   [manual]` | 4410 | 1348 | 79 |

## G. compositional generalisation (non-official splits)

| split | bucket | n (before cap 600) | train expr | auto: restricted | auto: full | oracle seg+label: restricted | oracle seg+label: full |
|---|---|---|---|---|---|---|---|
| length (train: <=8 symbols; test: >8 symbols) | ood | 902 | 6114 | 10.33% | 14.17% | 58.83% | 64.50% |
| length (train: <=8 symbols; test: >8 symbols) | iid | 790 | 6114 | 35.33% | 34.00% | 87.00% | 87.83% |
| depth (train: nesting depth <=1; test: depth >=2) | ood | 288 | 9590 | 6.94% | 10.42% | 48.26% | 56.94% |
| depth (train: nesting depth <=1; test: depth >=2) | iid | 1404 | 9590 | 27.50% | 27.83% | 81.33% | 79.17% |
| combination (train: no superscript on ')'; test: has it) | ood | 88 | 11426 | 4.55% | 13.64% | 26.14% | 71.59% |
| combination (train: no superscript on ')'; test: has it) | iid | 1604 | 11426 | 22.50% | 23.17% | 74.67% | 74.83% |

## offline probe

{"n": 119, "expression_rate": 0.0, "structure_rate": 0.0, "mean_polylines": 43.80672268907563, "seconds_per_image": 0.635736994382714, "note": "online-trained model applied to skeleton polylines ordered left-to-right; no offline training"}
