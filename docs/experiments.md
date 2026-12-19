# 实验报告（GeoNeSy v0.1）

**所有数字来自本仓库脚本的实际运行**；表格由 `scripts/make_report.py` 从 `results/*.json` 自动生成，
原始日志在 `results/*.log`。指标为自实现（`geonesy/evaluation/metrics.py`），**不是官方 lgeval**。
运行环境：4 核 CPU 容器，无 GPU；计时数字是在其他作业可能并行的情况下测得，只具参考意义。

复现：`python scripts/train.py --config configs/crohme.yaml`，然后依次运行 `experiments/exp_*.py`、
`experiments/failure_analysis.py`，最后 `python scripts/make_report.py`。

## 0. 数据与训练

官方划分（`scripts/inspect_crohme.py`）：

| 划分 | 表达式 | 符号 | 笔画 | 类别数 | 非时间连续符号 | MathML 解析树 = SymLG 真值 |
|---|---|---|---|---|---|---|
| train | 12024 | 118999 | 166994 | 101 | 547 | 11937/11984 |
| val | 1702 | 17860 | 24406 | 103 | 77 | 1605/1692 |
| test | 3499 | 35450 | 48449 | 101 | 144 | 3455/3468 |

最后一列是 `data/mathml.py` 的独立交叉校验（标签拼写规范化后比较符号/关系集合）。
异常（多根 LG、无笔画的符号、缺 MathML 等）逐条记录在 `results/crohme_stats.json`。未使用 `Artificial_data`。

训练（`results/train_history.json`）：
* 阶段 2 符号混合模型：183692 个样本（含 JUNK 负例），1486 个高斯分量，102 类（含 JUNK）——闭式 ML + k-means；
* 阶段 3 关系模型：127801 个角色样本，来自 11443 个表达式（跳过：{'unaligned symbols': 541, 'lg issues': 40}）——闭式 ML；
* 阶段 3b 笔画对模型 154769 对、SLT bigram 11984 棵树——闭式 ML / 计数；
* 全局权重坐标搜索（验证集前 300 个表达式）：16 个提议，接受 5 个（unexplained=-14.0, w_pair=0.5, w_lm=2.0, w_rel=2.0, w_cls=0.5），拒绝 11 个。

**更新类型统计**：识别器的全部参数更新都是闭式估计（均值/协方差/计数）或"提议—验证—接受/拒绝"的坐标搜索；
没有一步梯度下降。A–E 型逆算子的使用比例只在实验 E 中有意义，见该节表格的最后一列。

## A. 基元重建

A. primitive reconstruction (280 val expressions, 3979 strokes)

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

* 只用线段无法表示曲线笔画（rms 0.21 u；u = 表达式内笔画尺寸中位数）；加入圆弧降到 0.09，再加三次 Bézier 降到约 0.04。
* 默认设置（三种基元，λ=0.5）：每笔 1.79 个基元、9.5 个参数，相对原始坐标压缩约 8.7 倍。
* `recall@.08` = 最大偏差 ≤ 0.08 u 的笔画比例。Top-3 相对 Top-1 的增益在复杂度惩罚大时明显
  （λ=2：77.4% → 86.9%），λ 小时很小——Top-K 主要在"过度简化"时提供更精细的备选。
* 约 10% 的笔画即使 Top-3 也超过 0.08 u：多为带多个回环或抖动的长笔画，受 `max_breaks=7` 和三次 Bézier 表达力限制。
* 图：`results/figures/exp_a_tradeoff.png`。

## B. 规范化对比

B. canonicalisation (250 real stroke programs x 8 variants)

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

每个基础程序是一条真实笔画拟合得到的 `Join`（≥3 个基元），加 8 个语义等价的随机改写；理想情况下每组 9 个候选应归为 1 个代表。

* **不做规范化 / 仅 hash-consing**：只能识别逐字相同的表达式（2151 / 2250 个不同代表）；hash-consing 的收益是子结构共享（DAG 节点数为树节点数的 1/2.2）。
* **浮点精确变体**：代数范式把 250/250 组完全合并；代数+几何范式 250/250 组；e-graph 250/250 组。
* **不精确变体**（含旋转的 `T⁻¹∘T`、把基元切成两段）：代数范式 3/250，代数+几何 62/250，e-graph 60/100（只跑了前 100 组）。
  这些变体在实数意义下等价，但浮点下参数差最后几位 ⇒ 逐位相等的范式只能合并其中舍入恰好一致的那部分。
  e-graph 的合并比例更高（它同时保留所有改写顺序，只要有一条路径逐位重合即可合并），代价是高两个数量级的时间和内存，
  而且多数组在时间/节点上限处停止而非饱和。要把这些变体全部合并需要显式的 `quantize(ε)`（近似层），不应由精确层偷偷完成。
* 所有方法的语义偏差都在 1e-13 以内（范式与原表达式逐点比较）。
* 代价：代数范式约 1.1 ms/表达式（表中"代数+几何"一行紧接着在同一批已驻留的对象上运行，其计时与内存不独立，不宜单独引用）；e-graph 约 63 ms/表达式（饱和受迭代/时间上限约束，停止原因见表）。

**开发过程中的一个真实发现**：最初的单阶段最内优先策略在这批真实数据上只把 250 组浮点精确变体中的 15 组完全合并
（原始日志保留在 `results/exp_b_canonical_single_phase.log`）——先把 `T` 推入叶子、再推 `T⁻¹` 会舍入两次。
改为"先代数、后几何"的两阶段策略后得到上表结果（精确变体 250/250）。单元测试用的整洁坐标没有暴露这个问题。

## C. 孤立符号识别（真值切分）

| split/subset | symbols | top-1 | top-5 | top confusions (gt→pred ×n) |
|---|---|---|---|---|
| val/CROHME2016_test | 12189 | 87.71% | 98.57% | `1`→`|` ×126, `x`→`\times` ×66, `1`→`,` ×64, `2`→`z` ×42, `n`→`m` ×32, `\times`→`x` ×28 |
| val/CROHME2023_val | 5669 | 86.19% | 98.17% | `1`→`|` ×59, `1`→`(` ×34, `1`→`,` ×31, `+`→`t` ×30, `|`→`1` ×21, `\times`→`x` ×14 |
| test/CROHME2019_test | 12534 | 88.26% | 98.72% | `1`→`|` ×66, `2`→`z` ×51, `1`→`,` ×39, `+`→`t` ×35, `1`→`7` ×30, `C`→`c` ×22 |
| test/CROHME2023_test | 22914 | 87.07% | 98.39% | `1`→`|` ×295, `1`→`(` ×162, `1`→`,` ×100, `2`→`z` ×61, `1`→`/` ×59, `+`→`t` ×56 |

主要混淆都是孤立情况下本质歧义的形状对（`1 | ( ,`、`x × X`、`c C`、`2 z`、`+ t`）；top-5 ≈ 98% 说明正确标签几乎总在候选里，
需要上下文消歧（SLT bigram 重标注只利用了相邻一条边）。

## D. 表达式级结果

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

"≤1 err / ≤2 err" 为符号+关系集合差不超过 1/2 个替换的比例（自定义近似，不等同于官方定义）。
三种模式的差距分解了误差来源：自动 → 真值切分 +18 个点，→ 再加真值标签 +32 个点；
即使切分与标签全对，仍有约 24% 的表达式结构解析错误（解析器/关系模型的上限）。

### 失败分析（CROHME2023_val，全自动，n=555）

| 类别 | 数量 | 比例 | 平均真值符号数 |
|---|---|---|---|
| correct | 116 | 20.9% | 6.5 |
| segmentation error (possibly with others) | 306 | 55.1% | 11.9 |
| segmentation ok, structure ok, symbol label error only | 68 | 12.3% | 8.6 |
| segmentation ok, label error and structure error | 48 | 8.6% | 10.6 |
| segmentation and labels ok, relation/structure error only | 17 | 3.1% | 10.4 |

| 真值符号数 | n | 表达式正确率 |
|---|---|---|
| <=5 | 165 | 33.9% |
| 6-10 | 165 | 25.5% |
| 11-20 | 183 | 9.3% |
| >20 | 42 | 2.4% |

切分错误是第一大失败来源（55% 的表达式至少有一个符号切错），且随表达式长度迅速恶化。失败样例（预测 vs 标注）：

* **segmentation ok, structure ok, symbol label error only** — `form_045_E353`  
  预测：`x \in c`  
  真值（原始 LaTeX 标注）：`x\in C`
* **segmentation ok, structure ok, symbol label error only** — `form_045_E354`  
  预测：`5 ^ { 0 } = \frac { 1 } { \sqrt { 2 } } ( r + v )`  
  真值（原始 LaTeX 标注）：`Y^0 = \frac{1}{\sqrt 2} (r+v)`
* **segmentation error (possibly with others)** — `form_045_E355`  
  预测：`x _ { , } ^ { 5 _ { 3 C _ { , } } ^ { 6 } x _ { , } ^ { 7 } x _ { 1 } ^ { 8 } x ^ { 9 } }`  
  真值（原始 LaTeX 标注）：`x^5, x^6, x^7, x^8,x^9`
* **segmentation error (possibly with others)** — `form_045_E359`  
  预测：`\pm \sqrt { p - 1 } n`  
  真值（原始 LaTeX 标注）：`\pm \sqrt{p-1}`
* **segmentation ok, label error and structure error** — `form_045_E360`  
  预测：`1 ^ { - } 5 9 5 x _ { 1 } ^ { 0 ^ { - 3 } }`  
  真值（原始 LaTeX 标注）：`1.595\times 10^{-3}`
* **segmentation ok, label error and structure error** — `form_046_E368`  
  预测：`k _ { t } \frac { 1 5 } { 2 }`  
  真值（原始 LaTeX 标注）：`k+\frac {15}{ 2}`
* **segmentation and labels ok, relation/structure error only** — `form_047_E373`  
  预测：`\frac { ( 3 + z ^ { 2 } ) ^ { 2 } } { 1 ^ { 6 } }`  
  真值（原始 LaTeX 标注）：`\frac{(3+z^2)^2}{16}`
* **segmentation and labels ok, relation/structure error only** — `form_049_E388`  
  预测：`7 , 5 \times 1 0 ^ { - 5 }`  
  真值（原始 LaTeX 标注）：`7,5\times10^-5`

已知的结构性原因：(1) 切分只考虑时间连续的笔画组；(2) 切分 DP 在解析之前定案，只有 Top-3 切分进入解析，
没有"解析反馈切分"；(3) 符号分类器不看上下文尺寸/基线；(4) 支配者规则对手写中倾斜的分数线、越界的根号不鲁棒。

## E. 逆算子传播对比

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

任务：40 个同类单笔画样本共享一个 5 次 Bézier 原型，每个样本有自己的相似变换（172 个参数，2560 个残差），
在真实训练集笔画上最小化重建误差。所有方法同一初值。

* **混合逆算子**（Procrustes 闭式 = C 型；`T⁻¹` 拉回 = A 型；Bézier 采样矩阵的最小二乘原像 = B 型）4–8 次迭代到达最优，
  单调下降，耗时毫秒级。
* **梯度类方法**（固定步长取网格最优；L2/L1/L∞ 归一化 + 线搜索；信赖域）在 3000 次迭代内对 `(`、`2` 两类未到达最优的 1% 以内；
  加上按列范数的维度缩放（= 对角 GN 度量的加权 L2）后大幅改善但仍慢两个数量级。
* **阻尼 GN / 未阻尼伪逆 GN** 3–4 次迭代进入 1%，与混合逆算子同一极小值；每步需要解 2560×172 的最小二乘。
* 解处 Jacobian 零空间维数 = 4，等于规范轨道（原型的相似变换）的维数；沿轨道损失不变（≤ 4e-15）。
* 线性链：`6→3→6→4` 型链上逐层伪逆的平均残差 1.58，全局 0.86；可达集传播恢复到 0.86 且解与全局伪逆解一致（1e-14）。
  方阵满秩与"先满行秩再满列秩"的链上 Greville 条件成立，逐层 = 全局，与理论一致。
* 图：`results/figures/exp_e_loss_curves.png`。

**注意范围**：这是一个双线性、结构良好的问题，交替精确最小化在这类问题上本来就强；
结论不应外推为"逆算子总是优于梯度法"。它说明的是：当计算链中存在精确逆/闭式投影时，利用它们比把一切交给局部梯度高效得多。

## F. 概念库

F. concept libraries (39539 train / 17858 held-out val symbol programs, 5.36 bits/token)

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

* 自动挖掘的 12 个概念把训练语料的描述长度降低 12.2%，留出语料 11.1%；混合库 12.7% / 12.4%；手写 6 个概念 4.3% / 4.2%。
  所有库的 `Expand(Compress(p)) is p` 在全部语料上成立。
* 自动发明的概念几乎都是反合一得到的**带方向参数的二元连接**（同向双弧 = 更长的弧/钩、线段-线段 = 角、弧-线段 = 钩），
  被 26–79 个类别复用——它们是与类别无关的笔画内子结构。其中 `C3` 与手写的 `Corner` 完全相同（被重新发现）。
* **负面结果**：把概念使用次数作为附加特征**降低**了符号分类正确率（88.0% → 87.4% / 87.1% / 85.7%）。
  我们没有验证原因；猜测是计数特征离散、与已有的基元类型计数特征高度冗余，违反共享协方差高斯假设。
  结论：在 v0.1 中概念库带来压缩与结构统计，**没有**带来识别增益。
* 均匀码是简化（见 concept_learning.md §4）。图：`results/figures/exp_f_mdl.png`。

## G. 组合泛化（自定义划分，与官方基准分开阅读）

| split | bucket | n (before cap 600) | train expr | auto: restricted | auto: full | oracle seg+label: restricted | oracle seg+label: full |
|---|---|---|---|---|---|---|---|
| length (train: <=8 symbols; test: >8 symbols) | ood | 902 | 6114 | 10.33% | 14.17% | 58.83% | 64.50% |
| length (train: <=8 symbols; test: >8 symbols) | iid | 790 | 6114 | 35.33% | 34.00% | 87.00% | 87.83% |
| depth (train: nesting depth <=1; test: depth >=2) | ood | 288 | 9590 | 6.94% | 10.42% | 48.26% | 56.94% |
| depth (train: nesting depth <=1; test: depth >=2) | iid | 1404 | 9590 | 27.50% | 27.83% | 81.33% | 79.17% |
| combination (train: no superscript on ')'; test: has it) | ood | 88 | 11426 | 4.55% | 13.64% | 26.14% | 71.59% |
| combination (train: no superscript on ')'; test: has it) | iid | 1604 | 11426 | 22.50% | 23.17% | 74.67% | 74.83% |

"restricted" 是只用受限训练子集重新训练的模型（全局权重沿用完整模型，不重新调节），"full" 是完整模型；
两者在同一批验证表达式上评测（每桶最多取 600 个）。n=600 时比例的标准误约 2 个点，n=88 时约 4–5 个点。

* **长度**：只见过 ≤8 个符号的表达式时，在 >8 个符号上 10.3%（完整模型 14.2%）；真值切分+标签下 58.8% 对 64.5%。
  分布内桶上两者无差别。⇒ 对更长表达式有退化但不崩溃。
* **嵌套深度**：只见过深度 ≤1 时，深度 ≥2 上 6.9% 对 10.4%；oracle 下 48.3% 对 56.9%。
* **未见组合**（训练中删除所有"右括号带上标"的表达式）：oracle 下 **26.1% 对 71.6%**——系统**没有**组合泛化到这个未见组合。
  我们的解释（未单独验证）：关系模型按"具体标签对 → 类型对 → 全局"回退，`)` 作为父符号在训练中样本充足但从未出现 Sup，
  于是最具体一级给出接近 0 的 Sup 后验，回退机制不会被触发。这是显式统计模型"记住了缺席"的例子，
  也说明当前的可组合性来自文法结构而非关系统计。

## 离线 PNG 探针（里程碑 10，最小实现）

`{"n": 119, "expression_rate": 0.0, "structure_rate": 0.0, "mean_polylines": 43.80672268907563, "seconds_per_image": 0.635736994382714, "note": "online-trained model applied to skeleton polylines ordered left-to-right; no offline training"}`

Otsu 二值化 → Zhang–Suen 细化 → 骨架追踪 → 去毛刺与"良好连续"合并 → 同一条在线流水线（模型未重新训练）。
**0/119**：平均每张图得到 44 条折线（对应在线墨迹约 14 笔），笔画被交叉点和扫描噪声切碎，
且左到右排序破坏了切分器的时间连续假设。离线扩展在 v0.1 中**不可用**，只证明了接口能接通。

## 未验证 / 不应引用为结论的内容

1. 与官方 lgeval 数值的一致性（未运行官方工具）。
2. 规范化规则在实数算术下的合流性（只有随机测试）。
3. 实验 F、G 中对负面结果的原因解释（均为猜测）。
4. 实验 E 的优势是否推广到非双线性、含离散结构选择的学习问题。
5. 所有计时数字（共享 CPU，未做重复测量）。
6. 各实验均为单次运行、单一随机种子，没有置信区间。
