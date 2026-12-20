# GeoNeSy v0.1 — 架构

## 数据流

```
InkML ──read_ink──▶ InkInput(strokes)            ← 推理时唯一合法输入（无标签、无文件名）
   │
   ▼  geometry/fitting.py     归一化 → 弧长重采样 → 候选断点 → 端点插值拟合 → K-best DP
StrokeFit(prims = Dot | Segment | Arc | Bezier, SourceSupport)          [P]
   │
   ▼  recognition/summary.py  ExprSummary（基元的数组形式；此后各阶段只读基元，不读原始点）
   │
   ├─▶ recognition/features.py   110 维显式几何特征
   ├─▶ recognition/symbols.py    类条件高斯混合（共享协方差，线性判别，可解释）      [C]
   ├─▶ recognition/segment.py    笔画对 merge/split 模型 + K-best 切分 DP（未解释笔画代价）
   │
   ▼  grammar/relations.py     布局残差上的高斯关系模型（带回退）                     [R]
   ▼  grammar/parser.py        支配者驱动的记忆化图表解析，Top-K                       [G]
   ▼  grammar/language.py      SLT 边 bigram，树上 max-product 重标注
Recognition(tree, symbols, score, unexplained, derivation, topk) ─▶ SymLG / LaTeX
```

旁路模块（不在识别主路径上，但作用于同一批对象）：

* `core/expression.py` + `canonical/`：hash-consed 表达式、重写规范化 `N`、E-graph、Provenance    **[N]**
* `learning/`：逆算子（A–E 型）、原像、投影、目标传播、范数约束最速下降；`trainer.py` 分阶段训练   **[B, L]**
* `concepts/`：定性程序、反合一、MDL 概念发明、库的压缩/展开
* `offline/trace.py`：PNG → 骨架折线 → `InkInput`（里程碑 10 的最小探针）
* `visualization/plots.py`：墨迹、基元、残差、切分与关系、关系树、E-graph(DOT)、损失曲线

## 目录

```
src/geonesy/
  core/          backend(NumPy/torch 垫片) · interfaces(Protocol) · expression(hash-consing) · provenance
  geometry/      radius · curve/segment/arc/bezier · generic(能力探测) · arclength · fitting · similarity
  operators/     reverse · slice · join(+approximate/bridge/projection) · transform(相似) · group · region
  predicates/    base · curves(10 个) · layout(9 个)
  canonical/     rewrite(规则+层级) · normalizer · egraph · variants(测试/实验用的反规范化)
  data/          inkml · symlg · mathml · crohme(官方划分索引)
  recognition/   summary · features · symbols · dataset · cache · segment · pipeline
  grammar/       rules(SLT/LaTeX) · relations · hypergraph · parser · language
  learning/      inverse · preimage · projection · target_propagation · normalized_gradient · trainer
  concepts/      programs · anti_unification · library · mdl · mining
  evaluation/    metrics(自实现) · runner
  offline/  visualization/
scripts/        prepare_crohme.sh · inspect_crohme.py · train.py · evaluate.py · visualize.py · make_tables.py · make_report.py · demo_*.py
experiments/    exp_a … exp_g, exp_offline, failure_analysis
tests/          56 个测试（含规格要求的 21 项）
```

## 对规格 §2 限制的遵守情况

| 限制 | 状态 |
|---|---|
| 无 CNN / Transformer / ViT / 预训练 OCR / LLM | 主模型不含任何神经网络；`torch` 只作为曲线求值的可选自动微分后端 |
| 谓词不由 MLP 替代 | 19 个谓词全部是解析残差 |
| 无黑箱嵌入 | 唯一的向量表示是 110 维**具名**几何特征 |
| 无 image→LaTeX seq2seq | 输出由解析树确定性生成 |
| 无数据泄漏 | `read_ink` 只解析 `<trace>`；`Recognizer.recognize` 对非 `InkInput` 抛 `LeakageError`；评测在预测之后才读标注；oracle 模式单独标注且仅用于诊断；权重只在验证集上调 |
| 神经基线隔离 | 未实现任何神经基线 |

## 泄漏面清单

1. 测试集 InkML **内含**标注（`inspect_crohme.py` 验证）⇒ 推理入口只能是 `read_ink`。
2. 文件名包含书写者/表达式编号 ⇒ `InkInput` 不带路径或 uid；缓存按顺序索引，不按名称查表。
3. 表达式单位 `u` 只由笔画几何算出。
4. `evaluation/runner.py` 的 `oracle_seg` / `oracle_seg+label` 模式使用真值切分/标签，结果单独成列，从不计入主指标。
5. 全局权重调节只用验证集前 300 个表达式；测试集只在最终评测时读取一次。
6. 概念挖掘、实验 E 的原型学习只用训练集。

## 已知结构性限制

* 切分假设符号由**时间连续**的 ≤4 笔组成（训练集 0.46% 的符号违反）。
* 解析器的支配者测试是手写几何规则；嵌套很深或手写很不规范的布局会失败（见 experiments.md 失败案例）。
* 评测指标为自实现（符号/关系集合比较 + Zhang–Shasha 树编辑距离），**不是官方 lgeval**；`evaluate.py --write-lg` 可导出 `.lg` 供官方工具复核。
* E-graph 与规范化作用于曲线表达式；尚未用于解析森林的共享。
* 概念库尚未反馈到识别器（实验 F 只测了附加特征的效果）。
