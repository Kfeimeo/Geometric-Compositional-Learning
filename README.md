# Geometric-Compositional-Learning — GeoNeSy v0.1

显式几何、组合式、可解释、基于逆算子学习的在线手写数学公式识别系统。
主模型**不含任何神经网络**：笔画 → 解析几何基元（Dot / Segment / Arc / Bézier）→ 显式几何特征与谓词 →
高斯符号/关系模型 → 二维布局文法解析 → SymLG / LaTeX。数据集：CROHME 2023（在线 InkML，官方划分）。

> **结果的定位（请先读）**：这是一个研究原型。官方测试集 CROHME2023_test 上的表达式识别率为 **25.05%**
> （自实现的 SymLG 集合比较指标，**不是官方 lgeval**），远低于 CROHME 2023 参赛的神经系统。
> 本仓库的价值在于可检验的几何/代数性质、逆算子学习的数学与实验、以及全流程可解释的中间表示，
> 而不是榜单精度。所有数字均由本仓库脚本实际运行得到，原始输出在 `results/`。

## 安装与测试

```bash
pip install -e ".[dev]"
```

```bash
pytest -q
```

56 个测试（含规格要求的 21 项性质测试；Hypothesis 属性测试）。不需要数据集即可运行。

## 不需要数据的演示

```bash
python scripts/demo_geometry.py
```

```bash
python scripts/demo_canonicalization.py
```

```bash
python scripts/demo_inverse.py
```

## CROHME 2023

```bash
bash scripts/prepare_crohme.sh data/crohme23
```

下载 Zenodo 8428035（约 1.8 GB）并解压；然后把 `configs/crohme.yaml` 的 `data_root`（或环境变量 `CROHME23_ROOT`）
指向 `data/crohme23/TC11_CROHME23`。

```bash
python scripts/inspect_crohme.py
```

数据统计、异常报告、MathML↔SymLG 交叉校验、泄漏检查（输出 `results/crohme_stats.json`）。

```bash
python scripts/train.py --config configs/crohme.yaml
```

全部官方训练集（12,024 个表达式）：基元拟合约 3 分钟（4 进程，结果缓存），训练 + 验证集权重搜索约 4 分钟，CPU 即可。

```bash
python scripts/evaluate.py --config configs/crohme.yaml
```

默认评测官方 test 划分；`--split val`、`--subset CROHME2023_test`、`--mode oracle_seg`（诊断用）、
`--write-lg DIR`（导出预测 `.lg`，可交给官方 lgeval 复核）。

```bash
python scripts/visualize.py
```

把墨迹、基元、残差、切分、关系树、Top-K、推导记录画到 `results/figures/`。

实验 A–G：`python experiments/exp_a_primitives.py` 等；`python scripts/make_report.py` 由 `results/*.json` 重新生成 `docs/experiments.md`。

## 主要结果（官方划分，自实现指标）

| 数据 | 模式 | 表达式正确率 | 结构正确率 | 给定正确切分的符号分类正确率 |
|---|---|---|---|---|
| CROHME2023_val (555) | 全自动 | 20.90% | 34.23% | 88.5% |
| CROHME2023_test (2299) | 全自动 | **25.05%** | 37.28% | 89.9% |
| CROHME2019_test (1199) | 全自动 | 25.35% | 39.12% | 90.3% |
| CROHME2023_test | 诊断：真值切分 | 43.15% | 65.85% | 90.2% |
| CROHME2023_test | 诊断：真值切分 + 真值标签 | 75.55% | 75.90% | — |

孤立符号（真值切分）：CROHME2023_test top-1 87.07%，top-5 98.39%（101 类）。
平均解析时间约 0.08 秒/表达式（单核）。完整表格、消融、失败案例与全部 A–G 实验见
[`docs/experiments.md`](docs/experiments.md)。

## 如实记录的负面结果与限制

* **切分是主要瓶颈**：CROHME2023_val 上 55% 的表达式至少有一个符号切错；>20 个符号的表达式正确率 2.4%。
* **概念库没有带来识别增益**：自动发明的概念把描述长度降低约 11–12%（留出集），但作为附加特征反而使符号 top-1 下降 0.6–2.3 个点。
* **未见组合不泛化**：训练中删去"右括号带上标"后，该结构在真值切分+标签下的正确率从 71.6% 掉到 26.1%。
* **离线 PNG 探针 0/119**：骨架追踪把笔画切碎，离线扩展在 v0.1 中不可用。
* **规范形只在"模浮点舍入"意义下唯一**：真实数据上的不精确等价变体只有约 25% 的组被逐位合并。
* 切分假设符号由时间连续的 ≤4 笔组成；评测指标自实现；每个实验单次运行、无置信区间。

## GeoComp v0.2：分段不变性与潜在组合

v0.2 是在 v0.1 之上的**增量**研究（v0.1 的代码、模型与 `results/` 下的原始结果保持不变，作为对照组；v0.1 对应 commit `7a7d72c`）。
问题：同一份几何墨迹，被人为切成不同的图元 / 笔画 / 符号分组时，识别结果是否不变？

- 新代码：`src/geonesy/v02/`（精确 Slice 与积分节点 `geom.py`、扰动库 `perturb.py`、不变特征 `features2.py`、
  空间候选与 K-best 覆盖搜索 `latent.py`、联合系统 `system.py`、逆向约束 `inverse.py`、泛型布局 `layout.py`、
  概念实例 `concepts2.py`、重建能量 `recon.py`、转折点规范化 `canon.py`）
- 实验脚本：`experiments/v02/`；一键复现：`bash scripts/run_v02.sh all`（或 `baseline|audit|H|I|J|K|C|L|M|figures|report|tests` 单步，结果有缓存、可断点续跑）
- 结果：`results/v02/`（`report.html` 是离线报告，`summary.csv/json` 是汇总，`figures/` 16 张图，`cases/` A–G 案例）
- 文档：[`docs/v02_findings.md`](docs/v02_findings.md)（**结论与 Q1–Q17 的回答，先读这个**；第 17 节是追加的「转折处自动切分」假设）、
  [`docs/segmentation_invariance.md`](docs/segmentation_invariance.md)（定义与定理）、
  [`docs/latent_segmentation.md`](docs/latent_segmentation.md)、[`docs/joint_parsing.md`](docs/joint_parsing.md)、
  [`docs/inverse_feedback.md`](docs/inverse_feedback.md)、[`docs/v02_experimental_protocol.md`](docs/v02_experimental_protocol.md)

一句话结论：v0.1 对分段高度敏感（把每一笔对半切开、几何完全不变，表达式率从 20.9% 掉到 2.0%）；
换成线积分/拓扑/区域特征后，孤立符号的分段不变性从 0.76 升到 0.999 而准确率几乎不变；
但整式准确率没有显著提升（开发集 20.9% → 22.5%–22.9%，在置信区间内），瓶颈转移到了局部打分与搜索排序。

## 文档

| 文件 | 内容 |
|---|---|
| [`docs/architecture.md`](docs/architecture.md) | 数据流、目录、对规格限制的遵守、泄漏面清单、已知限制 |
| [`docs/mathematics.md`](docs/mathematics.md) | 曲线、算子、基元抽取、谓词、文法、学习的精确定义与定义性选择 |
| [`docs/canonicalization.md`](docs/canonicalization.md) | 等价层级、重写规则、范式、Provenance、E-graph、浮点合流性反例 |
| [`docs/inverse_chain_rule.md`](docs/inverse_chain_rule.md) | 逆链式法则四个层次：定理、证明、反例、猜想、开放问题 |
| [`docs/concept_learning.md`](docs/concept_learning.md) | 层次概念、反合一、MDL 概念发明 |
| [`docs/experiments.md`](docs/experiments.md) | 实验 A–G 的真实结果、失败案例、限制 |
| [`docs/literature.md`](docs/literature.md) | 10 篇相关工作综述（逐篇标注原文访问层级）+ 与实现的对照勘误 |

## 诚信声明

* 推理只读笔画：`read_ink` 不解析标注；`Recognizer.recognize` 拒绝任何非 `InkInput` 对象。
* 发布包中的测试 InkML 含有标注，评测代码只在预测完成后读取它们。
* `oracle_*` 模式使用真值，仅作诊断，表中单独标明。
* 没有使用 CROHME 的合成数据（`Artificial_data`）；没有任何合成数据结果被当作 CROHME 结果。
* 指标为自实现，与官方 lgeval 可能有细微差别。

## 许可证

见 `LICENSE`。
