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

51 个测试（含规格要求的 21 项性质测试；Hypothesis 属性测试）。不需要数据集即可运行。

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

实验 A–G：`python experiments/exp_a_primitives.py` 等（见 `docs/experiments.md`）。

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
