#!/usr/bin/env python
"""Assemble docs/experiments.md from the commentary below and the tables that
scripts/make_tables.py generates from results/*.json (no hand-typed numbers in tables)."""
import json, re, subprocess, sys

subprocess.run([sys.executable, "scripts/make_tables.py"], check=True, capture_output=True)
raw = open("results/tables.md").read()
sec = {m.group(1): m.group(0).split("\n", 1)[1].strip() for m in re.finditer(r"^## (\w)[^\n]*\n(?:(?!^## ).*\n?)*", raw, re.M)}
head = {m.group(1): m.group(0).split("\n", 1)[0][3:] for m in re.finditer(r"^## (\w)[^\n]*", raw, re.M)}
H = json.load(open("results/train_history.json"))
props = [u for u in H["updates"] if "accepted" in u]
acc = [u["what"] for u in props if u["accepted"]]
FA = json.load(open("results/failure_analysis.json"))
OFF = json.load(open("results/exp_offline.json"))
ST = json.load(open("results/crohme_stats.json"))

fa_rows = "\n".join(f"| {k[2:]} | {v['count']} | {100*v['fraction']:.1f}% | {v['mean_gt_symbols']:.1f} |" for k, v in FA["categories"].items())
size_rows = "\n".join(f"| {k} | {v['n']} | {100*v['rate']:.1f}% |" for k, v in FA["expression_rate_by_size"].items())
ex = []
for k, lst in FA["examples"].items():
    if k.startswith("1"):
        continue
    for e in lst[:2]:
        ex.append(f"* **{k[2:]}** — `{e['file']}`  \n  预测：`{e['predicted']}`  \n  真值（原始 LaTeX 标注）：`{e['ground_truth_latex(not normalised)']}`")
stats_rows = "\n".join(
    f"| {s} | {v['expressions']} | {v['symbols']} | {v['strokes']} | {v['classes']} | {v['non_time_contiguous_symbols']} | "
    f"{v['mathml_equals_symlg']}/{v['mathml_checked']} |" for s, v in ST.items())

doc = f"""# 实验报告（GeoNeSy v0.1）

**所有数字来自本仓库脚本的实际运行**；表格由 `scripts/make_report.py` 从 `results/*.json` 自动生成，
原始日志在 `results/*.log`。指标为自实现（`geonesy/evaluation/metrics.py`），**不是官方 lgeval**。
运行环境：4 核 CPU 容器，无 GPU；计时数字是在其他作业可能并行的情况下测得，只具参考意义。

复现：`python scripts/train.py --config configs/crohme.yaml`，然后依次运行 `experiments/exp_*.py`、
`experiments/failure_analysis.py`，最后 `python scripts/make_report.py`。

## 0. 数据与训练

官方划分（`scripts/inspect_crohme.py`）：

| 划分 | 表达式 | 符号 | 笔画 | 类别数 | 非时间连续符号 | MathML 解析树 = SymLG 真值 |
|---|---|---|---|---|---|---|
{stats_rows}

最后一列是 `data/mathml.py` 的独立交叉校验（标签拼写规范化后比较符号/关系集合）。
异常（多根 LG、无笔画的符号、缺 MathML 等）逐条记录在 `results/crohme_stats.json`。未使用 `Artificial_data`。

训练（`results/train_history.json`）：
* 阶段 2 符号混合模型：{H['phases'][0]['n_examples']} 个样本（含 JUNK 负例），{H['phases'][0]['n_components']} 个高斯分量，{H['phases'][0]['n_classes']} 类（含 JUNK）——闭式 ML + k-means；
* 阶段 3 关系模型：{H['phases'][1]['n_role_samples']} 个角色样本，来自 {H['phases'][1]['expressions_used']} 个表达式（跳过：{H['phases'][1]['skipped']}）——闭式 ML；
* 阶段 3b 笔画对模型 {H['phases'][2]['n_pairs']} 对、SLT bigram {H['phases'][2]['lm_graphs']} 棵树——闭式 ML / 计数；
* 全局权重坐标搜索（验证集前 300 个表达式）：{len(props)} 个提议，接受 {len(acc)} 个（{', '.join(acc)}），拒绝 {len(props) - len(acc)} 个。

**更新类型统计**：识别器的全部参数更新都是闭式估计（均值/协方差/计数）或"提议—验证—接受/拒绝"的坐标搜索；
没有一步梯度下降。A–E 型逆算子的使用比例只在实验 E 中有意义，见该节表格的最后一列。

## A. 基元重建

{head['A']}

{sec['A']}

* 只用线段无法表示曲线笔画（rms 0.21 u；u = 表达式内笔画尺寸中位数）；加入圆弧降到 0.09，再加三次 Bézier 降到约 0.04。
* 默认设置（三种基元，λ=0.5）：每笔 1.79 个基元、9.5 个参数，相对原始坐标压缩约 8.7 倍。
* `recall@.08` = 最大偏差 ≤ 0.08 u 的笔画比例。Top-3 相对 Top-1 的增益在复杂度惩罚大时明显
  （λ=2：77.4% → 86.9%），λ 小时很小——Top-K 主要在"过度简化"时提供更精细的备选。
* 约 10% 的笔画即使 Top-3 也超过 0.08 u：多为带多个回环或抖动的长笔画，受 `max_breaks=7` 和三次 Bézier 表达力限制。
* 图：`results/figures/exp_a_tradeoff.png`。

## B. 规范化对比

{head.get('B', '')}

{sec.get('B', '(not run)')}

__B_COMMENT__

## C. 孤立符号识别（真值切分）

{sec['C']}

主要混淆都是孤立情况下本质歧义的形状对（`1 | ( ,`、`x × X`、`c C`、`2 z`、`+ t`）；top-5 ≈ 98% 说明正确标签几乎总在候选里，
需要上下文消歧（SLT bigram 重标注只利用了相邻一条边）。

## D. 表达式级结果

{sec['D']}

"≤1 err / ≤2 err" 为符号+关系集合差不超过 1/2 个替换的比例（自定义近似，不等同于官方定义）。
三种模式的差距分解了误差来源：自动 → 真值切分 +18 个点，→ 再加真值标签 +32 个点；
即使切分与标签全对，仍有约 24% 的表达式结构解析错误（解析器/关系模型的上限）。

### 失败分析（CROHME2023_val，全自动，n={FA['n']}）

| 类别 | 数量 | 比例 | 平均真值符号数 |
|---|---|---|---|
{fa_rows}

| 真值符号数 | n | 表达式正确率 |
|---|---|---|
{size_rows}

切分错误是第一大失败来源（55% 的表达式至少有一个符号切错），且随表达式长度迅速恶化。失败样例（预测 vs 标注）：

{chr(10).join(ex)}

已知的结构性原因：(1) 切分只考虑时间连续的笔画组；(2) 切分 DP 在解析之前定案，只有 Top-3 切分进入解析，
没有"解析反馈切分"；(3) 符号分类器不看上下文尺寸/基线；(4) 支配者规则对手写中倾斜的分数线、越界的根号不鲁棒。

## E. 逆算子传播对比

{sec['E']}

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

{head['F']}

{sec['F']}

* 自动挖掘的 12 个概念把训练语料的描述长度降低 12.2%，留出语料 11.1%；混合库 12.7% / 12.4%；手写 6 个概念 4.3% / 4.2%。
  所有库的 `Expand(Compress(p)) is p` 在全部语料上成立。
* 自动发明的概念几乎都是反合一得到的**带方向参数的二元连接**（同向双弧 = 更长的弧/钩、线段-线段 = 角、弧-线段 = 钩），
  被 26–79 个类别复用——它们是与类别无关的笔画内子结构。其中 `C3` 与手写的 `Corner` 完全相同（被重新发现）。
* **负面结果**：把概念使用次数作为附加特征**降低**了符号分类正确率（88.0% → 87.4% / 87.1% / 85.7%）。
  我们没有验证原因；猜测是计数特征离散、与已有的基元类型计数特征高度冗余，违反共享协方差高斯假设。
  结论：在 v0.1 中概念库带来压缩与结构统计，**没有**带来识别增益。
* 均匀码是简化（见 concept_learning.md §4）。图：`results/figures/exp_f_mdl.png`。

## G. 组合泛化（自定义划分，与官方基准分开阅读）

{sec['G']}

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

`{json.dumps(OFF, ensure_ascii=False)}`

Otsu 二值化 → Zhang–Suen 细化 → 骨架追踪 → 去毛刺与"良好连续"合并 → 同一条在线流水线（模型未重新训练）。
**0/{OFF['n']}**：平均每张图得到 {OFF['mean_polylines']:.0f} 条折线（对应在线墨迹约 14 笔），笔画被交叉点和扫描噪声切碎，
且左到右排序破坏了切分器的时间连续假设。离线扩展在 v0.1 中**不可用**，只证明了接口能接通。

## 未验证 / 不应引用为结论的内容

1. 与官方 lgeval 数值的一致性（未运行官方工具）。
2. 规范化规则在实数算术下的合流性（只有随机测试）。
3. 实验 F、G 中对负面结果的原因解释（均为猜测）。
4. 实验 E 的优势是否推广到非双线性、含离散结构选择的学习问题。
5. 所有计时数字（共享 CPU，未做重复测量）。
6. 各实验均为单次运行、单一随机种子，没有置信区间。
"""
B = json.load(open("results/exp_b_canonical.json")) if __import__("os").path.exists("results/exp_b_canonical.json") else None
if B:
    e, i = B["float_exact_variants"], B["inexact_variants"]
    n = B["n_base_programs"]
    bc = f"""每个基础程序是一条真实笔画拟合得到的 `Join`（≥3 个基元），加 8 个语义等价的随机改写；理想情况下每组 9 个候选应归为 1 个代表。

* **不做规范化 / 仅 hash-consing**：只能识别逐字相同的表达式（{e['none']['unique']} / {e['candidates']} 个不同代表）；hash-consing 的收益是子结构共享（DAG 节点数为树节点数的 1/{e['hash_consing']['sharing_factor']:.1f}）。
* **浮点精确变体**：代数范式把 {e['algebraic']['groups_fully_merged']}/{n} 组完全合并；代数+几何范式 {e['algebraic+geometric']['groups_fully_merged']}/{n} 组；e-graph {e['egraph']['groups_fully_merged']}/{e['egraph'].get('groups', n)} 组。
* **不精确变体**（含旋转的 `T⁻¹∘T`、把基元切成两段）：代数范式 {i['algebraic']['groups_fully_merged']}/{n}，代数+几何 {i['algebraic+geometric']['groups_fully_merged']}/{n}，e-graph {i['egraph']['groups_fully_merged']}/{i['egraph'].get('groups', n)}（只跑了前 {i['egraph'].get('groups', n)} 组）。
  这些变体在实数意义下等价，但浮点下参数差最后几位 ⇒ 逐位相等的范式只能合并其中舍入恰好一致的那部分。
  e-graph 的合并比例更高（它同时保留所有改写顺序，只要有一条路径逐位重合即可合并），代价是高两个数量级的时间和内存，
  而且多数组在时间/节点上限处停止而非饱和。要把这些变体全部合并需要显式的 `quantize(ε)`（近似层），不应由精确层偷偷完成。
* 所有方法的语义偏差都在 1e-13 以内（范式与原表达式逐点比较）。
* 代价：代数范式约 {1000 * e['algebraic']['seconds'] / e['candidates']:.1f} ms/表达式（表中"代数+几何"一行紧接着在同一批已驻留的对象上运行，其计时与内存不独立，不宜单独引用）；e-graph 约 {1000 * e['egraph']['seconds'] / e['candidates']:.0f} ms/表达式（饱和受迭代/时间上限约束，停止原因见表）。

**开发过程中的一个真实发现**：最初的单阶段最内优先策略在这批真实数据上只把 250 组浮点精确变体中的 15 组完全合并
（原始日志保留在 `results/exp_b_canonical_single_phase.log`）——先把 `T` 推入叶子、再推 `T⁻¹` 会舍入两次。
改为"先代数、后几何"的两阶段策略后得到上表结果（精确变体 250/250）。单元测试用的整洁坐标没有暴露这个问题。"""
else:
    bc = "(experiment B not available)"
open("docs/experiments.md", "w").write(doc.replace("__B_COMMENT__", bc))
print("wrote docs/experiments.md", len(doc))
