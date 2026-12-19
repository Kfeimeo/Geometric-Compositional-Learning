# 潜变量切分（Stage III）

代码：`src/geonesy/v02/latent.py`、`src/geonesy/v02/system.py`。v0.1 的切分器原样保留（`recognition/segment.py`），作为对照。

## 1. v0.1 的硬假设（审计结论，详见 `v02_findings.md` §2）

v0.1 把"符号 = 时间上连续、至多 4 笔、相邻 bbox 间距 ≤ 0.6 单位的笔画组"写死在候选生成器里
（`dataset.candidate_groups`, `MAX_GROUP = 4`），并用**按笔画下标的链式 DP**求 K-best 切分。
不满足假设的符号在假设空间之外，任何打分都救不回来。

## 2. 空间证据图候选

* 节点 = 笔画；边 = 两笔 bbox 的 L∞ 间距 ≤ `gap`（与 v0.1 的门限同值 0.6，便于对照）。
* 候选支持集 = 证据图上的**连通笔画集**，大小 ≤ `max_strokes`（默认 6，可配置），不要求时间连续。
* 生成方式：以每一笔为"最小下标成员"做 best-first 生长，优先级 = 已用连边总长度（越紧凑越先出）。
* **不做 2^n 枚举**：`max_per_seed`、`max_total`、`max_extent`、`max_time_gap` 四个预算都是显式配置，
  每次触发都计数到 `stats`（`pruned_size / pruned_budget_seed / pruned_budget_total / pruned_extent / pruned_time_gap`），
  并写入每条表达式的评测记录（`results/v02/experiment_k/per_expression_*.csv.gz` 的 `pruned` 列）。
* 单笔候选永远存在，所以覆盖总是可行的。
* 预算不生效时，候选集合只依赖几何，与笔画顺序无关（`tests/test_spatial_candidates.py`）。

## 3. 软时间约束

时间不再是硬约束，而是一项能量：

`E_time(S) = λ_t · log(1 + gap(S))`，`gap(S) = (max S − min S + 1) − |S|`（被别的笔画打断的次数）。

`λ_t = 0` 即完全不使用时间顺序（静态几何模式）；`max_time_gap = 0` 退化为时间连续候选。
复杂度先验 `E_complexity(S) = λ_size · (|S| − 1) − bias[|S|]`。

## 4. K-best 精确覆盖搜索

切分 = 用候选对"存活笔画集"做精确覆盖（外加显式的 `unexplained` 笔画，付固定代价）。
`kbest_covers` 按"最小未覆盖笔画"推进：状态 = 已覆盖位掩码；在同一前沿上保留 `beam` 个掩码，
每个掩码保留 `top_k` 条路径；不同掩码用乐观的"每笔最好份额"估计补齐后比较。

* 候选全是时间连续组时，每个前沿只有一个掩码（前缀），搜索**就是** v0.1 的 K-best DP ——
  分数与支持集逐一相等（`tests/test_latent_segmentation.py::test_equals_v01_dynamic_programme`，以及 150 条验证表达式上 0 差异）。
* 小规模随机实例上与暴力枚举的 K-best 完全一致（同一测试文件）。
* `forced`（必须使用的候选）与 `forbidden`（禁用谓词）是逆向反馈的接口；约束只会让最优值不升。

## 5. 训练

分类器的 `<junk>` 负例必须来自**同一个候选生成器**，否则 `P(symbol | S)` 在新候选分布上不校准。
因此每个（特征集 × 候选生成器）组合单独训练一个分类器（`experiments/v02/build_systems.py`），
其余部件（关系模型、笔画对模型、标签二元语法、解析器、v0.1 调好的权重）全部共享，保证单因素对照。
