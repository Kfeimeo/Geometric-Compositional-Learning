# 逆向算子接入识别器（规格 §16）

代码：`src/geonesy/v02/inverse.py`；开关：`SystemV2.inverse = ("equal", "frac")`。

## 形式

高层概念 `C` 的正向算子 `apply_C : 部件 → 整体`。其**集合值逆**

`unapply_C(整体假设) = { 对底层变量（支持集、标签）的约束 }`

属于 v0.1 分类法里的 Type-D（"原像是约束集"）。流程：

1. **假设来源**：只用模型自己的候选信息——单笔候选的标签后验 `P('-' | 笔画)` 与布局几何。
2. `unapply` 产生约束 `Constraint(forced=[(support, label)], forbid=谓词)`。
3. **可行集** = 候选覆盖空间 ∩ 约束；若被强制的支持集不在候选池里（例如时间不连续），就**新建**这个候选并打分。
4. 在可行集里重新做 K-best 覆盖搜索并重新解析。
5. 仅当总能量改善超过 `inverse_margin`（默认 0）才接受；每次触发都记录
   `op / why / new_support / feasible / energy_before / energy_after / accepted / modification`。

## 已实现的两个算子

* `EqualSign.unapply`：`=` := 两条上下堆叠、近似平行、水平重叠 ≥ 50%、之间没有其他笔画的横线
  ⇒ 约束"这两笔是**一个**符号，标签 `=`"。
* `Frac.unapply`：`Frac(num, den)` := 一条长横线，正上方和正下方都有笔画
  ⇒ 约束"横线单独成符号 `-`；任何符号不得同时包含分子侧和分母侧的笔画"。

## 诚实的边界

* 这是**约束传播 + 受约束的重新搜索**，不是完整的逆向学习理论：没有任何参数被更新。
* `inverse_margin = 0` 时，它只能修复**搜索错误**（有界束宽漏掉的更优解、候选生成器缺失的支持集），
  不能修复**模型错误**（真值的能量本来就更高的情况）。
* 测试阶段不读取任何真值：`tests/test_no_label_leakage.py` 把真值读取函数替换为抛异常后运行带反馈的识别器；
  `feedback / unapply_*` 的签名里没有真值参数。
* 指标（触发次数、可行集大小、修正数、新增错误数、净收益、耗时）见 `results/v02/experiment_k/` 与 `v02_findings.md` Q13。
