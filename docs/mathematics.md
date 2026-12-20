# GeoNeSy v0.1 — 数学定义

本文记录系统 `M = (P, C, R, G, N, B, L, Θ)` 各部分的精确定义与**定义性选择**（凡规格说明没有唯一确定的地方，
这里写明采用的定义和理由）。证明状态标签同 `inverse_chain_rule.md`。

## 1. 统一曲线

曲线是函数 `f: [0,1] → ℝ² × ℝ≥0`，`f(t) = (x(t), y(t), r(t))`；`(x,y)` 是中心线，`r` 是半宽。
支撑区域 `S(f) = ⋃_t D((x(t),y(t)), r(t))`（闭圆盘的并）。

| 基元 | 中心线 | 参数 |
|---|---|---|
| `Dot(p)` | 常值 | 2 |
| `Segment(A,B)` | `(1−t)A + tB` | 4 |
| `Arc(C,R,θ₀,Δθ)` | `C + R(cos(θ₀+tΔθ), sin(θ₀+tΔθ))` | 5，`Δθ` 带符号（方向） |
| `Bezier(P₀..P_d)` | Bernstein 多项式 | `2(d+1)` |

**半径与中心线解耦。** `RadiusFunction`: `Constant / Linear / Bernstein / Piecewise / Unknown`，`r ≥ 0` 在构造时检查。
CROHME 的 InkML 没有笔宽，统一用 `UnknownRadius`（求值为 0，`known=False`）；所有度量和谓词在
`known=False` 时忽略宽度项，而不是把 0 当作观测值。

**协议而非继承。** `core/interfaces.py` 的 `Curve` 是 `typing.Protocol`：只要求
`evaluate/start/end/length/sample/canonical_key`。`geometry/generic.py` 的导数、弧长、切向、曲率、最近点投影
都有基于求值的通用实现，基元如果自带解析实现则优先使用（"能力探测"）。因此未知基元
（测试 21 的 `SinusoidalCurve`，不继承任何库内类）可以直接进入 `Rev/Slice/Join/Xform/Group`。

## 2. 算子

* `Rev(f)(t) = f(1−t)`。对合；实现保证 `Rev(Rev(f)) is f`。
* `Slice(f,a,b)(t) = f(a+(b−a)t)`，`0≤a≤b≤1`；`a=b` 是位于 `f(a)` 的零长曲线。
  `Slice(Slice(f,a,b),c,d) = Slice(f, a+(b−a)c, a+(b−a)d)` **[已证明：代入]**。
* `Xform(T,f)`，`T` 只允许**相似变换** `x ↦ sRx + b`（可含反射）；半径乘以 `s`。
  **选择理由**：相似变换保持弧长比例，因此与下面按弧长比例定义的 `Join` 可交换
  `T(Join(f,g)) = Join(Tf, Tg)` **[已证明]**；一般仿射变换不保持弧长比例，这条等式会失效，
  而且圆弧在非相似仿射下不再是圆弧（基元集合不封闭）。
* `Join(f₁..f_n)`：**部分**运算，定义域为 `|pos f_i(1) − pos f_{i+1}(0)| ≤ tol`。语义定义在**展平后的叶子序列**上，
  断点 `b_i = (L₁+…+L_i)/L` 与弧长成比例：
  `Join(t) = f_i((t−b_{i−1})/(b_i−b_{i−1}))`，`b_{i−1} ≤ t < b_i`；`Join(0)=f₁(0)`，`Join(1)=f_n(1)`。
  * 内部断点右连续（属于后一段）；半径允许在断点跳变（除非 `require_width`）。
  * 零长叶子在参数上不可见（测度零），但保留在结构、provenance 和支撑区域里。
  * **结合律精确成立 [已证明]**：`Join(Join(f,g),h)` 与 `Join(f,Join(g,h))` 展平后叶子序列相同、断点相同，
    因此是同一个函数（不只是"相差一个重参数化"）。若改用"各占一半参数"的定义，结合律只在 path 级成立。
  * `length(Join) = Σ length(f_i)`；`Rev(Join(f,g)) = Join(Rev g, Rev f)` **[已证明，除跳变点外]**。
  * **跳变点上的注意（Hypothesis 找到的反例）**：`Rev` 把右连续的跳变变成左连续的。位置在断点处连续，所以只有半径
    （分段半径或 `Join` 断点处的宽度跳变）会受影响：`Rev(Join(f,g))` 与 `Join(Rev g, Rev f)` 在那个断点**一个点**上的 `r` 值
    可以不同。因此涉及 `Rev` 的 param 级等式应读作"在除有限个半径跳变点之外处处相等"；
    中心线（位置）上的等式处处成立。测试在断点之外采样比较。
* 不满足定义域时的三种显式近似，绝不悄悄移动观测：`ApproximateJoin`（保留间隙并记录）、
  `EndpointProjection`（返回**新的**潜在曲线）、`Bridge`（插入显式的桥接线段）。
* `Group`（有序/无序）、`Region`（`RegionOf`, `∪`, `∩`, `\`；点成员判定是精确的，面积只做数值估计）。

**弧长规范参数化。** `ArcLengthParam(f)` 把 `f` 重参数化为常速；对观测折线，
`resample_polyline` 返回重采样点及其到原始点下标的映射（provenance）。重复点用广义逆处理。

## 3. 基元抽取（P）

输入：一条笔画的点列；先按**表达式单位** `u`（该表达式各笔画包围盒尺寸的中位数）归一化，按弧长重采样。

候选断点 = 端点 ∪ 角点（转向角阈值）∪ 拐点；对每个候选区间 `[i,j]` 拟合
* `Segment`：弦（端点插值）；
* `Arc`：过两端点、对弓高做一维搜索（4 轮局部对数网格细化）；
* `Bezier`：端点固定的三次最小二乘。

**端点插值**是有意的选择：相邻基元共享断点 ⇒ `ExactJoin` 的定义域条件自动满足，一条笔画就是一个合法的 `Join`。

代价 `cost(prim) = L·(rms/σ)² + λ·#params`（`L` 为区间弧长，使代价与采样密度无关）。
动态规划在断点序列上求 K 条最小代价路径（Top-K）；每个基元携带 `SourceSupport(stroke, raw_lo, raw_hi)`。
**[已证明]** 对给定候选断点集与每段的拟合器，DP 返回的是该离散问题的精确 Top-K；
它**不是**连续问题（断点可在任意位置）的全局最优。

## 4. 谓词（R）

19 个谓词（`predicates/`）：`Parallel, Perpendicular, Collinear, Intersect, EndpointTouch, Tangent, SmoothJoin, Closed,
SameLength, Symmetric, LeftOf, RightOf, Above, Below, Inside, Overlap, Aligned, Superscript, Subscript`。

每个谓词是一个**带符号残差** `ρ(objs) ∈ ℝ^k`（`ρ=0` ⇔ 理想成立）加上尺度 `σ`：
`score = exp(−½‖ρ/σ‖²)`，`holds ⇔ ‖ρ‖ ≤ kσ`。`σ` 可由样本估计（`fit_sigma`）。
`explain()` 返回残差、尺度、得分和公式文本；`preimage/project` 给出"使谓词成立的对象集合/最近对象"
（如 `Parallel.project` 绕中点旋转第二条线段的最小角）。**没有任何谓词是学习出来的黑箱函数。**

布局谓词共用 8 维残差 `layout_residuals(parent_box, child_box)`（水平间隙、垂直中心差、上/下沿差、尺寸对数比等，
全部除以父符号尺寸）。关系模型（§6）就是这 8 维残差上的类条件高斯。

## 5. 符号层（C 的第 1–3 级）

* 特征：从**已拟合的基元**（不是原始点）计算的 110 维显式几何量（每维有名字，`features.FEATURE_NAMES`）：
  基元类型计数、长度比、方向直方图、转向量、端点位置、包围盒形状、笔画间相对位置等。
* 分类器：类条件高斯混合，**共享收缩协方差** ⇒ 判别函数对特征是线性的；
  `explain(x, cls)` 列出对得分贡献最大的特征。分量由 k-means 初始化的闭式 ML 得到。
* `JUNK` 类：由非真实符号的笔画组训练，给切分提供"这不是一个符号"的证据。
* 相邻笔画对的 merge/split 高斯模型；切分 = 在时间连续的笔画组上做 K-best DP，
  未被解释的笔画付固定代价（`unexplained`）而不是被强行并入某个符号。

**限制（定义性选择）**：切分只考虑时间上连续的笔画组（≤4 笔）。CROHME 2023 训练集中 0.46% 的符号不满足，
这些符号在当前系统中无法被正确切分。

## 6. 布局文法（G）与解析

符号布局树（SLT，不是语义 AST）：`Sym | Seq | Sup | Sub | Frac | Root | UnderOver | Delimited`。
不做任何代数化简（`x−x` 不会被改写）。输出关系标签与 SymLG 一致：`Right, Sup, Sub, Above, Below, Inside`。

关系模型：`p(role | residuals, 父类型, 子类型)`，高斯 + 回退层级（具体标签对 → 类型对 → 全局），带平滑先验。

解析器：在符号集合上的记忆化自顶向下图表（`grammar/parser.py`）：取最左符号的最外层**支配者**为头
（分数线、根号、大算子由显式几何测试判定），其余符号按关系模型分配角色，递归。
图表键 = (覆盖的符号集合, 非终结符)；每个状态保留 K 个最优推导；每个符号恰好使用一次（`check_tree` 断言）。

得分 `total = seg + w_cls·Σ log p(label) + w_rel·Σ log p(role) + w_lm·bigram`，其中 bigram 是 SLT 边上的
(父标签, 关系, 子标签) 计数模型，用树上的 max-product 重标注一次。4 个权重是整个系统仅有的"全局调节"参数，
用验证集坐标搜索（接受/拒绝日志见 `results/train_history.json`）。

## 7. 相似度

`geometry/similarity.py`：每个距离声明自己的不变性——
`chamfer`（无）、`aligned_curve_distance`（重参数化；可选平移/相似对齐，Procrustes 闭式解）、
`orientation_distance`、`endpoint_distance`、`width_distance`（仅在两者半径已知时）、
`parameter_distance`（同型基元参数）、`topology_distance`、`graph_matching_distance`、`reconstruction_coverage`。
`combined_distance` 返回各分量而不是只返回一个标量。

## 8. 学习（L, Θ）

参数 Θ 只有：基元拟合的 `(σ, λ)`、高斯的均值/协方差/先验、关系高斯、bigram 计数、4 个全局权重、概念库。
全部通过闭式 ML / 计数 / k-means / 坐标搜索得到；训练日志记录每一步的更新类型。
逆算子类型 A–E 的定义与链式法则见 `inverse_chain_rule.md`。

**加权 L2 最速下降 = 归一化阻尼 GN [已证明]**：`min gᵀd s.t. dᵀMd=1` 的解为 `d = −M⁻¹g/√(gᵀM⁻¹g)`；
取 `g=Jᵀr`、`M=JᵀJ+λI` 即得。
