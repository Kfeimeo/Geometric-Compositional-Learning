# 规范化、等价层级与 E-graph

代码：`core/expression.py`、`canonical/{rewrite,normalizer,egraph}.py`、`core/provenance.py`；
测试 `tests/test_canonical.py`；实验 B（`experiments/exp_b_canonical.py`）。

## 1. 表达式与 hash-consing

`Expr(op, args, params)` 不可变且**驻留**（hash-consed）：结构相同的表达式是同一个 Python 对象，
`id = SHA-256(op, params, 子节点 id)`（Merkle）。浮点参数用 `float.hex()` 进入键 ⇒ 相等是**逐位相等**，
没有任何容差。未知曲线类型以 `Opaque` 叶子进入（键为其 `canonical_key()`）。

hash-consing 只识别**语法**相同；语义相同靠下面的重写。

## 2. 三个等价层级

| 层级 | 定义 | 是谁的同余 |
|---|---|---|
| `param` | 作为函数 `[0,1]→ℝ²×ℝ≥0` 相等 | `Rev, Slice, Join, Xform, Group` 全部 |
| `path` | 作为有向路径相等（差一个单调重参数化） | `Rev, Join, Xform, Region`；**不是** `Slice` 的同余 |
| `region` | 支撑区域 `S(f)` 相等 | 只对区域算子 |

**反例（path 不是 Slice 的同余）[已证明]**：取非对称的三次 Bézier `h`，用 de Casteljau 在 `u=½` 处细分为 `h₁,h₂`，
令 `f = Join(h₁,h₂)`。`f` 与 `h` 走过同一条有向路径（path 等价），但 `Join` 的断点是 `b = L(h₁)/L(h) ≠ ½`，
所以 `Slice(f,0,b)` 恰好是 `h₁`、终点 `h(½)`，而 `Slice(h,0,b)` 的终点是 `h(b) ≠ h(½)`：两者连 path 等价都不是。∎
因此 path 级规则（`adjacent-slices`, `bez-merge`）在 `Slice` 之下被禁用（`_find_redex(under_slice=True)`）。

## 3. 重写规则

代数规则（与基元类型无关）：
`rev-rev`, `join-flatten`, `rev-join`, `slice-full`, `slice-slice`, `slice-rev`, `xform-compose`,
`xform-identity`, `xform-join`, `rev-xform`, `slice-xform`, `union-ACI`, `inter-ACI`, `group-sort`。

几何规则（需要知道基元）：
`rev-leaf / slice-leaf / xform-leaf`（把算子推入叶子参数：`Rev(Seg(A,B)) → Seg(B,A)` 等），
`degenerate`（零长基元 → `Dot`），`seg-merge`（共线、同向、半径函数可拼接的相邻线段），
`arc-merge`（同圆、同向、相接的圆弧），`join-drop-dot`，
path 级：`adjacent-slices`、`bez-merge`（de Casteljau 细分的逆），
region 级：`region-orient`, `region-rev`, `region-join`。

**精确与近似严格分离。** 规则条件里的 `EXACT_TOL = 1e-12` 只用于吸收浮点舍入，不是相似度阈值。
近似化简是另一组 API：`quantize(e, ε)`（参数量化）与 `approx_simplify(points, ε, fit)`，
返回值带误差上界，且**从不**被 `N` 调用。

## 4. 规范化函数 N

`normalize(e, level)`：两阶段、最内优先。**阶段 1** 只用代数规则重写到不动点，**阶段 2** 用全部规则；
两阶段共用一份历史，返回 `(N(e), Provenance)`。

分两阶段的原因（真实数据上发现的问题，见实验 B）：若先把 `T` 推入叶子参数再推 `T⁻¹`，会舍入两次，
`Xform(T⁻¹, Xform(T, e))` 的范式与 `e` 的范式在最后一位不同；先做代数合成 `T⁻¹∘T = I` 则精确消去。
单阶段策略在真实拟合笔画（任意浮点坐标）上只把 250 组浮点精确变体中的 15 组合并为同一范式。

* **终止性 [度量论证 + 测试，未形式化]**：取字典序度量（`Rev/Slice/Xform` 节点到叶子的总深度，`Join` 嵌套深度，叶子数）；
  每条规则严格降低它（算子下推减少第一项，展平减少第二项，合并减少第三项）。实现另有 `max_steps` 保险。
* **幂等性**：`N(N(e)) is N(e)`（测试 + Hypothesis）。
* **语义保持**：每条规则保持其声明层级的语义（逐规则测试 + 随机表达式上采样比较，误差 ~1e-15）。
* **合流性——只在"模浮点舍入"下成立 [实验观察 + 已知反例]**：
  实数算术下这些规则是合流的（我们没有形式化证明，属于 **[猜想]**，有随机测试支持）；
  浮点下有两类反例：(a) `T⁻¹∘T` 与恒等相差 ~1e-16，于是 `Xform(T⁻¹, Xform(T, e))` 的范式参数与 `e` 的范式
  可能差最后一位；(b) 非二进分点处的 `slice-slice` 两种结合顺序给出不同舍入；
  (c) 先细分再变换再合并的 Bézier 与直接变换的 Bézier 控制点差最后几位；
  (d) `Rev(Arc)` 把 `(θ₀, Δθ)` 变为 `(θ₀+Δθ, −Δθ)`，两次下推后 `θ₀` 不一定逐位复原（代数阶段的 `rev-rev` 避免了这种情况，但 `Rev(Join(Rev a, Rev b))` 以外的写法仍可能触发）。
  规则应用顺序只能消除其中一部分；彻底的办法是让叶子参数化本身对这些算子精确封闭（例如圆弧用"中点角 + 半张角 + 方向符号"），列为后续工作。
  因此测试把变体分成"浮点精确"（二进平移/缩放、重结合、双重反转）和"不精确"两组：
  前者要求 `N(variant) is N(e)`，后者只要求语义相等。实验 B 分别报告两组的合并率。

方向与起点：`canonical_unoriented(e)` 在 `e` 与 `Rev(e)` 的范式中取键较小者，记录 `reversed_flag`；
`canonical_closed(e)` 对闭曲线在所有叶子起点（及可选反向）中取最小者，记录 `rotation`。
开曲线与闭曲线不会被混同（闭合性是 `|f(0)−f(1)| ≤ tol` 的判定，不是近似）。

## 5. Provenance

`Provenance.steps = [Step(rule, level, path, before, after)]`；
`restore(N(e))` 逆序回放并校验每一步 ⇒ **`Restore(N(e), Prov) is e` [已证明：构造性]**。
证据层与几何层分离：`Observed(geometry: Expr, support: SourceSupport…)`——两个几何相同但来自不同笔画的对象
有相同的 `geometry_id`、不同的 `evidence_id`；解析器的记忆键使用证据（覆盖的笔画集合），从不单用几何 id 合并状态。

## 6. E-graph

egg 风格实现（`ENode=(op, params, 子 e-class)`，并查集，hashcons，`rebuild` 做同余闭包）。
`Join/Union` 以二元形式进入 e-graph；规则是函数 `(egraph, class, node) → 新项`，包含上面的代数规则和叶子下推/合并。
`saturate` 受 `Limits(max_iters, max_nodes, max_seconds, max_memory_nodes)` 限制并报告停止原因；
`extract` 用自底向上的代价不动点提取最小代价项（代价 = 节点数 + 参数数，可替换）；
每次合并记录 `(rule, class_a, class_b)`。

与确定性范式的关系：在测试样例上 e-graph 提取结果与 `N` 一致（`simplify(e) is N(e)`）；
e-graph 额外能**证明两个表达式相等**而不需要它们有唯一范式（对不精确变体更鲁棒，代价是时间和内存，见实验 B）。
