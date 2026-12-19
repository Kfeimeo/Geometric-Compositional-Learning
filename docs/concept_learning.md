# 层次概念与自动概念发明

代码：`concepts/{programs,anti_unification,library,mdl,mining}.py`；测试 19、20；实验 F。

## 1. 层次

| 级 | 内容 | 表示 |
|---|---|---|
| 0 | 观测点列 | `InkInput.strokes` |
| 1 | 基元 `Dot/Seg/Arc/Bez` | `PrimitiveCandidate`（连续参数 + SourceSupport） |
| 2 | 笔画内结构（角、钩、环、波…） | 定性程序上的概念（手写或自动发明） |
| 3 | 符号 | 笔画组 + 类别后验 |
| 4 | 布局结构 `Seq/Sup/Sub/Frac/Root/UnderOver/Delimited` | SLT |

## 2. 定性程序

概念发明不在连续参数上做，而在**定性化**后的项上做（否则没有两个子树会完全相同）：

```
Symbol  ::= Strokes(Stroke, ...)
Stroke  ::= Prim | Join(Prim, ...)
Prim    ::= Dot | Seg(Dir) | Arc(Dir, Turn, Sweep) | Bez(Dir, Dir, Turn)
Dir     ∈ 8 个方向（→↘↓↙←↖↑↗，图像坐标 y 向下）
Turn    ∈ {cw, ccw, s}      Sweep ∈ {1,2,3,4} 个象限
```

定性化是有损的（**定义性选择**）：它是连续基元的一个商；概念库描述的是这个商上的规律，
连续参数仍保存在第 1 级，可随时取回。

## 3. 候选生成

1. **重复子树**：语料中出现次数最多的子项；
2. **Join 窗口（片段概念）**：`Join` 参数序列的连续窗口（长度 2..w）。片段概念在使用处被**拼接**回父 `Join`
   （`Library.spliceable`），所以 `Expand` 之后得到的是原来的扁平 `Join`；
3. **反合一（anti-unification）**：对同形的高频候选两两求最小一般泛化，不同处变成带类型的变量 `?i:Sort`，
   得到带参数的概念（arity ≤ `max_arity`）。

## 4. MDL 评分

每个 token 的码长取 `log₂|V|`（均匀码；`V` 为词表，含库内概念名）。
把一个大小为 `b`（含变量）的体、`a` 个变量的概念抽象出来、使用 `n` 次的增益：

`gain = log₂|V| · ( n·(b − a − 1) − (b + 1) )`

即每次使用把 `b−a` 个 token 换成 1 个调用 token，库里一次性付 `b+1`。每轮贪心选增益最大的候选，
改写语料后重新统计（旧概念可以出现在新概念的体里 ⇒ 层次化）。`min_prims=2` 排除只含一个基元的平凡概念。

**性质**
* `Expand(Compress(p)) is p` **[已证明：构造性 + 测试]**——`Compress` 只做模式匹配替换，`Expand` 代入并拼接；
  对所有语料程序断言对象级相等（实验 F 报告 `lossless_expand`）。
* 总描述长度（程序 + 库）每轮严格下降，否则停止 **[由贪心准则保证]**。
* 均匀码是简化；真实的自适应码会给高频 token 更短的码，绝对比特数会不同 **[限制]**。
* `validate(lib, heldout)`：只保留在留出语料上也有正增益的概念。

## 5. 手写概念与混合库

实验 F 对比四种库：无（固定基元词表）/ 手写 / 自动 / 混合（先用手写库压缩，再在其上挖掘）。
手写的第 2 级概念是规格中名称的**定性近似**：

| 名称 | 定义 |
|---|---|
| `ParallelPair(d)` | `Strokes(Seg(d), Seg(d))` |
| `Cross(d₀,d₁)` | `Strokes(Seg(d₀), Seg(d₁))` |
| `Loop(d,turn)` | `Arc(d, turn, 4q)` |
| `Hook(d₀,d₁,turn,q)` | `Join(Seg(d₀), Arc(d₁,turn,q))` 片段 |
| `Wave(…)` | `Join(Arc(·,cw,·), Arc(·,ccw,·))` 片段 |
| `Corner(d₀,d₁)` | `Join(Seg(d₀), Seg(d₁))` 片段 |

（`Cross` 没有检查两条线段真的相交——定性程序里没有位置信息；这是近似。带度量条件的版本应当用 §4 的谓词
`Intersect/Parallel` 作为概念的前置条件，尚未实现。）

## 6. 概念对识别的作用

当前识别器的特征直接来自第 1 级基元，**不依赖**概念库；实验 F 只测量"把概念使用次数作为附加特征"的效果。
概念库目前的主要作用是压缩与可解释的结构统计（哪些类别复用同一个子结构）。
