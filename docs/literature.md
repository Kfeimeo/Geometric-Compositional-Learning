# GeoNeSy v0.1 文献综述

本文档回顾 GeoNeSy v0.1 直接依赖的十篇相关工作。对每篇工作给出：核心思想、GeoNeSy 实际借鉴的机制、
与 GeoNeSy 的差异、论文中已确立的理论与结果，以及**本次调研实际能访问到的原文层级**。

## 0. 阅读说明与诚信声明

- 调研日期：2026-12-19。所有“已访问”的内容均为当日通过网络实际抓取并阅读的文本。
- 访问层级的三种标注：
  - **full text accessed**：抓取了论文全文（PDF 转文本）并阅读了与本项目相关的章节；
  - **abstract only**：只拿到摘要与书目信息（可能另有二手来源，会单独标出）；
  - **NOT ACCESSIBLE — described from general knowledge, unverified**：原文与摘要均未获取。
- 本文出现的**具体数字只来自实际抓取到的来源**，并在该处注明出处。未能核实的内容一律显式标注“未核实”。
- 本文不包含 GeoNeSy 自身的任何实验结果；GeoNeSy 的结果见实验文档，不在此处预设。
- “GeoNeSy 借鉴的机制”描述的是**设计层面的对应关系**（依据项目设计说明）；具体实现是否与之完全一致，
  以源码和测试为准。

访问情况一览：

| # | 论文 | 访问层级 |
|---|------|----------|
| 1 | PaleoSketch (Paulson & Hammond, IUI 2008) | abstract only（另读了同作者后续论文全文作为二手来源） |
| 2 | Simistira et al., PRL 2015 | NOT ACCESSIBLE（仅书目信息 + 两处二手引述） |
| 3 | A General Framework for the Recognition of Online Handwritten Graphics (arXiv 1709.06389) | full text accessed |
| 4 | ZeroC (arXiv 2206.15049) | full text accessed（正文；附录未细读） |
| 5 | DreamCoder (arXiv 2006.08381 v1) | full text accessed（arXiv v1 正文；PLDI 2021 版本未单独核对） |
| 6 | Difference Target Propagation (arXiv 1412.7525) | full text accessed |
| 7 | A Theoretical Framework for Target Propagation (arXiv 2006.14331) | full text accessed（正文；补充材料中的证明未细读） |
| 8 | egg (arXiv 2004.03082) | full text accessed |
| 9 | Differentiable Vector Graphics Rasterization (SIGGRAPH Asia 2020) | full text accessed |
| 10 | ICDAR 2023 CROHME 竞赛报告 | full text accessed（HAL 开放版本 hal-04264727） |

---

## 1. PaleoSketch: Accurate Primitive Sketch Recognition and Beautification

Paulson, B. & Hammond, T. IUI 2008, pp. 1–10. DOI: 10.1145/1378773.1378775

### 核心思想

先把单笔画识别成低层几何原语，再由原语按几何约束层次化地组合成高层形状。摘要指出，此前的低层识别器
只支持很少的原语类型；PaleoSketch 提出一个低层识别与“美化”（beautification，即输出理想化的几何形状）
系统，能够识别八种原语形状及其组合。摘要还把识别效果主要归因于两个新特征和一个新的排序算法，
它们对区分折线与曲线段很有效。

### GeoNeSy 实际借鉴的机制

- **“每种原语一个拟合测试 + 残差”** 的思路：GeoNeSy 对每段墨迹分别拟合 Dot / Segment / Arc / Bezier，
  用拟合误差比较候选解释。
- **在多个候选解释之间排序、并偏好更简单的解释**：GeoNeSy 用“拟合误差 + 复杂度惩罚”的动态规划分段
  代替 PaleoSketch 的启发式层次。
- **美化即拟合结果**：GeoNeSy 的原语参数本身就是可渲染的理想几何，可用于可视化检查。
- **“原语 → 约束 → 高层形状”** 的整体路线，与 GeoNeSy 的“原语 → 谓词 → 符号”一致。

### 与 GeoNeSy 的差异

- PaleoSketch 面向通用草图的单笔画分类；GeoNeSy 面向手写数学公式，一个笔画通常要被**切分**成多个原语。
- PaleoSketch 的原语集合是形状类别（见下）；GeoNeSy 的原语是统一接口 `f:[0,1] -> (x, y, r)` 的参数曲线，
  半径函数与中心线解耦，且原语必须能进入泛型组合算子（Reverse / Slice / Join / Transform）。
- PaleoSketch 用各原语各自的误差度量加启发式层次做决策；GeoNeSy 用统一的目标函数（误差 + 复杂度）做全局 DP。
- PaleoSketch 不涉及二维文法、规范化、逆运算或概念发明。

### 论文中已确立的内容

- 摘要中报告：识别八种原语形状及其组合，识别率 98.56%（来源：OpenAlex 收录的该论文摘要）。
- 二手来源（同作者后续论文 Paulson et al. 2008, *What!?! No Rubine Features?*，已读全文）给出的事实：
  - 该后续工作沿用 PaleoSketch 的形状集合，把单笔画分为九类：arc, line, curve, circle, ellipse, helix,
    spiral, polyline, complex；
  - PaleoSketch 的几何测试贡献了 31 个特征；数据集为 1800 个单笔画样本，来自 20 位用户；
  - 两个关键特征是 NDDE（normalized distance between direction extremes）和 DCR（direction change ratio）；
  - PaleoSketch 对每种原语使用各自的误差度量，并依赖启发式层次（heuristic hierarchy）决策，
    这使得给出归一化置信度比较困难——这正是后续论文要解决的问题。
- **未核实**：各原语测试的具体阈值、NDDE/DCR 的精确定义、排序算法细节、角点检测流程。
  本项目没有照搬这些细节，文档中也不引用它们。

### 访问状态

**abstract only。** ACM 原文为闭源，未获取全文。摘要来自 OpenAlex 元数据；
其余细节来自同作者后续论文全文（psi.engr.tamu.edu/wp-content/uploads/2018/01/paulson2008no.pdf），属二手信息。

---

## 2. Recognition of Online Handwritten Mathematical Formulas Using Probabilistic SVMs and Stochastic Context Free Grammars

Simistira, F., Katsouros, V., Carayannis, G. Pattern Recognition Letters 53 (2015), pp. 85–92.
DOI: 10.1016/j.patrec.2014.11.015

### 核心思想（基于标题与二手引述，未经原文核实）

把在线手写公式的结构分析表述为随机上下文无关文法（SCFG）下的解析问题：符号之间的空间关系由概率 SVM
给出概率，再由 CYK 类算法在文法约束下寻找最可能的解析树。

### GeoNeSy 实际借鉴的机制

- **“空间关系概率 + 文法解析”** 的总体分解：GeoNeSy 的 2D chart/beam 解析器同样把关系得分与文法规则
  结合，自底向上合并子表达式。
- **用少量显式几何特征判别空间关系**（二手来源称该文使用七个几何特征）：GeoNeSy 的关系谓词也是
  基于包围盒/基线/中心等显式几何量。
- **符号的垂直类型（ascender / centered / descender）影响关系判别** 的思想：GeoNeSy 在关系谓词中
  可按符号类型做基线归一化。

### 与 GeoNeSy 的差异

- 关系分类器：该文用（概率）SVM；GeoNeSy 用带高斯残差得分的显式几何谓词，不使用核方法。
- 二手来源称该文**假设符号已被正确识别**，并在解析中使用符号的时间顺序；GeoNeSy 从笔画出发，
  符号识别与结构解析都在系统内完成（解析器是否依赖笔画时间顺序以实现为准）。
- 该文没有原语层、规范化/E-graph、逆运算学习与概念发明。

### 论文中已确立的内容

以下均为**二手引述**，出自两篇已读全文的论文，不是本项目对原文的核实：

- Hu & Zanibbi, *MST-Based Visual Parsing of Online Handwritten Mathematical Expressions*（ICFHR 2016 稿）称：
  Simistira 等提出基于 CYK 的解析算法；用七个几何特征训练概率 SVM 识别两个符号或子表达式之间的空间关系；
  假设符号已正确识别，符号分为 ascender / centered / descender 三类；解析时使用符号的时间顺序；
  其基于 SVM 的符号关系分类器在 CROHME 2012 上错误率为 2.8%；文法为人工设计。
- Julca-Aguilar et al.（本综述第 3 篇）把该文归入“使用 Chomsky 范式的上下文无关串文法变体 + CYK 类算法”
  的一类方法。

### 访问状态

**NOT ACCESSIBLE — described from general knowledge, unverified.**
Elsevier/ScienceDirect 页面返回 403；Crossref、Semantic Scholar、OpenAlex 均不提供摘要。
已核实的只有书目信息（卷 53，页 85–92，2015 年 2 月）。上面的技术描述全部来自二手引述，须按未核实对待。

---

## 3. A General Framework for the Recognition of Online Handwritten Graphics

Julca-Aguilar, F., Mouchère, H., Viard-Gaudin, C., Hirata, N. S. T. arXiv:1709.06389 (2017)

### 核心思想

把一幅手写图形（数学公式、流程图等）建模为由**图文法**生成的带标号图：非终结顶点表示子部件，
终结顶点表示符号，边表示关系。识别即图解析：给定笔画集合，寻找代表最佳解释的解析树。流程分三步：

1. 生成**假设图（hypotheses graph）**：用分类器给出符号假设（顶点）与关系假设（边）及其得分；
2. 按文法递归划分笔画集合，构造**解析森林**，只考察假设图支持的划分；
3. 按代价函数（符号与关系得分的负对数的组合）从森林中抽取最优树。

该方法不要求笔画时间顺序等约束，因而可适配不同图形记法。

### GeoNeSy 实际借鉴的机制

- **“先生成带得分的符号/关系假设，再由文法约束搜索”** 的两阶段结构。
- **代价 = 符号代价 + 关系代价（负对数似然）**，自底向上递归计算；GeoNeSy 的解析得分采用同样的可加形式。
- **用阈值剪枝控制复杂度**（该文有符号/关系标签剪枝阈值与树剪枝阈值）；GeoNeSy 对应的是 beam 宽度与
  候选得分阈值。
- **解析树即推导记录**：GeoNeSy 的每个结果输出可检查的推导过程。
- 一个重要的**诊断方法**：区分“正确解释是否存在于候选集中”（召回上界）与“是否被最终选中”。
  GeoNeSy 的失败分析应沿用这一划分。

### 与 GeoNeSy 的差异

- 该文的符号分割/分类与关系分类使用**多层神经网络**（shape context 描述子 + 符号/关系图像，softmax 输出）；
  GeoNeSy 主模型禁止使用神经分类器，改用显式几何特征 + 对角高斯生成模型 + 模板匹配。
- 该文是通用图文法（右部可为任意图）；GeoNeSy 是带类型的布局文法，规则集固定为
  Seq / Sup / Sub / Frac / Root / UnderOver / Delimited。
- 该文的最小单位是笔画；GeoNeSy 在笔画之下还有原语层和组合算子层。
- 该文没有规范化、等价合并、逆运算学习或概念发明。

### 论文中已确立的内容（来源：论文全文）

- 在 CROHME-2014 测试集上，该方法的完全正确表达式识别率为 33.98%（≤1/≤2/≤3 个错误时分别为
  43.10% / 47.56% / 49.29%）；同表中竞赛系统 III 为 62.68%。
- 78.40% 的假设图包含完整的正确表达式，而最终只识别出 33.98%，作者据此认为瓶颈在树抽取阶段。
- 流程图数据上：完全识别 34% 的流程图，而 67% 的流程图在假设图中被完整表示。
- 论文讨论了基于 CNF + CYK 的方法需要把二维输入分解为一维序列的局限性。

注意：摘要称“达到 state-of-the-art 精度”，但正文表 1 显示在 CROHME-2014 表达式识别率上并非最高。
本项目只引用表中数字，不沿用该定性说法。

### 访问状态

**full text accessed**（arXiv PDF v1，转文本后阅读了方法、实验与讨论部分）。

---

## 4. ZeroC: A Neuro-Symbolic Model for Zero-shot Concept Recognition and Acquisition at Inference Time

Wu, T., Tjandrasuwita, M., Wu, Z., Yang, X., Liu, K., Sosič, R., Leskovec, J. NeurIPS 2022. arXiv:2206.15049

### 核心思想

把一个视觉概念表示为图：节点是组成概念的模型，边是它们之间的关系。概念与关系都用**能量模型（EBM）**
表示——输入图像、掩码和标签，掩码正确指示概念/关系时能量低。对一个训练中没见过的层次概念，
只要给出它的符号图结构，就可以把已学到的概念 EBM 与关系 EBM **相加**，得到新概念的模型
（论文 Definition 2.1 的 Hierarchical Composition Rule：组合能量为所有节点与边的能量之和，组合掩码取各掩码的最大值）。
反方向上，系统也可以从一张图像中解析出概念图，从而在推理时“习得”新概念。
检测通过在能量面上做 SGLD 采样完成。论文举的例子是：由“line”概念和“parallel / perpendicular”关系
组合出字母 F 或矩形。

### GeoNeSy 实际借鉴的机制

- **概念 = 组成部件 + 关系的图**，以及**组合得分 = 节点得分与边得分之和**。GeoNeSy 的符号模板得分
  是原语匹配项与谓词残差项（高斯负对数）的可加组合，形式上与能量求和一致。
- **由已有概念和关系零样本地定义新概念**：GeoNeSy 的符号模板/发明的概念都是在已有原语与谓词之上
  声明式定义的，不需要为新概念单独训练分类器。
- **组合泛化的评测思路**：在“部件见过、组合没见过”的设定下测试。这对应 GeoNeSy 的假设 H5。

### 与 GeoNeSy 的差异

- ZeroC 的概念与关系 EBM 是**神经网络**，作用于像素与掩码；GeoNeSy 的原语是解析参数曲线，
  谓词是闭式几何函数，没有学习到的黑盒能量。
- ZeroC 的推理是 SGLD 采样；GeoNeSy 用拟合、动态规划与 chart/beam 搜索。
- ZeroC 的实验域是作者自建的网格世界数据集（HD-Letter、HD-Concept 等）；GeoNeSy 面向真实手写墨迹。
- ZeroC 的概念图由人给定或从单张图像解析；GeoNeSy 的概念发明基于语料上的 MDL 压缩。

### 论文中已确立的内容（来源：论文全文正文）

- 层次组合规则的定义（能量求和、掩码取最大）。
- 作者自建 Hierarchical-Concept 语料并在其上报告分类准确率与检测 IoU。
  本综述**没有逐项核对表格数字，因此不引用任何具体数值**。
- 论文称附录 A.3 证明了关于空掩码正则项的一个必要条件；该证明本次未阅读。

### 访问状态

**full text accessed**（arXiv PDF；阅读了方法与实验设置正文，附录未细读，结果表未逐项核对）。

---

## 5. DreamCoder: Growing generalizable, interpretable knowledge with wake-sleep Bayesian program learning

Ellis, K., Wong, C., Nye, M., Sablé-Meyer, M., Cary, L., Morales, L., Hewitt, L., Solar-Lezama, A.,
Tenenbaum, J. B. arXiv:2006.08381 (2020)；任务说明中引用的会议版本为 PLDI 2021。

### 核心思想

把学习视为程序归纳，并让系统自己扩充所用的语言。一个 wake-sleep 循环交替进行：

- **Wake**：在当前库和识别模型引导下，为每个任务搜索后验概率高的程序（既能解题，描述长度又短）；
- **Abstraction sleep**：重构已找到的程序，把反复出现的结构抽成新的库函数。目标是最小化
  “库的描述长度 + 各程序在该库下重构后的描述长度”；
- **Dreaming sleep**：在回放的任务与从生成模型采样的“梦境”任务上训练神经识别模型，以加速后续搜索。

为了在指数多的重构中搜索，论文引入一种结合 version space algebra 与等价图（equivalence graphs，
引用的是 equality saturation 的工作）的数据结构。

### GeoNeSy 实际借鉴的机制

- **以 MDL/压缩为目标的库学习**：GeoNeSy 的概念发明用“库的代价 + 用库重写后语料的代价”作为评分，
  只接受能降低总描述长度的抽象。
- **抽象必须是可复用、可继续组合的**：发明的概念回到库中，可参与下一层组合。
- **重构暴露共享结构**：GeoNeSy 的对应做法更简单——先把表达式规范化，再在规范子树上做频繁子树挖掘
  与 anti-unification，得到带参数的子结构。
- **无损展开**：发明的概念可以展开回原始表达式（对应项目测试“Lossless concept expansion”）。

### 与 GeoNeSy 的差异

- DreamCoder 的对象是 λ 演算程序，重构通过逆 β 归约进行；GeoNeSy 的对象是一阶的几何组合项，
  只做一阶 anti-unification，不做高阶抽象。
- DreamCoder 有神经识别模型引导搜索；GeoNeSy 主模型没有神经搜索引导。
- DreamCoder 用 version space 表示海量重构；GeoNeSy 依靠规范化 + hash-consing + 小型 E-graph 合并等价形式，
  规模与完备性都远小于前者。
- DreamCoder 的任务是给定输入输出或图像的程序合成；GeoNeSy 的“任务”是带标注的手写符号与表达式。

### 论文中已确立的内容（来源：arXiv v1 正文）

- 系统应用于八个领域。
- 重构时把 λ 演算求值步数上界设为 3；一个约 10^6 节点的 version space 可表示论文图 3 中约 10^14 种重构。
- 文本编辑领域的一组结果：学习前在 10 分钟内解出 3.7% 的问题，学习后为 79.6%；
  对比的最佳合成器（CVC4）为 82.4%。
- 论文报告在图形与搭塔两个领域，消融/替代模型在留出任务上不超过 60%，而完整系统接近 100%。
- 这些是**实验性结果**，不是理论保证；MDL 库学习能否迁移到手写墨迹的子笔画结构，论文没有涉及。

### 访问状态

**full text accessed**（arXiv v1 正文；补充材料未读；PLDI 2021 版本未单独获取，两者细节可能有出入）。

---

## 6. Difference Target Propagation

Lee, D.-H., Zhang, S., Fischer, A., Bengio, Y. ECML/PKDD 2015. arXiv:1412.7525

### 核心思想

不向下传梯度，而是给每一层计算一个**目标值**，各层只最小化局部损失。目标由上一层目标经“反向映射” g_i
传下来。若 g_i 是 f_i 的精确逆，则下层达到目标时上层恰好达到目标；实际中 g_i 只是学出来的近似逆
（f_i / g_i 构成自编码器，逆映射损失为带噪声注入的重构误差）。为抵消逆映射不精确带来的偏差，论文提出
线性修正的目标公式：

    ĥ_{i-1} = h_{i-1} + g_i(ĥ_i) - g_i(h_i)

即 difference target propagation。当 g_i 为精确逆时它退化为原始 target propagation。

### GeoNeSy 实际借鉴的机制

- **“传目标而不是传梯度”**：GeoNeSy 的学习把期望输出（正确的符号/结构）沿管线向回传成各中间表示的目标，
  再做局部拟合。
- **精确逆优先**：当算子可逆时直接用解析逆（如 Reverse、相似变换的逆）；这是论文中 g_i = f_i^{-1} 的理想情形，
  在 GeoNeSy 中因算子是显式几何运算而可以**真正成立**，不需要学习逆映射。
- **差分修正的思想**：对不可精确求逆的算子，GeoNeSy 的代理逆同样以“当前值 + 修正量”的形式给出目标，
  保证修正量在目标等于当前输出时为零。
- **局部损失**：每个模块只针对自己的目标优化自己的参数。

### 与 GeoNeSy 的差异

- DTP 的层是神经网络层，逆映射是**学出来的**；GeoNeSy 的算子是几何/符号运算，逆是解析的、集合值的，
  或由投影/阻尼 Gauss-Newton 数值求得。
- DTP 只处理单值逆；GeoNeSy 需要处理**集合值原像**（一个输出对应多个输入）以及离散结构选择。
- DTP 的动机之一是生物可信性与离散/随机单元；GeoNeSy 的动机是可解释性与利用已知的几何结构。

### 论文中已确立的内容（来源：论文全文）

- **Theorem 1**：若 g_i = f_i^{-1}，且 f_i 形如 h_i = W_i s_i(h_{i-1})（s_i 为可微、单调递增的逐元素函数），
  则当输出目标步长足够小时，target propagation 的更新方向与反向传播更新方向夹角不超过 90 度。
- **Theorem 2**：按上面的差分公式取目标，若 ĥ_i - h_i 足够小、f_i 与 g_i 可微，且
  (I - J_f J_g)^T (I - J_f J_g) 的最大特征值小于 1，则 ||ĥ_i - f_i(ĥ_{i-1})||² < ||ĥ_i - h_i||²。
- 实验（均为论文自报）：MNIST 确定性网络测试误差 1.94%（TP）对 1.86%（BP）；换用 ReLU 时为 3.15% 对 1.62%；
  CIFAR-10（置换不变设定）平均测试准确率 50.71%（TP）对 53.72%（BP）；
  MNIST 随机网络测试误差 1.54%（DTP）对基线 1.71%。
- 这些定理都带有“小步长/近似逆足够好”的条件，**不构成全局收敛保证**。

### 访问状态

**full text accessed**（arXiv PDF v5）。

---

## 7. A Theoretical Framework for Target Propagation

Meulemans, A., Carzaniga, F. S., Suykens, J. A. K., Sacramento, J., Grewe, B. F. NeurIPS 2020. arXiv:2006.14331

### 核心思想

从数值优化的角度分析 target propagation：在可逆网络上，TP 计算隐藏层目标的方式等价于
带块对角近似的 **Gauss-Newton** 优化，因此与反向传播有本质区别（反向传播用 Jacobian 的转置，
TP 用 Jacobian 的逆）。对现实中的不可逆网络，DTP 的目标不再是 Gauss-Newton 目标；论文提出
difference reconstruction loss（DRL）来训练反馈映射，使其传播近似 GN 目标，并允许从输出直接反馈到各隐藏层。

### GeoNeSy 实际借鉴的机制

- **把“传目标”理解为 Gauss-Newton / 伪逆步**：GeoNeSy 对不可精确求逆的算子使用阻尼 Gauss-Newton
  （阻尼伪逆）代理逆，其理论依据即此文。
- **最小范数更新的观点**：在能够把输出推向目标的所有修正中取范数最小者。GeoNeSy 把它推广为
  可选范数（L1 / L2 / L∞ / 加权 L2）下的最速下降。
- **阻尼/正则化**：Jacobian 病态时必须加阻尼，这是 GeoNeSy 数值逆的默认做法。
- **警示**：不可逆时，逐层逆的复合不等于整体的 GN 目标。GeoNeSy 的测试项
  “Pseudoinverse non-composition counterexample” 正是针对“伪逆不可复合”这一点。

### 与 GeoNeSy 的差异

- 该文研究神经网络、可学习的反馈权重与生物可信性；GeoNeSy 的 Jacobian 来自显式几何算子
  （解析或局部自动求导），没有反馈网络要训练。
- 该文的理论针对连续、可微的层；GeoNeSy 还有离散的结构选择与集合值原像，这部分**不在该理论覆盖范围内**。
- 该文的收敛结果限于线性网络（见下），不能直接搬到 GeoNeSy 的非线性几何管线上。

### 论文中已确立的内容（来源：论文正文；证明在补充材料中，未细读）

- **Condition 1（可逆网络）**：h_i = s_i(W_i h_{i-1})，s_i 可微、单调递增且可逆，W_i 为可逆矩阵，
  反馈函数取前向映射的精确逆。
- **Lemma 1**：在 Condition 1 下且输出目标步长足够小时，目标更新的一阶近似为输出误差左乘
  “从该层到输出的 Jacobian 的逆”。
- **Theorem 2**：可逆网络、mini-batch 大小为 1、L2 输出损失、步长趋于 0 时，TP 用块对角近似的
  Gauss-Newton 曲率矩阵计算各层目标；整体是 GN（算目标）与梯度下降（更新参数）的混合方法。
- **Lemma 3 及其后的分析**：不可逆网络上 DTP 的目标更新由反馈 Jacobian 的连乘给出，一般不等于 GN 目标。
- **Theorem 4**：噪声幅度趋于 0 时 DRL 的极限形式，说明最小化 DRL 能让反馈映射传播近似 GN 目标。
- **Theorem 5**：收缩型线性多层网络、batch 为 1 时，GN 目标法的参数更新是特定约束下的最小范数更新。
- **Theorem 6**：任意结构的线性多层网络上，更新方向与损失梯度夹角在 90 度以内，
  且学习率无穷小时收敛到全局最小。
- 论文明确说明：对非线性网络，最小范数解释不再严格成立，方法也不收敛到损失函数的真正局部极小。

### 访问状态

**full text accessed**（arXiv PDF v4 正文；补充材料证明未细读；实验数值未逐项核对，本文不引用）。

---

## 8. egg: Fast and Extensible Equality Saturation

Willsey, M., Nandi, C., Wang, Y. R., Flatt, O., Tatlock, Z., Panchekha, P. POPL 2021. arXiv:2004.03082

### 核心思想

E-graph 紧凑地表示大量表达式上的同余关系。Equality saturation 不做破坏性重写，而是把重写规则反复
应用到 e-graph 上、只增不删，饱和或超时后再按代价函数**抽取**最优表达式。论文的两项贡献：

- **Rebuilding**：把不变量（同余不变量、hashcons 不变量）的恢复推迟到饱和迭代的阶段边界，
  用去重的 worklist 批量修复；
- **E-class analysis**：给每个 e-class 附加来自半格的分析事实（如常量折叠、自由变量），
  随 e-graph 增长而传播与合并，使无法写成纯语法重写的领域知识得以集成。

### GeoNeSy 实际借鉴的机制

- **数据结构**：union-find + hashcons + e-node/e-class，以及同余闭包。
- **Equality saturation 工作流**：读（匹配所有规则）与写（合并）分阶段，然后再恢复不变量。
- **按代价函数抽取代表元**：GeoNeSy 用它选出规范形式。
- **Hash-consing**：结构相同的子项共享同一节点，这也是 GeoNeSy 规范化层的基础。
- 应用场景：合并几何组合项的等价写法，例如 Rev(Rev(f)) = f、Rev(Join(f,g)) = Join(Rev(g),Rev(f))、
  Join 的结合律。

### 与 GeoNeSy 的差异

- GeoNeSy 的 E-graph 是一个**小型 Python 实现**，目的是验证机制，不追求 egg 的性能；
  是否实现了延迟 rebuilding 与 e-class analysis，以源码为准。
- egg 的重写是语法上的精确等式；GeoNeSy 的部分等价只在数值容差内成立（例如弧长参数化的 Join），
  需要区分“理论精确恒等”与“浮点近似相等”，后者不应无条件并入同一 e-class。
- egg 用于编译优化与程序综合；GeoNeSy 用于压缩识别候选空间（假设 H2）。

### 论文中已确立的内容（来源：论文全文）

- 同余不变量与 hashcons 不变量的定义（Definition 2.6、2.7），以及 rebuilding 恢复同余不变量的论证。
- 论文自报的性能：延迟 rebuilding 使同余闭包整体快 88×、整个 equality saturation 快 21×（几何平均），
  且加速比随重写次数增长。
- 复现 TASO 的一部分验证任务：egg 用时 1.56 秒（论文称快 15×），使用批量求值时 0.52 秒（快 47×）。
- 三个案例研究领域：浮点精度（Herbie）、线性代数优化（Spores）、CAD 程序综合；
  其中 egg 后端比 Herbie 原有化简器快 3000× 以上。
- 以上性能数字属于 egg 的 Rust 实现，**不能外推到 GeoNeSy 的 Python 实现**。

### 访问状态

**full text accessed**（arXiv PDF v3）。

---

## 9. Differentiable Vector Graphics Rasterization for Editing and Learning

Li, T.-M., Lukáč, M., Gharbi, M., Ragan-Kelley, J. ACM TOG 39(6), SIGGRAPH Asia 2020

### 核心思想

矢量图形的光栅化在做了像素预滤波（抗锯齿）之后对曲线参数是可微的。论文给出两种可微方案：

- **Monte Carlo 多重采样**：把像素颜色写成对各形状区域的积分之和，用 Reynolds 输运定理对边界求导，
  通过在形状边界上采样估计边界项；可得到对曲线参数的无偏逐像素梯度，并正确处理遮挡；
- **解析预滤波**：基于像素中心到曲线最近点的有符号距离做近似解析滤波，略快，但有 conflation 等瑕疵。

描边的判定方式是：点到曲线最近点的距离小于描边半宽即在描边内。支持的图元基于 SVG：
含直线/二次/三次段的路径、椭圆、圆、矩形，带描边、填充与渐变（当前实现把圆弧转成三次曲线）。

### GeoNeSy 实际借鉴的机制

- **“曲线参数 → 像素”可微** 这一事实本身，是 GeoNeSy 里程碑 10（离线 PNG 扩展）的理论依据：
  原语参数可以直接对栅格损失做局部优化。
- **描边 = 中心线 + 宽度，用点到曲线的距离判定覆盖**：与 GeoNeSy 的 `(x, y, r)` 表示（中心线 + 半径函数）
  自然对应；GeoNeSy 的渲染可采用基于距离的软覆盖函数。
- **不要把曲线先离散成折线再求导**：论文指出这种转换会破坏可微性。GeoNeSy 的梯度应尽量经由解析的
  曲线求值得到。

### 与 GeoNeSy 的差异

- diffvg 是通用的高质量渲染器（遮挡、填充、渐变、GPU 实现）；GeoNeSy 只需要单色笔画的简单软渲染，
  **不依赖 diffvg 库本身**，也没有实现 Reynolds 边界采样。
- diffvg 的描边宽度是每条路径一个参数；GeoNeSy 的半径是沿曲线变化的函数 r(t)。
- diffvg 的应用是编辑、矢量化与生成模型（论文示例使用了深度感知损失、VAE、GAN）；
  GeoNeSy 的主模型不使用这些神经组件。
- diffvg 只对连续参数可微，论文明确指出拓扑的离散变化不在其处理范围内；
  GeoNeSy 的离散结构选择同样必须由搜索而非梯度完成。

### 论文中已确立的内容（来源：论文全文）

- 预滤波后光栅化可微；Monte Carlo 变体借助 Reynolds 输运定理给出无偏梯度。
- 点到三次 Bézier 的距离没有闭式解，需要迭代求根；三次曲线的平行曲线是 10 次多项式曲线。
- 解析预滤波是近似，存在 conflation 瑕疵；Monte Carlo 变体图像质量更高。
- 论文尚未支持椭圆描边的解析距离（称可按三次曲线描边的方式处理）。

### 访问状态

**full text accessed**（项目主页 people.csail.mit.edu/tzumao/diffvg 的论文 PDF）。

---

## 10. ICDAR 2023 CROHME: Competition on Recognition of Handwritten Mathematical Expressions

Xie, Y., Mouchère, H., Simistira Liwicki, F., Rakesh, S., Saini, R., Nakagawa, M., Nguyen, C. T., Truong, T.-N.
ICDAR 2023, pp. 553–565. DOI: 10.1007/978-3-031-41679-8_33. HAL: hal-04264727

### 核心思想

第七届 CROHME 竞赛报告。设三个任务：在线（InkML 笔画）、离线（PNG 图像）、双模态。
三个任务的输出与评测都统一为 Symbol Label Graph（SymLG），按完全正确的表达式识别率排名，
首次可以在同一测试集上比较在线与离线系统。

### GeoNeSy 实际借鉴的机制

- **任务定义**：GeoNeSy v0.1 对应 Task 1（在线），输入 InkML，输出 SymLG / LaTeX。
- **数据格式**：InkML 中的笔画为 (x, y) 采样点序列；训练数据带笔画级标注和 MathML（presentation 模式），
  因此训练时可获得符号分割与标签。
- **评测协议**：以 SymLG 上的表达式识别率与结构识别率为主要指标，并报告“至多 1/2 个错误”的放宽指标；
  评测工具为 lgeval。
- **数据划分**：严格使用官方 train / validation / test 划分；竞赛评测时测试输入不带标注；但 Zenodo 发布包中的测试 InkML **含有**标注（`scripts/inspect_crohme.py` 实测），因此本项目在读取层面做隔离（见 architecture.md 泄漏面清单）。
- **SymLG 的评测特性**（见下）：结构错误会连带导致后续节点失配，分析 GeoNeSy 的错误时必须考虑这一点。

### 与 GeoNeSy 的差异

- 参赛系统几乎都是神经网络：报告描述的五支队伍分别使用 CNN/BLSTM 编码器-解码器、DenseNet 编码器 + 树解码器、
  CRNN + CTC + LSTM 语言模型、多任务 CNN + 视线图 + 最大生成树、BLSTM + 2D-CFG。GeoNeSy 主模型不使用其中任何一种。
- 最接近 GeoNeSy 结构的是带显式结构解析的两支队伍（DPRL RIT 的图解析、TUAT 的 2D-CFG），
  但它们的符号与关系打分仍由神经网络完成。
- 竞赛以识别率排名；GeoNeSy v0.1 的验收目标是数学机制、架构一致性与可学习性，**不以达到竞赛水平的识别率为目标**。

### 论文中已确立的内容（来源：HAL 开放全文）

- 新采集 3905 个手写公式（摘要）；正文说明经人工检查后得到约 3900 个表达式，采集自法国、日本、瑞典三地、
  150 多位参与者。
- Task 1（在线）数据规模（论文表 1）：训练集合计 157 132（其中人工生成 145 108，新样本 1045），
  验证集 1 702（Test 2016 的 1147 + 新样本 555），测试集 2 300（全部为新样本）。
- 人工生成数据两部分：约 76 224 个句法模式与约 68 884 个由 LaTeX 序列合成的模式。
- 六支队伍参赛；同一队伍（Sunia）赢得全部三个任务。
- Task 1 在 2023 测试集上的完全正确率（论文表 2）：Sunia 82.34，YP OCR 72.55，TUAT 41.10，DPRL RIT 38.19。
- 作者观察到同一批系统在 2023 测试集上的识别率低于 2019 测试集，据此认为新测试集更难。
- 论文指出 SymLG 评测的一个局限：节点标识符由符号在关系树中的位置决定，一处关系错误会使其后的节点
  全部重命名而失配，从而放大错误计数。

这些数字是**神经系统的成绩**，在本项目中只作为任务难度的背景参照，不是 GeoNeSy 的目标或结果。

### 访问状态

**full text accessed**（HAL 开放版本 PDF）。Springer 页面需登录，未使用。
另读了 Zenodo 数据集页面（10.5281/zenodo.8428035）：数据包为 `CROHME23.zip`，许可证 CC BY-NC-SA 3.0。

---

## 11. Established theory vs. GeoNeSy research hypotheses

### 11.1 已有工作确立的内容（prior art，GeoNeSy 不声称原创）

| 思想 | 来源 | 确立程度 |
|------|------|----------|
| 笔画 → 低层几何原语 → 按约束组合成高层形状；逐原语拟合测试与美化 | PaleoSketch | 工程方法 + 经验结果（摘要自报识别率） |
| 文法 + 关系概率的二维公式解析（SCFG / CYK） | Simistira et al. 及同类工作 | 成熟方法；该文细节本次未核实 |
| 假设图 + 图文法解析 + 可加负对数代价；候选召回与最终选择的差距分析 | Julca-Aguilar et al. | 方法 + 经验结果 |
| 概念 = 部件与关系的图；组合得分为各项之和；零样本组合 | ZeroC | 定义 + 在合成网格数据上的经验结果 |
| 以描述长度为目标的库学习；重构暴露共享结构 | DreamCoder | 方法 + 经验结果，无最优性保证 |
| 传目标代替传梯度；差分修正；局部损失 | DTP | 两个带小步长条件的定理 + 经验结果 |
| TP 与 Gauss-Newton 的关系；最小范数更新；不可逆时 DTP 的局限 | Meulemans et al. | 定理，但收敛结论仅限线性网络 |
| E-graph、同余闭包、equality saturation、代价抽取 | egg 及其引用的早期工作 | 算法正确性论证 + 性能实测 |
| 预滤波后矢量光栅化对曲线参数可微 | Li et al. | 数学推导（Reynolds 输运定理）+ 实现 |
| CROHME 2023 的任务、数据、SymLG 评测协议 | Xie et al. | 竞赛事实 |

此外，GeoNeSy 用到的下列工具属于教科书内容，不来自上述任何一篇，也不是本项目的贡献：
最小二乘曲线拟合、动态规划分段、对角高斯生成分类器、union-find、anti-unification、
Gauss-Newton / Levenberg-Marquardt 阻尼、各种范数下的最速下降方向。

### 11.2 GeoNeSy 自己的研究假设（均未被证明）

下列假设是本项目提出并要检验的，**上述文献都没有证明它们**。每条给出文献能提供的支持、
文献不能提供的部分，以及可证伪的判据。

**H1：少量参数化原语 + 泛型算子足以描述手写数学符号。**
- 文献支持：PaleoSketch 表明少数原语可以覆盖其草图数据集中的单笔画形状。
- 文献缺口：PaleoSketch 的形状集合里有 curve、helix、spiral、complex 等兜底类别，
  说明“少量简单原语”并不总是够用；且它不处理手写数学符号，也没有把分类结果接到符号识别上。
- 证伪判据：在给定复杂度预算下，原语拟合的残差是否系统性地丢失了区分符号所需的信息
  （例如某些符号对在原语表示下不可区分）；符号识别错误中有多大比例可归因于原语层。

**H2：规范化/等价合并能缩小候选空间而不损害语义。**
- 文献支持：egg 表明 e-graph 能紧凑表示等价项；DreamCoder 表明重构到共享结构有利于抽象。
- 文献缺口：这些结果针对精确的语法等式。GeoNeSy 的几何等价部分只在数值容差内成立，
  “合并不改变语义”对近似等价**不自动成立**；候选空间实际缩小多少也没有先验结论。
- 证伪判据：开/关规范化时的候选数量与识别结果对比；精确重写前后语义（曲线求值）是否在容差内一致；
  是否出现把不同符号错误合并的情况。

**H3：精确逆/集合值逆（原像）传播可以取代大部分端到端反向传播。**
- 文献支持：DTP 与 Meulemans et al. 表明在神经网络上传目标是可行的，并给出与 Gauss-Newton 的联系。
- 文献缺口：两篇的理论都要求小步长，收敛结论限于线性网络；它们处理的是学出来的单值近似逆，
  而不是解析的集合值原像，也不涉及离散结构。DTP 论文自己的实验中，TP 在若干设定下略逊于反向传播。
  因此“能取代大部分反向传播”是**本项目的推测**，没有文献依据。
- 证伪判据：同一模块上，逆传播学习与局部自动求导学习的结果对比；集合值原像的大小是否可控；
  伪逆不可复合的反例在实际管线中出现的频率与影响。

**H4：MDL 概念发明能找到有助于识别的可复用子笔画概念。**
- 文献支持：DreamCoder 表明压缩驱动的库学习能在程序域中发现可复用抽象，并提升后续求解。
- 文献缺口：DreamCoder 的任务是干净的程序归纳；手写墨迹拟合出的原语序列带噪声，
  频繁子结构可能只是拟合伪影。“可压缩”不等于“对识别有用”，后者文献没有保证。
- 证伪判据：发明的概念在留出数据上的复用率；加入概念前后的描述长度与识别率；
  概念是否对应可解释的几何结构（如钩、环、交叉）而非偶然片段。

**H5：显式几何系统具有组合泛化能力。**
- 文献支持：ZeroC 在合成网格数据上展示了由部件和关系零样本组合出新概念；
  文法方法本身在结构上是组合的。
- 文献缺口：ZeroC 的证据来自作者自建的简单数据集，不是真实手写；
  Julca-Aguilar et al. 的结果显示，即使候选集包含正确解释，文法解析的最终选择仍可能大幅落后
  （CROHME-2014 上 78.40% 对 33.98%）。组合结构并不自动带来组合泛化的识别性能。
- 证伪判据：在“符号见过、结构组合没见过”的划分上评测；按表达式深度/长度分层的识别率是否急剧下降；
  未知原语类型能否不改算子直接参与组合（机制层面的测试，不等于识别层面的泛化）。

### 11.3 需要特别避免的过度引用

- 不能用 egg 的加速比或 DreamCoder 的求解率来暗示 GeoNeSy 的性能。
- 不能把 DTP / Meulemans 的定理当作 GeoNeSy 学习过程收敛的证明：GeoNeSy 的算子不满足其条件
  （非线性、含离散选择、集合值逆）。
- 不能把 CROHME 2023 参赛系统的识别率当作 GeoNeSy 的预期水平。已访问的最接近的非端到端文法系统
  （Julca-Aguilar et al.，其打分仍使用神经网络）在 CROHME-2014 上为 33.98%，
  这提示无神经网络的 v0.1 的识别率很可能明显低于竞赛系统；实际数值必须以本项目自己的实验为准。
- 第 2 篇（Simistira et al.）未能访问原文，任何引用其具体数字或方法细节之处都必须注明为二手信息。

## 12. 来源列表

- PaleoSketch 摘要：OpenAlex 元数据（DOI 10.1145/1378773.1378775）
- Paulson et al., *What!?! No Rubine Features?*：https://psi.engr.tamu.edu/wp-content/uploads/2018/01/paulson2008no.pdf
- Simistira et al. 书目信息：Crossref / OpenAlex（DOI 10.1016/j.patrec.2014.11.015）
- Hu & Zanibbi, MST-Based Visual Parsing（二手来源）：https://www.cs.rit.edu/~rlaz/files/icfhr2016_mst_final.pdf
- https://arxiv.org/abs/1709.06389
- https://arxiv.org/abs/2206.15049
- https://arxiv.org/abs/2006.08381
- https://arxiv.org/abs/1412.7525
- https://arxiv.org/abs/2006.14331
- https://arxiv.org/abs/2004.03082
- https://people.csail.mit.edu/tzumao/diffvg/
- https://hal.science/hal-04264727 （CROHME 2023 报告）
- https://zenodo.org/records/8428035 （CROHME 2023 数据集）


---

## 附：与 v0.1 实际实现的对照勘误（由实现者在代码完成后补充）

上文各节的“GeoNeSy 实际借鉴的机制”是在实现之前依据设计说明写的。以下几处与最终代码**不一致**，以此处为准：

| 上文说法 | v0.1 实际情况 |
|---|---|
| 符号得分 = 原语匹配项 + 谓词残差项的“符号模板” | 没有逐符号模板。符号分类器是 110 维具名几何特征上的类条件高斯混合（共享协方差，线性判别）；谓词残差只进入布局关系模型 |
| “2D chart/beam 解析器自底向上合并” | 解析器是**自顶向下**、以支配者为头的记忆化图表（Top-K），没有 beam |
| 关系谓词按 ascender/descender 做基线归一化 | 没有显式基线模型；用“父/子符号类型”回退层级的高斯代替 |
| 学习把目标沿识别管线向回传 | 识别器参数全部由闭式 ML/计数/坐标搜索得到；逆算子与目标传播在 `learning/` 中实现并在实验 E（真实笔画上的原型学习）与单元测试中验证，尚未用于训练识别器 |
| 概念挖掘在规范化后的曲线表达式上进行 | 在**定性化**的笔画程序上进行（见 concept_learning.md §2） |
| 离线扩展基于可微渲染 | 未实现可微渲染；`offline/trace.py` 是细化 + 骨架追踪的最小探针 |
| beam 宽度与候选得分阈值 | 对应物是切分/解析的 Top-K、角色翻转裕度与图表扩展预算 |
