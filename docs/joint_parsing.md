# 联合推断（Stage IV）

## 能量

对解释 `(T, Z)`（`T` = 支持集划分，`Z` = 标签 + 布局树）：

```
E(T,Z) = Σ_S [ E_symbol(S) + E_pair(S) + E_time(S) + E_complexity(S) ]     ← 切分层
       + E_unexplained                                                      ← 未解释笔画
       + w_cls · Σ E_label(S, z_S)                                          ← 符号层
       + w_rel · Σ E_relation(head, child, role)                            ← 结构层
       + w_rec · Σ E_reconstruction(S, z_S)                                 ← 可选：模板约束重建
```

七个命名项都逐条记录在 `Recognition.stats["energy"]` 与候选的 `terms` 中（`system.SystemV2.score_candidates`）。
`(T*, Z*) = argmin E`。

## 候选记录

`score_candidates` 返回的候选池对应规格里的 Candidate 记录：
`source_support`（笔画下标元组）、`symbol_hypotheses`（top-k 标签及对数后验）、`geometric_score`（`log_sym`、`terms`）、
`relation_score` 与 `child_references`（解析后的 `ParseNode`）、`provenance`（生成器统计 + 搜索回溯）。
`concept_type` 在 v0.2 里只有 "symbol"；`canonical_geometry_id` 由 `canonical_key`（规范化 symLG 集合）承担。

## 三种方法

| | 做法 | 系统 |
|---|---|---|
| A | 单一切分 + 每个符号 top-k 标签 | `top_k = 1` |
| B | K-best 切分，各自解析，取总能量最小 | `top_k = 3`（v0.1 已经如此）、10、30 |
| C | 在候选支持图上联合解析 —— **MVP**：结构感知的局部搜索 | `forced_moves = M` |

方法 C 的 MVP（`_forced_moves`）：取当前解没有使用的、切分得分最高的 M 个候选，逐个**强制进入覆盖**，
围绕它重新求最优覆盖并重新解析；只要**总能量**（含布局项）下降就接受，最多两轮。每次尝试/接受都记录在
`stats["forced_moves"]`。它不是完整的超图联合解析（那需要把候选图直接交给 chart parser），
而是"用高层能量回头修改底层切分"的最小实现；局限见 `v02_findings.md`。

## 潜变量边缘化

多个推导（不同切分、不同标签替代、不同解析）可能得到**同一个**规范结果。`marginal_T > 0` 时：

1. 用 `derivation_key`（支持集-标签对的集合 + 树签名）对推导去重 —— 同一推导被搜到多次不重复计数；
2. 按 `canonical_key`（规范化 symLG 集合）分成等价类；
3. 类得分 = `T · logsumexp(score / T)`，取最大类，再取类内最优推导输出。

`T → 0` 退化为 max（`tests/test_joint_parsing.py`）。这只在有限的 K-best 候选表上做，不是对整个假设空间的边缘化。
