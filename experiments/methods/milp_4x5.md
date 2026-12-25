# M4b · Exact QAP MILP for 4×5（最优性参照）

- **思路**：`x[i,s]` 表示碎片 i 放在槽位 s；对每个相邻槽位对 `(p,q)` 和有序碎片对 `(i,j)` 建 `y[i,j,p,q]`，用 `y = x_i,p * x_j,q` 的三条线性化约束，最小化相邻 MGC 代价。
- **规模**：20 块时约 400 个二值 x + 11,780 个连续 y；约 35,380 条约束。
- **参数**：`scipy.optimize.milp`（HiGHS）；time_limit=10 s；mip_rel_gap=0。

## 结果（3 题 pilot）

| puzzle | status | gap | placement | neighbor h/v |
|---|---|---|---|---|
| 435617_4x5 | time limit | 1.0 | 0.00 | 0.000 / 0.067 |
| 436525_4x5 | time limit | 1.0 | 0.10 | 0.000 / 0.000 |
| 437328_4x5 | time limit | 1.0 | 0.00 | 0.063 / 0.067 |

## 观察

- 即使 20 块，完整 QAP MILP 在 10 s 内也无法给出可用解；之前 20 s 版本同样超时。
- 目标值是代理代价，不是真值；即使求出最优，也不保证正确重建。
- 结论：exact MILP 不作为主线；报告中用它说明“全局精确优化的计算代价”，并保留 LP/pointer 作为实际对照。
- 改进方向：候选剪枝（每方向 top-K）+ 时间上限 + 用 pointer 解做上界；本次未展开。
