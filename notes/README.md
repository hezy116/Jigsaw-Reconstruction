# CS182 Project #2 自动拼图重建 · 调研笔记

> CS182 Introduction to Machine Learning · Fall 2026
> 课程项目题目 #2：**Automatic Jigsaw Reconstruction**

## 30 秒结论

1. **题目范围比通用拼图窄得多。** 课程明确给定：方形碎片、**保持原始朝向**、**网格尺寸已知**、打乱顺序。因此只需解 **Type-1 排列问题**（N!），不涉及旋转、不规则碎片、缺口侵蚀、3D 或碎纸。
2. **交付物**：可复现的**拼图生成器 + 求解器**；报告 **placement accuracy、neighbor accuracy、exact solves、runtime**；三种尺寸各给代表性重建结果。报告正文 ≤5 页，展示在第 16 周，报告截止 **2027-01-10**。
3. **评分重心不是刷分**：性能只占 15%，方法说明与不同算法/设置的探索占 35%，发现占 20%。因此主线应是「多方法对比 + 失败分析」，而不是只堆一个深度模型。
4. **推荐主线**：`MGC 兼容性 + best-buddy 贪心装配` → 环路一致性修正 → 用 `LP / GA` 做全局优化对比 → 用小型 Siamese 学习型兼容性做进阶 → 深度模型（Positional Diffusion 等）只作为上限参考。
5. **最值得写的发现**：空白天空/重复纹理上局部匹配大量平局；全局约束（LP/环路）能救回一部分；图像细节越丰富，贪心越接近最优；网格越大，exact solve 断崖式下降。

## 实现状态（2026-12-09）

代码与结果已落地在 `../code` 和 `../results`。当前最佳结果：

- MGC portfolio：65/69 exact（4×5 23/23，6×8 22/23，8×10 20/23）。
- 学习型 HGB（按原图 5-fold OOF）：**69/69 exact**，4 个 fold seed 复跑一致。
- 4 个 MGC 失败均为 medium/flat-dark 图，placement=0 但 neighbor 很高，诊断上是循环列错位。
- 详细数字：`../results/summary.md`；每方法一页：`../experiments/methods/`。
- 已按课程要求用 **8 张 Cleveland CC0 图像**扩充 24 题（来源/许可见 `../data/open-license/sources.json`），结果见 `../results/extra/README.md`；图像分类与难度分析见 `../results/image_taxonomy.md`。

## 数据概况

- 起始数据：**23 张源图像、69 个拼图**（69 = 23 × 3）、每块正确位置。
- 三种尺寸：**4×5（20 块）、6×8（48 块）、8×10（80 块）**；数据在 `../../project-data/02-jigsaw/generated`。
- 碎片为独立 PNG，按 ground truth 拼回与 reference 逐像素一致；碎片为矩形（不是正方形）。
- 鼓励用自己拍摄或开放授权图片扩充数据；生成器 `jigsaw.generator` 已实现并保留原始坐标/seed。

## 文件索引

| 文件 | 内容 |
|---|---|
| [01-课程项目要求.md](01-课程项目要求.md) | 原始任务、输入输出、四个指标定义、评分标准、时间线与交付清单 |
| [02-开源方法与评估调研.md](02-开源方法与评估调研.md) | 方法分类、算法流程、开源实现、Type-1 基准结果与解读 |
| [03-实施方案与实验计划.md](03-实施方案与实验计划.md) | 三套候选方案、模块设计、E0–E6 实验矩阵、四周计划、报告图表与风险 |
| [../results/summary.md](../results/summary.md) | 实测结果、learned OOF、非 exact 题列表 |
| [../experiments/methods/](../experiments/methods/) | 每个方法一页：思路/参数/结果/观察 |

## 一句话建议

先用 1 天把**数据格式 + 生成器 + 评测脚本**跑通，再用 MGC + best-buddy 建立强基线；之后所有实验都围绕“局部兼容性 vs 全局约束”和“图像内容类型”两条主线展开。

> 注：`C:\Users\T14\Desktop\CS172\Project2-自动拼图重建-调研.md` 是早前按“通用拼图（含旋转/不规则/碎纸）”做的宽口径调研，与本课程题目不完全一致；本目录下的三份笔记以课程讲义为准。
