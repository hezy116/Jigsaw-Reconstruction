# M5 · Learned seam compatibility（HGB）+ best-buddy

- **思路**：手工边界对特征（L1/SSD、跨缝梯度、颜色/纹理统计、MGC 及置信度比值等，18 维）→ HistGradientBoosting 二分类（真相邻 vs 非相邻）。按 `object_id` 分组 5-fold，所有报告数字为 **out-of-fold**。
- **参数**：HGB max_iter=200、lr=0.05、max_leaf_nodes=31、l2=1.0；负样本 4×正样本；learned-only（α=0）后接 best-buddy。
- **训练量**：18 张训练图约 4.6k 正样本；特征提取 21 s，5-fold 训练约 15 s（CPU）。

## Pair ranking（OOF，全部真相邻对）

| model | top-1 h | top-1 v | MRR h | MRR v |
|---|---|---|---|---|
| MGC | 0.9906 | 0.9965 | 0.9931 | 0.9976 |
| learned | 0.9913 | 0.9976 | 0.9935 | 0.9980 |

## 最终重建（learned-only + best-buddy，OOF）

| size | placement | neighbor h/v | exact |
|---|---|---|---|
| 4x5 | 1.000 | 1.000 / 1.000 | 23/23 |
| 6x8 | 1.000 | 1.000 / 1.000 | 23/23 |
| 8x10 | 1.000 | 1.000 / 1.000 | 23/23 |

**总计：69/69 exact。** 用 4 个不同的分组 fold seed 复跑，learned-only 均为 69/69。

## 融合消融

`C = α·rank(MGC) + (1-α)·rank(learned)`，α=0 为 learned-only，α=1 为 MGC：

| α | 4x5 exact | 6x8 exact | 8x10 exact |
|---|---|---|---|
| 0.00 | 23 | 23 | 23 |
| 0.25 | 22 | 23 | 23 |
| 0.50 | 14 | 16 | 18 |
| 0.75 | 11 | 9 | 9 |
| 1.00 | 8 | 12 | 12 |

## 观察

- 学习型只把 pair top-1 提高了约 0.1 个百分点，但**把 69/69 全部解对**：关键不是平均排序，而是**抑制了少数极低代价的假边界边**，这正是 MGC 全局装配的失败源。
- 与 MGC 融合反而下降：rank 融合稀释了 learned 的置信度；learned-only 最优。这是一个有价值的“强 baseline 之间不应盲目融合”的发现。
- 注意：这是 OOF 结果；`cli train` 用全部 23 张图训练出的模型只用于部署，报告数字必须用 OOF。
- 仍然没有使用 reference / ground truth 作为求解输入；标签只在训练阶段使用，且测试原图不参与训练。
