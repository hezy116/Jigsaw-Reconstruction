# 图像分类与难度分析

数据：原 23 张 Met 图 + 新 8 张 Cleveland CC0 图（来源/许可见 `../../data/open-license/README.md`）。

分类用于**分析**，不作为 solver 输入。三个轴：

- **语义场景**：portrait/figure、narrative/crowd、landscape/nature、architecture/interior、still_life、other。
- **媒介**：painting、print、drawing、photograph。
- **计算难度 regime**（自动，按参考图 edge density）：flat/dark (<0.20)、medium (0.20–0.33)、detail-rich (≥0.33)。

> 标签由一人粗标；样本小（原 23 图 + 新 8 图），结论应视为假设而非因果。

## 数据组成

| dataset | scene | n_images |
|---|---|---|
| extra | landscape/nature | 3 |
| extra | narrative/crowd | 2 |
| extra | other | 1 |
| extra | portrait/figure | 2 |
| original | architecture/interior | 2 |
| original | landscape/nature | 2 |
| original | narrative/crowd | 7 |
| original | portrait/figure | 9 |
| original | still_life | 3 |

| dataset | medium | n_images |
|---|---|---|
| extra | drawing | 2 |
| extra | painting | 2 |
| extra | photograph | 2 |
| extra | print | 2 |
| original | painting | 23 |

## 按计算难度 regime

| dataset | method | regime | n | exact | exact_rate | placement |
|---|---|---|---|---|---|---|
| extra | learned | detail-rich | 15 | 15 | 1.0000 | 1.0000 |
| extra | learned | flat/dark | 9 | 9 | 1.0000 | 1.0000 |
| extra | lp | detail-rich | 15 | 6 | 0.4000 | 0.5233 |
| extra | lp | flat/dark | 9 | 6 | 0.6667 | 0.7630 |
| extra | mgc_portfolio | detail-rich | 15 | 15 | 1.0000 | 1.0000 |
| extra | mgc_portfolio | flat/dark | 9 | 9 | 1.0000 | 1.0000 |
| original | learned | detail-rich | 27 | 27 | 1.0000 | 1.0000 |
| original | learned | flat/dark | 27 | 27 | 1.0000 | 1.0000 |
| original | learned | medium | 15 | 15 | 1.0000 | 1.0000 |
| original | lp | detail-rich | 27 | 8 | 0.2963 | 0.4600 |
| original | lp | flat/dark | 27 | 13 | 0.4815 | 0.5957 |
| original | lp | medium | 15 | 6 | 0.4000 | 0.5617 |
| original | mgc_portfolio | detail-rich | 27 | 27 | 1.0000 | 1.0000 |
| original | mgc_portfolio | flat/dark | 27 | 25 | 0.9259 | 0.9259 |
| original | mgc_portfolio | medium | 15 | 13 | 0.8667 | 0.8667 |

## 按语义场景

| dataset | method | scene | n | exact | exact_rate | placement |
|---|---|---|---|---|---|---|
| extra | lp | landscape/nature | 9 | 5 | 0.5556 | 0.6870 |
| extra | lp | narrative/crowd | 6 | 4 | 0.6667 | 0.6819 |
| extra | lp | other | 3 | 0 | 0.0000 | 0.1806 |
| extra | lp | portrait/figure | 6 | 3 | 0.5000 | 0.6500 |
| extra | mgc_portfolio | landscape/nature | 9 | 9 | 1.0000 | 1.0000 |
| extra | mgc_portfolio | narrative/crowd | 6 | 6 | 1.0000 | 1.0000 |
| extra | mgc_portfolio | other | 3 | 3 | 1.0000 | 1.0000 |
| extra | mgc_portfolio | portrait/figure | 6 | 6 | 1.0000 | 1.0000 |
| original | lp | architecture/interior | 6 | 2 | 0.3333 | 0.5715 |
| original | lp | landscape/nature | 6 | 2 | 0.3333 | 0.4111 |
| original | lp | narrative/crowd | 21 | 7 | 0.3333 | 0.5014 |
| original | lp | portrait/figure | 27 | 12 | 0.4444 | 0.5673 |
| original | lp | still_life | 9 | 4 | 0.4444 | 0.5764 |
| original | mgc_portfolio | architecture/interior | 6 | 5 | 0.8333 | 0.8333 |
| original | mgc_portfolio | landscape/nature | 6 | 6 | 1.0000 | 1.0000 |
| original | mgc_portfolio | narrative/crowd | 21 | 19 | 0.9048 | 0.9048 |
| original | mgc_portfolio | portrait/figure | 27 | 26 | 0.9630 | 0.9630 |
| original | mgc_portfolio | still_life | 9 | 9 | 1.0000 | 1.0000 |

## 按媒介

| dataset | method | medium | n | exact | exact_rate | placement |
|---|---|---|---|---|---|---|
| extra | lp | drawing | 6 | 3 | 0.5000 | 0.6437 |
| extra | lp | painting | 6 | 5 | 0.8333 | 0.8688 |
| extra | lp | photograph | 6 | 3 | 0.5000 | 0.6618 |
| extra | lp | print | 6 | 1 | 0.1667 | 0.2785 |
| extra | mgc_portfolio | drawing | 6 | 6 | 1.0000 | 1.0000 |
| extra | mgc_portfolio | painting | 6 | 6 | 1.0000 | 1.0000 |
| extra | mgc_portfolio | photograph | 6 | 6 | 1.0000 | 1.0000 |
| extra | mgc_portfolio | print | 6 | 6 | 1.0000 | 1.0000 |
| original | lp | painting | 69 | 27 | 0.3913 | 0.5352 |
| original | mgc_portfolio | painting | 69 | 65 | 0.9420 | 0.9420 |

## 相关性（图像级，Spearman）

| dataset | method | n_images | rho_edge_exact | p_edge_exact | rho_flat_exact | p_flat_exact | rho_edge_placement | p_edge_placement | rho_flat_placement | p_flat_placement |
|---|---|---|---|---|---|---|---|---|---|---|
| extra | lp | 8 | -0.4005 | 0.3255 | 0.4756 | 0.2336 | -0.3333 | 0.4198 | 0.5238 | 0.1827 |
| original | lp | 23 | -0.3517 | 0.0998 | 0.2330 | 0.2847 | -0.2895 | 0.1802 | 0.2243 | 0.3035 |
| original | mgc_portfolio | 23 | 0.2594 | 0.2320 | -0.3977 | 0.0602 | 0.2594 | 0.2320 | -0.3977 | 0.0602 |

## MGC portfolio 失败题

| dataset | object_id | size | scene | medium | edge | flat | placement_acc | neighbor_h_acc | neighbor_v_acc |
|---|---|---|---|---|---|---|---|---|---|
| original | 435617 | 8x10 | narrative/crowd | painting | 0.3070 | 0.2860 | 0.0000 | 0.8060 | 0.9430 |
| original | 436879 | 8x10 | narrative/crowd | painting | 0.2570 | 0.2990 | 0.0000 | 0.5970 | 0.6140 |
| original | 437189 | 6x8 | architecture/interior | painting | 0.1760 | 0.3170 | 0.0000 | 0.8570 | 0.9750 |
| original | 437273 | 8x10 | portrait/figure | painting | 0.1850 | 0.3620 | 0.0000 | 0.8060 | 0.9430 |

## LP 失败分布

| dataset | size | regime | n_failed |
|---|---|---|---|
| extra | 4x5 | detail-rich | 1 |
| extra | 6x8 | detail-rich | 4 |
| extra | 6x8 | flat/dark | 1 |
| extra | 8x10 | detail-rich | 4 |
| extra | 8x10 | flat/dark | 2 |
| original | 4x5 | detail-rich | 2 |
| original | 4x5 | flat/dark | 1 |
| original | 6x8 | detail-rich | 8 |
| original | 6x8 | flat/dark | 5 |
| original | 6x8 | medium | 4 |
| original | 8x10 | detail-rich | 9 |
| original | 8x10 | flat/dark | 8 |
| original | 8x10 | medium | 5 |

## 观察

1. **计算 regime 比语义场景更能解释 MGC 的失败**：原 69 题中 4 个失败全部是 medium/flat-dark；detail-rich 27/27 exact。
2. 新 Cleveland 集上 MGC portfolio 与 learned 均 24/24 exact；这批图像边缘更强、尺寸更大，属于“更容易”的分布。
3. LP 的失败主要是**尺寸/取整问题**，不是内容：6×8/8×10 的 exact 明显低于 4×5，即使 detail-rich 也会塌缩。
4. learned 在原数据 OOF 与新数据 external 都是 100% exact；它修的是 MGC 在 flat/重复边上的长尾假边，而不是平均 pair 精度。
5. 失败原因可归为四类：平坦/重复区域假边（MGC）、整体循环列错位（MGC）、LP 连续坐标取整塌缩、L1 原始像素差本身无效；语义场景不是单一决定因素。
6. **成功案例**：MGC/learned 在 detail-rich regime 和整个 extra 集上全部 exact；这些图的接缝在颜色/梯度上更独特，best-buddy 的互惠边足以锁住整个网格。
7. **语义场景的解释力有限**：原数据 MGC 在 architecture 5/6、still-life 9/9、narrative 19/21，4 个失败跨 3 个场景；相比之下 regime、方法、尺寸更能解释结果。
8. **媒介差异**：extra 上 LP 在 print/line-art 只有 1/6 exact（painting 5/6），MGC 在四类媒介都是 6/6；线稿/版画可能让 LP 的连续位置与取整更不稳定（n 小，谨慎解读）。
9. 这些分类适合用于报告中的失败分层和错误类型统计，但样本只有 31 张源图；不要把它当作因果结论。
