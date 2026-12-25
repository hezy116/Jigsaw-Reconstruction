# 拼图项目：数据集、方法与结果总览

> 这份文档统一了方法名称和测试集名称，避免不同表格之间对不上。
> 代码命令默认在 `code/` 下执行。

## 1. 测试集（suite）是什么

| 测试集 | 来源 | 规模 | 说明 |
|---|---|---|---|
| **原 69 题** | 23 张 Met CC0 原图 | 23 图 × (4×5, 6×8, 8×10) = **69 题** | 课程原始 benchmark |
| **扩充 24 题** | 8 张 Cleveland CC0 原图 | 8 图 × 3 尺寸 = **24 题** | 外部跨机构/跨媒介测试 |
| **corruptions / clean** | 8 张（4 Met + 4 Cleveland） | 8×3 = **24 题** | 下采样到 1024，无其他退化 |
| **corruptions / mild** | 同上 | 24 题 | JPEG Q70 + 噪声 σ=5 |
| **corruptions / medium** | 同上 | 24 题 | JPEG Q40 + blur 0.6 + 噪声 10 + 光照 ±12% + 色偏 |
| **corruptions / severe** | 同上 | 24 题 | JPEG Q20 + blur 1.0 + 噪声 18 + 光照 ±28% + 色偏 + 每块边缘侵蚀 2px |
| **corruptions / low_contrast** | 同上 | 24 题 | 对比度 30% + blur 0.4 + 噪声 2 |
| **large** | 6 张（3 Met + 3 Cleveland） | 6 × (6×14, 10×12, 12×16) = **18 题** | 84 / 120 / 192 块大网格 + 非方形 |
| **repeated** | 6 张（3 Met + 3 Cleveland） | 6×3 = **18 题** | 合成 2×2 重复纹理 + 微增益/噪声，近重复碎片 |

- 生成：`python experiments/build_stress_datasets.py`（输出 `data/stress/`，已 gitignore，可重建）。
- 所有来源为 CC0，派生图像来源/许可记录在各 `sources.json`。

## 2. 方法名称（固定编号）

| 编号 | 名称 | 一句话思路 | 在哪些测试集上跑过 |
|---|---|---|---|
| **M1** | L1/SSD + BB | 直接比较相邻像素差 + best-buddy 装配 | 全部 |
| **M2** | MGC + BB | 跨缝梯度连续性（MGC）+ 互惠最优边装配 | 全部 |
| **M3** | MGC pointer | 网格约束下传播最优右/下指针，全 seed 枚举 | 原 69、扩充 24 |
| **M4** | MGC portfolio | M3 优先；失败时按指针违例数在 BB/beam 间回退 | 全部 |
| **M5** | LP + rounding | 位置松弛 LP + Hungarian 取整 + 局部搜索 | 原 69、扩充 24 |
| **M6** | Learned-HGB | 18 维边界特征 + HistGradientBoosting；learned 分数接 BB | 全部 |
| **M7** | Learned-HGB-Aug | M6 用 clean + 4 档退化增强重新训练 | 压力集 |
| **M8** | Learned-HGB-Aug + Ensemble | M7 在 raw / blur / bilateral 三个视角上秩平均 | 压力集 |
| **M9** | M8 + Portfolio 搜索 | M8 的兼容代价上再接 M4 的 pointer/beam 搜索 | 仅 severe |

> 为什么有的表只有 4 个方法？压力集 pilot 只跑了 M1、M2、M4、M6；M3 的检索逻辑已包含在 M4 的回退中，M5 已知在较大网格上取整塌缩，因此没有在压力集上重复跑。下表用 `—` 表示“未测”。

## 3. 总结果表（exact solves / 题数）

| 方法 | 原 69 | 扩充 24 | clean 24 | mild 24 | medium 24 | severe 24 | low_contrast 24 | large 18 | repeated 18 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M1 L1/SSD + BB | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| M2 MGC + BB | 39 | 24 | 15 | 6 | 5 | 1 | 4 | 7 | 0 |
| M3 MGC pointer | 58 | 23 | — | — | — | — | — | — | — |
| M4 MGC portfolio | 65 | 24 | 22 | 15 | 13 | 4 | 13 | 11 | 0 |
| M5 LP + rounding | 27 | 12 | — | — | — | — | — | — | — |
| M6 Learned-HGB | **69** (OOF) | **24** (external) | 24 | 20 | 17 | 3 | 22 | 17 | 1 |
| M7 Learned-HGB-Aug | — | — | 24 | 23 | 23 | 9 | 23 | **18** | 0 |
| M8 Learned-HGB-Aug + Ensemble | — | — | **24** | **24** | **24** | **11** | **24** | **18** | 0 |
| M9 M8 + Portfolio 搜索 | — | — | — | — | — | **12** | — | — | — |

### 怎么读这张表

- 原 69 与扩充 24 上，M6 Learned-HGB 已经很强（OOF 69/69、external 24/24）。
- 压力集上，M6 在 mild/medium/low_contrast 下降，severe 只有 3/24，repeated 只有 1/18；
  M4 MGC portfolio 更差（severe 4/24、repeated 0/18）。
- 改进后 M8 把 mild/medium/low_contrast/large 拉回满分；severe 从 3→11，M9 再加 1 题到 12/24。
- **repeated 仍 0/18**：近重复碎片导致局部兼容性天然多解，是当前方法的硬失败。

### 指标回顾

- **placement accuracy**：正确绝对 `(row, col)` 的碎片比例。
- **neighbor accuracy (h/v)**：真值相邻对在预测中仍以相同相对方向相邻的比例；水平/垂直分开。
- **exact solve**：整题所有碎片都放对才算 1，全或无；因此 neighbor 很高也可能 exact=0（例如整幅循环移一列）。
- **runtime**：单题求解耗时。

红/绿线（如果画诊断图时使用）：绿线表示预测中这条邻接在真值中也是同方向真相邻；红线表示邻接被打断。新失败图按需求**不画红绿线**，只展示预测拼合结果本身。

## 4. 现有方法的局限

1. **只有局部兼容性**：M1/M2/M6 只看边界局部；容易在平坦/暗部/重复区域出现多解，少数假边会让整幅循环错位。
2. **全局搜索仍弱**：M4/M9 依赖指针/BB/beam 启发式；repeated 仍 0/18；severe 8×10 仍 0/8。
3. **退化敏感**：severe 的 JPEG/噪声/模糊/光照/侵蚀联合破坏梯度；简单图像预处理收益有限（MGC severe 仅 4→6/24）。
4. **学习模型小**：M6/M7 是表格 HGB + 手工 18 维特征，训练图只有 23 张；跨退化、跨域会掉点。
5. **LP/MILP 不扩展**：M5 取整塌缩（原 27/69，扩充 12/24）；exact MILP 20 块也超时。
6. **无全局语义**：模型不理解“这是人脸/建筑/文字”，无法利用语义消歧。

## 5. 改进思路（已做 + 下一步）

**已做（M7/M8/M9）**

1. **退化增强训练（M7）**：训练对象排除全部 8 张压力测试图（19 Met + 4 Cleveland），每题生成 clean + mild/medium/severe/low_contrast 五版，severe 同步侵蚀 2px；HGB 重新训练。
2. **多视角 rank 集成（M8）**：raw + blur(0.8) + bilateral(5/35/35) 三个视角预测分数做 rank 平均，再 best-buddy 装配。
3. **搜索回退（M9）**：集成代价上接 portfolio 搜索；severe 11→12/24。

**下一步（预期大幅提升）**

1. **更强全局推断**：loop/2×2 一致性 + 更大 beam/多起点 + ILP/QAP（小规模精确，大网格 LP/局部搜索）；专门解决 repeated 与循环移位。
2. **退化鲁棒表示**：更多合成退化、hard-negative mining；用 DINOv2/CLIP/ConvNeXt 等预训练视觉特征替代 18 维手工特征；更多开放授权图像做自监督预训练。
3. **重复纹理专项**：周期/自相似检测、复制-粘贴检测、重复纹理合成增强、全局一致性验证。
4. **多模态大模型（VLM/LLM）验证器**：传统算法先生成 top-K 候选拼合图，VLM（GPT-4o/Claude/Gemini/Qwen-VL/LLaVA 等）只对低置信/重复区域候选做语义重排或二选一；成本高、有幻觉风险，适合小候选集并需校准。
5. **扩散生成先验**：用扩散修复/补全给接缝打分（Positional Diffusion 等上限参考，需要 GPU/大数据）。
6. **不确定性/级联**：conformal 阈值拒识；退化等级估计后再选预处理/模型，形成“快速局部打分 → 全局搜索 → 低置信 VLM 复核”的级联。

## 6. 失败案例查看（按方法分类、干净预测图）

新失败图在 `results/stress_failures/<suite>/<method>/`：

- `<method>/sheet.jpg`：每行一个失败题，左 Reference（干净），右 Failed prediction（干净拼合图，**无红绿边线**）。
- `<method>/<puzzle_id>_pred.jpg`：单张干净预测图（无叠加）。
- `<method>/README.md`：题目列表与 placement / neighbor 数据。

已生成：

| suite | methods |
|---|---|
| severe | `mgc_bb`, `mgc_portfolio`, `learned`, `robust_ensemble_portfolio` |
| repeated | `mgc_bb`, `mgc_portfolio`, `learned` |
| large | `mgc_bb`, `mgc_portfolio`, `learned` |

重新生成：

```bash
python experiments/make_failure_sheets.py
```

## 7. 复现命令

```bash
cd code
python experiments/build_stress_datasets.py
python experiments/make_complex_splits.py
python experiments/train_robust_learned.py
python experiments/run_robust_ensemble.py
python experiments/run_robust_ensemble.py --suites corruptions/severe \
  --search portfolio --tag ensemble_portfolio_severe
python experiments/make_failure_sheets.py
python -m pytest jigsaw/tests -q
```

> Git：`jigsaw-project/` 已 git 管理；大体积数据（`data/stress/`、`data/open-license/raw|generated/`）在 `.gitignore` 中，可由上述脚本重建。
