# 视觉图集：问题、正确样例、失败样例

生成命令（在 `code/` 下）：`python experiments/make_gallery.py`

## 1. 模型面对的问题

![problem](problem_overview.png)

- 左：参考图 + 网格。右：solver 实际拿到的输入——**打乱文件名的等大碎片**。
- 文件名按 shuffle 顺序命名，不含位置；solver 只知道碎片图像和 `(R,C)`，不知道 reference、row/col。
- 碎片是**矩形**（例如 144×240），不是正方形；同一题内等大。

## 2. 内容难度

![content](content_strata.png)

- detail-rich：边缘密集，接缝通常唯一。
- medium：有画框/建筑结构，局部有重复边。
- flat/dark：大面积暗部或平滑区域，很多接缝近似平局。

## 3. 正确重建（每种尺寸一题）

![success](success_examples.png)

- 4×5：436525_4x5；6×8：435617_6x8；8×10：435688_8x10。
- 均为 MGC portfolio，placement=1.00，neighbor=1.00/1.00，exact=1。
- 左参考、右重建；肉眼看不出差别。

## 4. 失败样例（MGC portfolio 的 4 个失败）

![failure](failure_examples.png)

四列：

1. Reference（真值布局）
2. MGC portfolio 预测（带网格）
3. **邻接边诊断**：绿线 = 预测中仍是真值相邻对；红线 = 被破坏的邻接
4. Learned OOF 预测（同一题，exact=1）

### 关键数字

| puzzle | 内容 | edge | flat | placement | neighbor h/v | learned |
|---|---|---|---|---|---|---|
| 437189_6x8 | flat/dark | 0.176 | 0.317 | 0.00 | 0.86 / 0.98 | exact |
| 435617_8x10 | medium | 0.307 | 0.286 | 0.00 | 0.81 / 0.94 | exact |
| 436879_8x10 | medium | 0.257 | 0.299 | 0.00 | 0.60 / 0.61 | exact |
| 437273_8x10 | flat/dark | 0.185 | 0.362 | 0.00 | 0.81 / 0.94 | exact |

### 怎么读

- 前三行的绿线占绝大多数，红线集中在一条竖向接缝：**相对结构基本正确，但整体发生循环列错位**，所以 placement=0、neighbor 却很高。
- 436879 的红线更多（neighbor 约 0.6），说明除了整体移位还有局部错块；learned 仍然修回 exact。
- 这 4 题全部是 medium / flat-dark，没有 detail-rich；与 `content_and_failures.md` 的结论一致。

## 5. 场景分类示例

![scenes](scene_types.png)

- 用于难度分析，不作为 solver 输入；完整分类/统计见 `../image_taxonomy.md`。
- 另见 `../extra/representative_reconstructions.png`：Cleveland CC0 扩展集上的三种尺寸代表重建。

## 注意

- Learned 列是 **grouped OOF**：模型在 18 张原图上训练，在未见的 5 张原图上测试；不是用全部 23 张图训练的部署模型。
- exact=1 表示整题所有碎片都在正确绝对位置；neighbor 高只说明相对邻接大多正确。
