# 方法原理与数据划分 · 从零看懂

> 这份文档面向第一次接触本项目的读者：先讲清楚任务和指标，再逐个讲 M1–M9 的原理，最后讲数据集和 15 种划分方案。

## 0. 先把问题想成两步

一张原图被切成 R×C 个等大碎片，顺序打乱；碎片**朝向不变**、网格尺寸已知。

任何方法都围绕两步：

1. **兼容性打分**：给“碎片 i 的右边接碎片 j 的左边”打一个代价值（越低越像真接缝）。下/上方向同理。
2. **全局装配**：从所有碎片中选一个排列，填满 R×C 网格，使所有相邻边的总代价尽量低。

后面所有方法，本质上都是在这两步里改其中一步。

---

## 1. 四个指标是什么意思

- **placement accuracy（放置准确率）**：有多少碎片放到了正确的绝对 `(row, col)`。逐块平均。
- **neighbor accuracy（相邻准确率，水平/垂直分开）**：真值中所有相邻碎片对，在预测结果中仍以相同相对方向相邻的比例。
  - 4×5 的分母：水平 `4×(5-1)=16`，垂直 `(4-1)×5=15`；6×8 为 42/40；8×10 为 72/70。
- **exact solves（完全解出）**：整题**所有**碎片都在正确绝对位置才算 1，否则 0；全或无。
  - 重要例子：整幅画循环移一列时，绝大多数相邻关系还在（neighbor 高），但所有碎片的绝对位置都错（placement=0、exact=0）。
- **runtime**：单题求解耗时（兼容性计算 + 装配）。

> 失败诊断图里如果画了红/绿线：绿线 = 该单元格边界两侧是一对同方向的真相邻；红线 = 这条邻接被打断。红绿线只表示 neighbor，不代表 placement。按你的要求，新的失败图只展示干净预测，不画红绿线。

---

## 2. 九种方法（固定编号）

### M1 L1/SSD + BB（基线）

- **思路**：直接把 A 的右边界像素和 B 的左边界像素相减（L1 取绝对差，SSD 取平方差），平均后当代价。
- **装配**：best-buddy。A 的“最想接的右邻居”是 B，同时 B 的“最想接的左邻居”也是 A，才接受这对；按代价从小到大把碎片合并成簇，再放进网格。
- **问题**：相邻两列本来就不是同一列像素，它们的差本身就是一个梯度；暗部/画框上很多候选都一样接近。结果：原 69 题 **0/69 exact**，压力集也几乎全灭。保留它只是为了说明“原始像素差不够”。

### M2 MGC + BB

- **思路**：不比较颜色像不像，比较**颜色变化（梯度）能不能接上**。
- **MGC**：对每块碎片每条边，统计它内部沿着这条边的梯度（颜色随位置怎么变化）。跨接缝时，用 `B 的第一列 − A 的最后一列` 得到跨缝梯度；如果这个梯度与 A 右边界、B 左边界的“正常梯度分布”差得远，分数就高。
  - 实现上：每块每条边预先算梯度均值 μ 和 3×3 协方差 Σ，跨缝梯度算马氏距离（Mahalanobis）；按接缝像素数取平均。
  - 只算 right/down 两个矩阵，left/up 用转置；方向代价最后按中位数校准。
- **best-buddy**：互惠最优配对；合并簇时检查相对坐标冲突和包围盒越界；剩余空位贪心填。
- **效果**：单条接缝排序第一（pair top-1）约 99.1%/99.7%，原 69 题 **39/69 exact**。
- **局限**：平均很准，但少数“极低代价的假边”会把整张网格带歪；因此 neighbor 高但 placement/exact 低。

### M3 MGC pointer（网格约束指针）

- **思路**：用网格结构约束局部指针，不让错误的边界边跑到网格外。
- **做法**：对每一个 seed（假设它是左上角）按行填充网格：
  - 当前格 (r,c) 同时问左邻居“你的最优右接是谁”和上邻居“你的最优下接是谁”；
  - 两个指针必须指向同一块碎片，且该碎片没被用过，才放进去；
  - 所有格子填满后算总 MGC 代价，枚举所有 seed，取代价最低的完整网格。
- **效果**：只要找到网格，**100% exact**；原 69 题 **58/69**（4×5 23/23，6×8 19/23，8×10 16/23）。
- **局限**：有些题两个指针会冲突/指向已用碎片，严格规则会“无解”。

### M4 MGC portfolio（M3 + 回退）

- **思路**：先用 M3；无解时在 best-buddy 和 beam search 之间选一个。
- **beam search**：按行填格，每一步保留一批（默认 width=500）部分网格；每个格子的候选来自左/上邻居 top-5 指针；打分 = 累计代价 + 指针违例数；剪枝保留最优的一批。
- **选择**：比较 BB 和 beam 结果的“指针违例数”（无监督），取最少者；并列时看 MGC 代价。
- **效果**：原 69 题 **65/69**（4×5 23/23，6×8 22/23，8×10 20/23）；扩充 24 题 24/24。
- **失败**：4 个失败都在 medium/flat-dark 图，placement=0 但 neighbor 很高，诊断是**整体循环列错位**。

### M5 LP + rounding（全局优化对照）

- **思路**：给每块碎片两个连续变量 `(x_i,y_i)`；对 top-3 个高置信匹配写“x 方向相差 1、y 方向相同”的软约束；最小化加权 L1 残差。
- **求解**：用 scipy `linprog`（HiGHS）解线性规划；然后 Hungarian 按预测坐标把碎片分配到整数格；再局部搜索。
- **问题**：LP 没有“不能重叠、每格一块”的硬约束；强约束冲突时会把多块拉到同一区域，取整后行列塌缩。原 69 题只有 **27/69**，6×8/8×10 更差；因此只作为“全局优化对照”，不是主线。
- 另试过 4×5 的 exact MILP（QAP 线性化）：20 块也超时，说明精确 MILP 不实用。

### M6 Learned-HGB（学习型兼容性）

- **思路**：把每个候选接缝变成 18 个数字，训练一个表格分类器判断“这是不是真接缝”。
- **18 维特征**：边界 L1/SSD、跨缝梯度/颜色差、两侧梯度均值、边缘密度、颜色均值差、方差、归一化互相关、MGC 分数及其相对最优备选的比值等。
- **标签**：训练原图上真相邻对 = 正例；随机非相邻对 = 负例。
- **模型**：HistGradientBoosting（梯度提升树，擅长表格特征，CPU 可训练）；输出“真接缝概率”，取 `-log(p)` 作代价，替换 MGC 矩阵后接 best-buddy。
- **防泄漏**：按 `object_id` 分组 5-fold；同一张画的 3 个尺寸永远在同一折；模型在 18 张画上训练，在完全没见过的 5 张上测试（OOF）。
- **效果**：原 69 题 **69/69 exact（OOF）**，扩充 24 题 **24/24（external）**。
- **为什么 pair 只涨 0.1 个点却多解 4 题**：它把平坦/暗部那几条“代价极低但其实是假”的边概率压下去了；exact 是长尾指标。
- **局限**：训练图只有 23 张、特征是手工的；对严重退化/repeated 明显掉点（见 M7/M8）。

### M7 Learned-HGB-Aug（退化增强训练）

- **动机**：M6 训练时只见过 clean 图；压力集 mild/medium/severe/low_contrast 会掉点。
- **训练集**：排除 8 张压力测试原图，使用 **19 张 Met + 4 张 Cleveland = 23 张**原图的题；每道题复制成 5 个版本：
  - clean、mild（JPEG Q70+噪声）、medium（JPEG Q40+blur+噪声+光照/色偏）、severe（更强退化 + 每块边缘侵蚀 2px）、low_contrast（对比度 30%）。
- **模型**：在这些特征上重新训练 HGB；其他流程同 M6。
- **效果**：mild 20→23、medium 17→23、severe 3→9、low_contrast 22→23、large 17→18；repeated 仍 0。

### M8 M7 + 多视角 rank 集成（Ensemble）

- **思路**：单视角在噪声/模糊下不稳定，用三个视角投票：
  1. 原图 raw；
  2. 轻高斯模糊 blur（σ=0.8）；
  3. 双边滤波 bilateral（去噪保边）。
- **做法**：每个视角分别提取 MGC+18 维特征 → M7 预测代价 → 每个代价矩阵按秩归一化到 0~1 → 三个秩矩阵平均 → best-buddy 装配。
- **效果**：clean/mild/medium/low_contrast 全部 **24/24**，large **18/18**，severe **11/24**。说明“去噪视角 + 秩融合”对 JPEG/噪声/低对比有效。

### M9 M8 + Portfolio 搜索

- **思路**：M8 只用了 best-buddy 装配；把 M8 的平均代价矩阵交给 M4 的 `solve_portfolio`（pointer + beam 回退）。
- **效果**：severe **11→12/24**（4×5 从 6/8 到 7/8，6×8 5/8，8×10 仍 0/8）。
- 只跑了 severe 一档。

---

## 3. 数据集是什么

### 3.1 原数据与扩充数据

- **原 69 题**：23 张 Met CC0 原图 × (4×5, 6×8, 8×10)；碎片是精确 crop，solver 只读碎片 + 网格。
- **扩充 24 题**：8 张 Cleveland Museum of Art CC0 图 × 3 尺寸；来源/许可证/原图 URL/SHA256 见 `data/open-license/sources.json`。

### 3.2 压力测试集（`data/stress/`）

为了把复杂度拉高，派生三套压力集：

1. **corruptions**（8 图 = 4 Met + 4 Cleveland；每题 3 尺寸 → 24 题/档）
   - `clean`：仅下采样到最长边 1024；
   - `mild`：JPEG Q70 + 噪声 σ=5；
   - `medium`：JPEG Q40 + blur 0.6 + 噪声 10 + 光照渐变 ±12% + 色偏；
   - `severe`：JPEG Q20 + blur 1.0 + 噪声 18 + 光照 ±28% + 色偏 + **每块边缘侵蚀 2px**；
   - `low_contrast`：对比度压到 30% + blur 0.4 + 噪声 2。
   - 目的：模拟扫描/压缩/拍照退化，测鲁棒性。
2. **large**（6 图 = 3 Met + 3 Cleveland；网格 6×14 / 10×12 / 12×16 → 18 题）
   - 目的：更大网格、非方形、长程错误；碎片数 84/120/192。
3. **repeated**（6 图 × 3 尺寸 → 18 题）
   - 做法：取图左上 1/4 图案平铺 2×2，再给每个 tile 加 0.96–1.04 的增益和 σ=3 噪声。
   - 目的：制造**近重复碎片**，测局部匹配歧义与全局约束；目前所有方法都几乎解不出。

所有压力集都由 CC0 原图派生，来源/许可在各自 `sources.json`；原图坐标保存在 `ground_truth.csv` 与每题 `manifest.json`。

---

## 4. 数据划分方案（`data/splits/`）

### 4.1 为什么必须按 `object_id` 分组

同一张原图的 4×5/6×8/8×10 是同一幅画，强相关。如果随机按题划分，模型可能见过同一幅画的另外两个尺寸，分数会虚高。所以：

- **object-disjoint（按原图隔离）**：训练/测试的原图集合不相交；用来报“未见过的画”的泛化分数。
- **controlled shift（控制变量）**：故意复用同一批原图，只改变网格大小/退化等级/重复纹理；用来测鲁棒性，**不能**当作 unseen-image 泛化。

所有 15 份清单在 `data/splits/`，`splits_manifest.json` 记录每个文件的 SHA256；用 `jigsaw.splits.validate_split()` 检查泄漏。

### 4.2 11 份 object-disjoint 划分

| 名称 | 训练 / 测试 | 目的 |
|---|---|---|
| `iid_5fold_original23` | 23 Met 图分 5 折；每折 18/19 图训练、4/5 图测试（同一张图的 3 尺寸同折） | 原数据标准 OOF |
| `iid_5fold_combined31` | 23 Met + 8 Cleveland = 31 图，5 折 | 混合机构 OOF |
| `sealed_5_original23` | 固定 5 图 sealed test；18 图 dev | 完全不参与调参的最终测试 |
| `loso_original23` | 23 折，每次留 1 张图测试 | 看单幅画方差 |
| `nested_group_cv_original23` | 外层 5 折测试；外层训练里再分 4 折内层 | 调参/阈值选择不碰外层测试 |
| `low_data_learning_curve` | 固定 5 图测试；训练分别用 1/3/5/10/18 图 | 数据量–效果曲线 |
| `domain_shift_met_to_cleveland` | 训练 23 Met；测试 8 Cleveland | 机构/媒介迁移 |
| `domain_shift_cleveland_to_met` | 训练 8 Cleveland；测试 23 Met | 反向迁移 |
| `content_shift_nonflat_to_flat` | 训练 19 张非 flat/dark 图；测试 12 张 flat/dark 图 | 内容难度迁移（难例） |
| `content_shift_flat_to_nonflat` | 训练 12 张 flat/dark；测试 19 张其余 | 反向内容迁移 |
| `medium_shift_painting_to_nonpainting` | 训练 25 张绘画；测试 6 张 print/drawing/photo | 媒介迁移 |

> M6 的 69/69 对应 `iid_5fold_original23` 的 OOF；扩充 24/24 对应 `domain_shift_met_to_cleveland`（模型只见过 Met，测试 Cleveland）。

### 4.3 4 份 controlled-shift 划分

| 名称 | 训练轴 | 测试轴 | 目的 |
|---|---|---|---|
| `size_shift_official` | 同 23 图的 4×5 + 6×8 | 同 23 图的 8×10 | 网格变大 |
| `size_shift_to_large` | 同 6 图的官方 3 尺寸 | 同 6 图的 6×14/10×12/12×16（`data/stress/large`） | 超大/非方形网格 |
| `corruption_shift` | 同 8 图的 `corruptions/clean` | 同 8 图的 mild/medium/severe/low_contrast | 退化鲁棒性 |
| `repeated_texture_shift` | 同 6 图的 clean | 同 6 图的 `repeated` | 重复纹理鲁棒性 |

> 读表提醒：原 69 / 扩充 24 是严格 object-disjoint；压力集结果（clean/mild/medium/severe/low_contrast/large/repeated）是 controlled-shift 鲁棒性测试。M7–M9 训练时排除了压力集的 8 张原图，所以它们的压力集结果同时是“未见原图 + 退化/尺寸/重复”测试；M6 的基准模型则是用全部 23 张 Met 训练的。

### 4.4 代码怎么用

```python
from jigsaw.splits import load_split, validate_split, puzzle_ids_for_role
s = load_split("../data/splits/sealed_5_original23.json")
validate_split(s)
print(s["train_objects"], s["test_objects"])
# 对 controlled split 看 s["controlled_axes"]["test_sizes"] / ["test_domains"]
```

### 4.5 失败案例怎么看

`results/stress_failures/<suite>/<method>/sheet.jpg`：

- 每行左 = Reference（标准布局），右 = 该方法实际输出的**干净失败拼合图**（没有红/绿线）；
- 同一目录下还有单张 `<puzzle_id>_pred.jpg` 和 `README.md`（题目、placement、neighbor）；
- 例如：`results/stress_failures/severe/learned/sheet.jpg`、`.../severe/robust_ensemble_portfolio/sheet.jpg`、`.../repeated/learned/sheet.jpg`、`.../large/learned/sheet.jpg`。
- 重新生成：`python experiments/make_failure_sheets.py`。

---

## 5. 结果与局限一句话版

- **clean 上** M6 已 69/69（原）+ 24/24（扩充）+ 24/24（压力 clean），接近上限；复杂度必须靠退化/大网格/重复纹理体现。
- **M4 MGC portfolio**：原 65/69，压力 severe 4/24、repeated 0/18。
- **M6 Learned-HGB**：压力 severe 3/24、repeated 1/18 → 说明 clean 训练不鲁棒。
- **M8 退化增强+多视角集成**：mild/medium/low_contrast 24/24、large 18/18，severe 11/24（M9 12/24）；repeated 仍 0/18。
- 主要原因：局部兼容性在平坦/重复/强退化处多解；全局搜索仍是启发式；学习模型小且特征手工，没有全局语义。

## 6. 下一步可大幅提升的方向

1. 更强全局推理：loop/2×2 一致性、更大 beam、多起点、ILP/QAP。
2. 更强表示：DINOv2/CLIP/ConvNeXt 特征、自监督预训练、hard-negative mining。
3. 重复纹理专项：周期/自相似检测、复制-粘贴检测、重复纹理增强、全局一致性验证。
4. 多模态大模型：传统算法生成 top-K 候选，VLM（GPT-4o/Claude/Gemini/Qwen-VL 等）只做低置信候选的语义重排/二选一（注意成本与幻觉）。
5. 扩散先验/上限参考；不确定性/级联与 conformal 拒识。
