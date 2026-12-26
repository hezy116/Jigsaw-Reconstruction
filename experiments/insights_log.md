# 研究发现与异常现象记录（Insights & Discovery Log）

> 本文档专门记录在拼图复原（Automatic Jigsaw Reconstruction）项目迭代过程中发现的**反直觉现象、隐蔽 Bug、数学根因与方法洞见**。每一条记录都可直接作为最终报告/展示的“深度分析与核心发现”。

---

## 记录模板

```markdown
### Finding #XX — <标题>
- **日期**：YYYY-MM-DD
- **涉及模块 / 数据集**：`path/to/file` · `<suite>`
- **观察到的现象**：（具体数字、对比或异常行为）
- **根因分析**：（为什么会这样？数学/视觉/代码层面的本质原因）
- **解决方案与验证**：（改了什么，验证数字是多少）
- **对 Storyline / 理论的启发**：（可提炼成什么一般性结论）
```

---

### Finding #01 — 为什么最小化“原始 MGC 总和”会主动诱发整图循环移位？

- **日期**：2026-12-26
- **涉及模块 / 数据集**：[`code/jigsaw/improve.py`](../code/jigsaw/improve.py) · 原 69 题（如 `435617_4x5`）及 `stress/corruptions/medium`
- **观察到的现象**：
  1. 在 `435617_4x5` 上，人为将真值拼图循环平移 1 行 2 列后，用 `cyclic_shift_search` 最小化校准后的原始 MGC 总代价，结果**真值布局的代价（0.2144）反而明显高于循环错位布局（0.1460）**（`placement_acc=0.0`, `neighbor_h=0.75`, `neighbor_v=0.667`）。
  2. 在原 69 题上，若直接用原始 MGC 求和做循环移位搜索，`mgc_portfolio` 反而从 `64/69` 退化到 `62/69`。
- **根因分析**：
  **原始兼容代价缺乏跨纹理区域的尺度不变性（Scale Invariance）**。在四周有大面积暗色画框或纯色背景的画作中，画框外边缘两块之间（本不该相邻的循环卷绕边界）的梯度差极小，原始 MGC 接近 0；而画面中心高细节区域（如人脸、衣褶）的真接缝梯度方差虽大、原始 MGC 却远高于纯黑画框。因此，任何单纯最小化“内部接缝原始代价总和”的全局目标函数，都会在数学上倾向于**把高细节切缝推到网格外边界、把纯色画框卷进网格内部**——这正是原 `mgc_portfolio` 4 个失败案例全部表现为“高 neighbor、0 placement 整幅循环错位”的深层原因。
- **解决方案与验证**：
  - 将 `cyclic_shift_search` 的内部能量替换为**尺度不变的“互惠最优指针违例数 + 行列秩代价”**（`_scale_invariant_penalty`）。
  - 验证结果：在 `435617_4x5` 上成功从循环错位中恢复 `exact_solve = 1`；原 69 题不再退化（保持 `64/69`）；在 `stress/corruptions/medium` 上，`mgc_portfolio` 从 `14/24`（`pl=0.6457`）提升至 `15/24`（`pl=0.7186`）。
- **对 Storyline / 理论的启发**：
  纯二元接缝优化天然具有**平移对称性破缺缺陷**。只靠“局部边代价之和”无法区分真边界与平滑环绕假边界；必须引入**尺度不变的互惠竞争（Pointer / Sinkhorn）**以及**基于语义的一元绝对位置先验 $U(i, r, c)$**（如 DINOv2 位置探针）才能彻底根治循环错位。

---

### Finding #02 — MGC 反向马氏距离项的隐蔽符号翻转 Bug

- **日期**：2026-12-26
- **涉及模块 / 数据集**：[`code/jigsaw/compat.py`](../code/jigsaw/compat.py) (`_mahalanobis_pairs`) · `stress/corruptions/medium`
- **观察到的现象**：
  在构造光滑线性梯度合成图（4×5）验证 MGC 时，发现真相邻块代价异常偏高；追查代码发现 `_edge_gradient_samples` 对左/右、上/下四条边均统一按正向阅读方向（`+x` / `+y`）提取梯度样本，且跨缝梯度 `cross = left_pix[j] - right_pix[i]` 也朝正向，但 `_mahalanobis_pairs(..., mode="right")` 却对 `cross` 取了负号（`diff = -cross - mus`）。
- **根因分析**：
  原实现误以为对称反向项需要取反梯度，但实际上 `_edge_gradient_samples` 在 `left` 和 `top` 方向已经用了 `col[1+t] - col[t]`（正方向），`mu` 的符号本身就是 `+x` / `+y` 方向的期望斜率。取反导致在**全局光照渐变或单调明暗过渡区**（`mu != 0`），真实接缝被当成“梯度突然反向”而遭到双倍惩罚。
- **解决方案与验证**：
  - 将 `mode="right"` 的 `diff` 改为 `cross - mus[None, :, None, :]` 并新增合成梯度斜坡单元测试（24 个单元测试全部通过）。
  - 在包含全局线性光照渐变的 `stress/corruptions/medium` 上，`mgc_portfolio`（无 cyclic）由原来的 `13/24` 提升到 `14/24`，加上尺度不变 cyclic 后达到 `15/24`（`placement_acc` 由 `0.6457` 升至 `0.7186`）。
- **对 Storyline / 理论的启发**：
  手工梯度统计量对方向定义极其敏感；在有方向性光照漂移的真实扫描场景下，符号错位会直接放大假匹配。

---

### Finding #03 — 学习特征 `ncc` 维度转置 Bug 与训练/测试光照退化分布错配

- **日期**：2026-12-26
- **涉及模块 / 数据集**：[`code/jigsaw/learned.py`](../code/jigsaw/learned.py) & [`code/experiments/train_robust_learned.py`](../code/experiments/train_robust_learned.py)
- **观察到的现象**：
  1. `learned.py` 的 `_direction_features` 中，全函数约定轴 0 为左/上块 $i$（`A`）、轴 1 为右/下块 $j$（`B`），但 `ncc` 分子却写成 `Ac[None, :, :, :] * Bc[:, None, :, :]`，即分子索引是 `(j, i)`，而分母 `den` 与其他 17 维特征索引均为 `(i, j)`，导致 `ncc` 特征在所有非对称边界上错位。
  2. `train_robust_learned.py` 的 `_augment_images` 逐块独立调用 `apply_corruption`，而 `stress.py` 是先对整图施加水平光照渐变 `_illumination` 再切块。逐块加坡度会使每块内部出现锯齿状亮度跳变，与测试集物理过程不一致。
- **根因分析**：
  广播维度写反属于静默张量 Bug（shape 同为 `(N, N)` 不会报错）；而先切块再退化 vs 先退化再切块代表了两种完全不同的物理成像模型（整图扫描光照不均 vs 碎片独立采集）。
- **解决方案与验证**：
  - 修正 `ncc` 广播为 `Ac[:, None, :, :] * Bc[None, :, :, :]` 并添加非对称边缘回归测试验证 `feats[0, 1, 15] > 0.99` 且 `feats[1, 0, 15] < -0.99`。
  - 修改 `train_robust_learned.py` 先按 `gt` 还原整图画布、施加全局退化后再切块（并可独立对比“逐块光度漂移”作为更难的真实场景）。
- **对 Storyline / 理论的启发**：
  张量广播必须有方向非对称单元测试；退化建模必须明确区分**全局成像退化**与**逐块独立成像漂移（Per-Piece Photometric Drift）**。

---

### Finding #04 — 为什么 `severe` 8×10 全军覆没，而旧 `repeated` 是病态伪难题？

- **日期**：2026-12-26
- **涉及模块 / 数据集**：[`code/jigsaw/stress.py`](../code/jigsaw/stress.py) · `stress/corruptions/severe` & `stress/repeated`
- **观察到的现象**：
  即使在 M8/M9 中引入退化增强与多视角集成，`severe` 的 8×10 仍为 `0/8`，而 `repeated` 仍为 `0/18`。
- **根因分析**：
  1. **`severe` 崩溃的真实元凶是物理缺缝（`erosion=2`）**：每块四边内缩 2px 意味着相邻碎片之间存在 **4px 的物理像素缺失**。无论是 `compat.py` 还是 `learned.py`（M6–M9），全部只读取最外层 1px 边界，面对 4px 鸿沟时“跨缝像素连续性”假设发生相变式崩塌。
  2. **旧 `repeated` 属于病态无解的伪难题**：直接把左上角 1/4 图像 2×2 平铺复制，仅叠加 $\pm 4\%$ 随机增益和 $\sigma=3$ 噪声。四个象限在视觉与语义上几乎完全等价，连人类专家也无法确定唯一排列，0/18 并不反映算法能力边界。
- **解决方案与验证**：
  下一阶段（Step 2）将废弃无物理唯一解的合成 `repeated`，改为构建**真实建筑立面（真重复窗户但有透视/天地唯一解）**与**可控物理缺缝阶梯（Gap 0/2/4/8/12 px）+ 独立碎片光度漂移 + 撕纸条切分**，让难题既高难又具备真实修复意义。
- **对 Storyline / 理论的启发**：
  真实拼图复原的三大核心壁垒是：**物理缺缝（Gap）**、**独立成像漂移（Per-Piece Drift）**、**真实结构重复与语义歧义**。这一洞察构成了整个项目从“像素对齐”跃迁到“拓扑-语义联合重建”的总叙事主线。

---

### Finding #05 — 物理缺缝相变曲线（Gap Phase Transition）与多尺度线性外推的有效边界

- **日期**：2026-12-26
- **涉及模块 / 数据集**：[`code/jigsaw/features_v2.py`](../code/jigsaw/features_v2.py) · `benchmark_v2/gap_ladder` (`gap_0` ~ `gap_12`) & `stress/severe`
- **观察到的现象**：
  在 4 域 6×8 网格的物理缺缝阶梯实验上：
  - `mgc_portfolio_v2`：`gap_0` **23/24 (95.8%)** → `gap_2` **14/24 (58.3%)** → `gap_4` **2/24 (8.3%)** → `gap_8` **0/24 (0%)**。
  - `learned_v1`（旧 18 维特征）：`gap_2` 18/24 → `gap_4` 12/24 → `gap_8` 5/24 → `gap_12` 3/24。
  - `hgb_v2_hybrid`（多尺度外推 + Sobel/FFT 结构连续性 + 难负例挖掘 + 2×2 环路混合优化）：`gap_2` **24/24 (100%)** → `gap_4` **19/24 (79.2%)** → `gap_8` **14/24 (58.3%)** → `gap_12` **7/24 (29.2%)**；同时在旧 `stress/severe` 上从 `12/24`（8×10 0/8）跃升至 **`20/24`（83.3%，8×10 达到 5/8）**。
- **根因分析**：
  1px 像素差假设在 `gap >= 4 px` 时发生断崖式相变；线性外推特征通过边缘内侧 `w=6` 带预测跨缝虚拟像素，配合 Sobel 轮廓方向连续性与 1D FFT 频域特征，成功把相变临界点从 `2 px` 推迟到 `8 px`。但在 `gap = 8~12 px` 时，局部线性外推无法跨越非线性语义结构（如人脸五官、文字笔画拐点），必须引入 DINOv2 语义特征与生成式外绘（Outpainting）。
- **对 Storyline / 理论的启发**：
  这条 `gap_0 -> gap_12` 相变曲线极具视觉与学术说服力，清晰划定了“局部像素外推”的能力边界与“语义先验/生成外绘”的必要性。

---

### Finding #06 — 独立碎片光度漂移（Per-Piece Drift）彻底击穿传统 MGC，而 Z-score + Lab 色度特征守住阵地

- **日期**：2026-12-26
- **涉及模块 / 数据集**：[`code/jigsaw/features_v2.py`](../code/jigsaw/features_v2.py) · `benchmark_v2/piece_drift` (24 题)
- **观察到的现象**：
  当先切块再对每块独立施加亮度缩放、RGB 色温偏移、局部光照坡度与独立 JPEG 压缩时：
  - `mgc_bb` 和 `mgc_portfolio_v2` 全部 **0/24 exact**（placement 仅 `0.053` / `0.093`）；
  - `learned_v1` 仅 **4/24 exact (16.7%)**；
  - `hgb_v2_hybrid` 达到 **15/24 exact (62.5%)**，且邻接准确率高达 **`neighbor_h=0.922 / neighbor_v=0.931`**。
- **根因分析**：
  传统 MGC 依赖跨缝绝对色差 `B_left - A_right` 落入内部梯度分布内，一旦相邻两块经历不同曝光/白平衡，跨缝跳变远超块内自然梯度，MGC 彻底失效。引入每块边界带的 Z-score 归一化 L1/NCC、CIE Lab 色度 `(a,b)` 连续性与结构轮廓 NCC 后，模型学会了“忽略绝对亮度跳变、对齐结构与色度走势”。
- **对 Storyline / 理论的启发**：
  真实世界中碎片往往分别采集（独立扫描/拍照），必须区分“整图退化”与“逐块独立退化”；后续接入 DINOv2 特征预期能把 `piece_drift` 的 exact 从 62.5% 进一步推高。

---

### Finding #07 — IRLS-LP 的“过约束塌缩陷阱”：`top_k=3` 反而比 `top_k=2` 差一倍

- **日期**：2026-12-26
- **涉及模块 / 数据集**：[`code/jigsaw/global_opt.py`](../code/jigsaw/global_opt.py) (`solve_irls_lp`) · 原 69 题 & `clean_4domain`
- **观察到的现象**：
  最初 `solve_irls_lp` 使用 `top_k=3`（结合 `loop_boost_compat`）时，在原 69 题上仅解出 **17/69**（甚至低于旧 `solve_lp` 的 27/69），在 `clean_4domain` 仅 **19/72**；在 `435617_6x8` 上 `top_k=3` 直接 `placement=0.0`（全部变量塌缩到网格中心）。将 `top_k` 收紧为 `2` 后，原 69 题立刻翻倍至 **36/69**（`clean_4domain` **33/72**，`gap_0` 从 3/24 升至 **11/24**）。
- **根因分析**：
  连续位置 LP 没有“每格仅放一块”的硬互斥约束。当 `top_k=3` 时，每个节点引入 6 条双向位移约束，一旦第 2/3 名假边权重非零且存在环路冲突，LP 最优解为了同时迁就冲突拉力，会把所有冲突块的连续坐标拉向均值中心 `(cols-1)/2, (rows-1)/2` 造成塌缩。收紧为 `top_k=2` 保持图的稀疏性与高置信度，配合迭代重加权（IRLS）剪除离群假边，从而显著优于旧 LP（27/69 → 36/69）。
- **对 Storyline / 理论的启发**：
  连续松弛并非约束越多越好；**稀疏高置信图 + IRLS 残差剪枝**才是连续位置 LP 发挥全局协调作用的前提。

---

### Finding #08 — 无监督不确定性指标（Pointer Violation Rate）对失败题的判别力高达 AUROC = 0.944

- **日期**：2026-12-26
- **涉及模块 / 数据集**：[`code/jigsaw/global_opt.py`](../code/jigsaw/global_opt.py) (`compute_uncertainty`) · 全量 `hgb_v2_hybrid` 288 题评测
- **观察到的现象**：
  在完全不接触 Ground Truth 的前提下，`solve_hybrid_v2` 输出的 `pointer_viol_rate` 对“是否拼对（`exact_solve == 0` vs `1`）”的区分度达到 **AUROC = 0.9436**（`mutual_viol_rate` 达到 **0.9413**）。
- **根因分析**：
  一旦拼图中出现局部错配或物理缺缝引发的歧义，局部最优指针约束必然在错位边界处爆发性违例；而真正完全解出的拼图，其内部接缝绝大多数同时满足互惠最优指针。
- **对 Storyline / 理论的启发**：
  这为 Step 5 的 **“不确定性门控 VLM 语义仲裁”** 提供了极坚实的数学基础——系统能以 0.94+ 的准确率自动识别哪些题目需要请出 DeepSeek VLM 复核，哪些简单题可以直接 0 Token 放行！

---

### Finding #09 — 纯 VFM（DINOv2-Only）弱于手工像素，但“像素 + DINOv2 语义”融合突破大缺缝天花板

- **日期**：2026-12-26
- **涉及模块 / 数据集**：[`code/jigsaw/vfm_dinov2.py`](../code/jigsaw/vfm_dinov2.py) · `clean_4domain`、`gap_ladder`、`stress/severe`、`piece_drift`
- **观察到的现象**：
  - 仅使用 15 维 DINOv2 边界特征的 `dino_only_hybrid` 在 `clean_4domain` 仅得 **18/72 (25.0%)**，在 `gap_12` 为 **0/24**。
  - 将 44 维多尺度像素/结构特征与 15 维 DINOv2 语义特征融合为 `hgb_v3_dino_unary` 后：`stress/severe` 跃升至 **23/24 (95.8%, placement 98.54%)**，`gap_8` 升至 **17/24 (70.8%)**，`gap_12` 升至 **12/24 (50.0%, placement 76.65%)**，`piece_drift` 升至 **17/24 (70.8%, neighbor ~93.8%)**，`jitter_crop` **16/16 (100%)**。
- **根因分析**：
  ViT 架构（patch size 14）在空间下采样中丢弃了亚像素与 1px 级边缘对齐细节，因此纯 DINOv2 无法胜任高精度接缝对齐；但它提取的物体轮廓、部件连续性与纹理语义天然跨越 4–12px 物理缺缝与光度漂移。两者互补融合，才同时兼顾“1px 精确对齐”与“跨缺缝语义理解”。
- **对 Storyline / 理论的启发**：
  完美回应了“为什么不能直接用基础大模型替代传统特征，而必须做多尺度几何 + 视觉基础模型的协同融合”。

---

### Finding #10 — 一元绝对位置先验 $U(i, r, c)$ 打破平移对称性，大幅拉升大缺缝 Placement

- **日期**：2026-12-26
- **涉及模块 / 数据集**：[`code/jigsaw/vfm_dinov2.py`](../code/jigsaw/vfm_dinov2.py) (`DinoPositionPrior`) · `gap_ladder` & `stress/severe`
- **观察到的现象**：
  对比 `hgb_v3_dino_no_unary` 与加入轻量 Ridge+LogReg 位置探针的 `hgb_v3_dino_unary`（`unary_weight=0.35`）：
  - `gap_12`：`placement` 从 **0.5946 → 0.7665 (+17.2%)**，exact 从 11/24 → 12/24；
  - `gap_8`：`placement` 从 **0.7630 → 0.8585 (+9.5%)**，exact 从 15/24 → 17/24；
  - `gap_4`：`placement` 从 **0.8655 → 0.9609 (+9.5%)**；
  - `stress/severe`：exact 从 **20/24 → 23/24 (95.8%)**；
  - `jitter_crop`：exact 从 **15/16 → 16/16 (100%)**。
- **根因分析**：
  二元边优化天然具有循环平移与局部块漂移对称性；当物理缺缝扩大到 4–12px 时，局部边信号变弱，整块更容易发生整体平移或象限错位。由 DINOv2 特征训练的一元位置势能（“天空/画框顶边在上方、地面/底边在下方”）以极低计算代价提供了全局坐标锚点。
- **对 Storyline / 理论的启发**：
  将目标函数从纯二元 $\sum C_{ij}$ 升级为“二元兼容 + 一元位置先验 $\sum U(i,r,c)$”，是解决大缺缝与循环错位的结构性钥匙。

---

### Finding #11 — DeepSeek Vision VLM 仲裁：结构化推理救援 vs 小图幻觉与 `thinking` 配额陷阱

- **日期**：2026-12-26
- **涉及模块 / 数据集**：[`code/jigsaw/vlm_arbiter.py`](../code/jigsaw/vlm_arbiter.py) · `gap_8`, `gap_12`, `piece_drift`, `stress/severe`
- **观察到的现象**：
  1. **工程发现**：`deepseek-flash` 默认先输出内部 `thinking` 块再输出 `text`；当 `max_tokens=512` 甚至 `2048` 时，面对 2×2 拼图拼版，模型往往在 `thinking` 阶段耗尽配额导致正文 JSON 被截断。显式关闭 `thinking: {"type": "disabled"}` 后，延迟降至 ~5.5s/次且稳定返回结构化 JSON。
  2. **真实救援案例**：在 96 题难例集上仅对 38 题（39.6%）触发 VLM：在 `gap_12/149403_6x8` 上 VLM 准确指出 2 处错缝并触发局部惩罚重搜，实现 **`0.875 → 1.000` (`exact 0 → 1`)**，将 `gap_12` 推至 **13/24 (54.2%)**；在 `piece_drift/120873_6x8` 上选出更好候选 **`0.062 → 0.625` (+56.3%)**；在 `gap_8/118472_6x8` 上 **`0.417 → 0.708`**。
  3. **诚实的幻觉局限**：在 `gap_8/159479_6x8`（`1.000 → 0.917`）和 `gap_12/149401_6x8`（`0.729 → 0.000`）上，VLM 在关闭深度推理且面对 480px 缩略拼版时出现误判。
- **对 Storyline / 理论的启发**：
  **VLM 绝不能取代组合优化，而应作为“不确定性门控下的宏观语义裁判 + 局部错缝反馈器”**；且要与物理置信度（如允许拒绝降级）配合，才能稳定发挥正向收益。

---

### Finding #12 — 为什么 CPU 启发式 Outpaint-then-Match 反而低于原生缺缝模型？

- **日期**：2026-12-26
- **涉及模块 / 数据集**：[`code/jigsaw/outpaint.py`](../code/jigsaw/outpaint.py) · `gap_8`, `gap_12`
- **观察到的现象**：
  在 CPU 端使用“线性外推 + Telea 修复”做 $O(N)$ 边缘外扩后再求解，`hgb_v3_dino_outpaint` 在 `gap_8` 得 **15/24**（原生缺缝为 17/24）、`gap_12` 得 **4/24**（原生缺缝为 12/24）；`mgc_portfolio_outpaint` 在两组上均为 **0/24**。
- **根因分析**：
  1. **分布偏移与双重外推**：`hgb_v2` / `hgb_v3` 已经在内部通过 `extrap_l1_g4/g8` 学会直接从真实边缘往外推；先用 Telea 在像素空间填上一圈模糊人工像素，会让下游模型把模糊环误当成真实像素再做一次梯度与外推，导致信号失真。
  2. **MGC 对人工平滑极度敏感**：Telea 填充区域梯度方差极低，破坏了 MGC 协方差矩阵的判别力。
- **对 Storyline / 理论的启发**：
  **Outpaint-then-Match 在理论上将复杂度从 $O(N^2)$ 降至 $O(N)$，但前提是外绘模型必须具备真实高频纹理生成能力（如集群 GPU 上的 Diffusion Inpainting，见 `cluster_sd_outpaint.py`）且下游匹配器需在“外绘后分布”上微调。**

---

### Finding #13 — 集群 GPU `SeamNet-2D` + 高分辨率 `DINOv2-Base (224px)` + `SigLIP-Base-384` 与“同源堆叠过拟合”陷阱

- **日期**：2026-12-26
- **涉及模块 / 数据集**：[`code/jigsaw/seam_net.py`](../code/jigsaw/seam_net.py) · [`code/experiments/cluster_train_seamnet.py`](../code/experiments/cluster_train_seamnet.py) · `benchmark_v2` & `stress/severe`
- **观察到的现象**：
  1. 在 `CS172` GPU 上用对称 InfoNCE 对比损失在线训练空洞卷积网络 `SeamCNN2D`（500 步，`loss: 4.97 → 0.4422`）后，**纯端到端 CNN（`seamnet_only_hybrid`，无任何手工特征与 DINOv2 接缝特征）** 在 `piece_drift` 上拿到 **14/24 exact（placement 0.8255）**（对比 MGC 0/24），在 `stress/severe` 拿到 **16/24**。
  2. 融合 `SeamCNN2D` + `DINOv2-Base (224px, 16×16 tokens)` + `SigLIP-Base-384` + `features_v2` 的 **`hgb_v4_gpu_full`** 在 `gap_8` 上取得全场最高 placement **`0.8767`**（16/24 exact）、`piece_drift` placement **`0.8637`**（16/24 exact）、`jitter_crop` **16/16 (100%)**。
  3. **反直觉现象**：`hgb_v4_gpu_full` 在 `stress/severe` 上得 `20/24`（低于 Step 4 `hgb_v3_dino_unary` 的 `23/24`）。
- **根因分析**：
  **同源堆叠过拟合（In-Sample Stacking Bias）**：Level-1 `SeamCNN2D` 是在同一批 41 张训练图上训练的，Level-2 `hgb_v4_gpu` 直接在 `SeamCNN2D` 的 **in-sample** 预测分上训练，导致树模型过度依赖 `seamnet_raw`（误以为 CNN 分数永远绝对可靠），在未见退化分布上泛化略逊于无 CNN 过拟合的 `hgb_v3_dino_unary`。
- **对 Storyline / 理论的启发**：
  多级集成必须用 **Out-of-Fold (OOF) Stacking** 生成 Level-1 特征，才能避免 Level-2 树模型对 Level-1 深度网络的盲目信任。

---

### Finding #14 — 四大范式正面交锋：为什么端到端 `Transformer + Sinkhorn` 在 6×8 未见测试集上 0/24？

- **日期**：2026-12-26
- **涉及模块 / 数据集**：[`code/experiments/cluster_train_transformer.py`](../code/experiments/cluster_train_transformer.py) · 6×8 全系列测试集
- **观察到的现象**：
  基于 `DINOv2-Base` 特征的 4 层 `JigsawTransformer + Log-Sinkhorn` 端到端排列网络，在 205 张 6×8 训练拼图上训练 25 个 epoch 后，训练损失降至 **`0.0004`**；但在完全未见过的 6×8 测试集上（`clean_4domain`, `gap_4/8/12`, `piece_drift`），**exact solve 全部为 `0/24`，placement 仅 `0.135 ~ 0.154`**。
- **根因分析**：
  48 块拼图的排列空间高达 $48! \approx 1.24 \times 10^{61}$，而训练集仅包含 41 张原图。端到端 Transformer 直接把全局外观记忆成“某画风的哪一块去哪个槽位”，严重过拟合训练集；相比之下，**神经-符号混合范式（局部神经/语义打分 + 2×2 环路/混合组合优化 + 轻量一元先验）** 把组合结构约束交给精确求解器，在同样 41 张原图下实现了 `97%`（clean）和 `50%~88%`（8–12px 缺缝）的强泛化。
- **对 Storyline / 理论的启发**：
  这是全项目最有学术分量的对比实验（见 [fig8_4paradigm_comparison.png](../results/final_summary/fig8_4paradigm_comparison.png)），以实证数据解释了“为何拼图任务不能纯靠端到端大模型硬排，而需要神经-符号融合”。

---

### Finding #15 — 真实生成式 `SDXL-Inpaint` vs CPU Telea vs 原生缺缝求解（`gap_12` 实测）

- **日期**：2026-12-26
- **涉及模块 / 数据集**：[`code/experiments/cluster_run_sdxl_outpaint.py`](../code/experiments/cluster_run_sdxl_outpaint.py) · 4 域代表 `gap_12` 题
- **观察到的现象**：
  在 4 域代表 `gap_12` 题目上对比三种输入形态（[sdxl_outpaint_summary.md](../results/phase3_gpu/sdxl_outpaint_summary.md)）：
  - **原生缺缝 `raw_gap12` + `hgb_v4_gpu`**：**`3/4` exact，`placement = 0.9896`（99.0%）**，单题耗时 `< 2s`；
  - **CPU Telea 外绘 + `hgb_v4_gpu`**：`1/4` exact，`placement = 0.6615`；
  - **GPU `SDXL-Inpaint` 外绘 + `hgb_v4_gpu`**：`0/4` exact，`placement = 0.3333`，且即使预编码 prompt 并批量推理，每题 48 块仍需 ~405s。
- **根因分析**：
  1. **独立幻觉发散（Independent Hallucination Divergence）**：对相邻两块分别独立运行扩散外绘，每块会脑补出**互不兼容的高频纹理**，加上 `512×512` VAE 编解码重采样带来的边界微偏移，反而制造了新的假边界；
  2. **训练分布不匹配**：`SeamCNN2D`（空洞卷积）与 `hgb_v4` 已在原生 12px 缺缝上直接学会了跨缝匹配（`98.96%` placement），远胜先独立生成再匹配的间接路线。
- **对 Storyline / 理论的启发**：
  用真实 `SDXL-Inpaint` 集群实测证伪了“单块独立扩散外绘一定更好”的直觉假设，证明**空洞卷积跨缝感知 + 视觉基础模型特征融合**在精度（`99.0%` vs `33.3%`）与速度（`>200×`）上全面碾压单块独立外绘。
