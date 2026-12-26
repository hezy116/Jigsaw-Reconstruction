# 项目 Storyline 与展示叙事设计（Storyline & Narrative Design）

> **核心标题建议**：
> **《从“像素接缝对齐”到“神经-符号语义重建”：面向物理缺缝、独立漂移与真实歧义的自动拼图系统》**
> *From Local Pixel Continuity to Neuro-Symbolic Semantic Reconstruction: Solving Real-World Jigsaw Breakdowns*

---

## 1. 为什么原项目“不够打动人”，新 Storyline 如何破局？

- **旧叙事的痛点**：在干净的博物馆画作上，经典 MGC + 简单表格模型已经接近 100%（原 69 题 69/69、扩充 24 题 24/24）。继续堆砌无意义的数据划分或人工 2×2 复制粘贴纹理，读者会质疑“**这只是在刷玩具题，现实中到底有什么用？**”。
- **新 Storyline 的核心科学问题**：
  > **为什么在 Clean 基准上达到 100% 的拼图算法，一旦进入真实世界的碎片复原场景（考古壁画、撕碎历史文档、独立扫描照片），会瞬间崩塌？**

我们将真实世界的碎片复原提炼为 **局部连续性的三大崩塌机制（The Three Breakdowns of Local Continuity）**：
1. **物理缺缝崩塌（Physical Gap / Erosion）**：碎片边缘磨损或撕裂导致相邻块间丢失 $4\sim 12\text{ px}$，基于 1px 像素连续性的经典算法发生相变式雪崩；
2. **独立成像漂移（Per-Piece Photometric Drift）**：碎片往往在不同光照、曝光、白平衡下分别采集，跨缝颜色和梯度跳变彻底击穿 MGC；
3. **结构重复与平移对称歧义（Real-World Repetition & Global Symmetry）**：真实建筑立面、手稿版面与暗边框导致局部最优边多解，纯二元优化甚至会主动把高细节切缝推到画外、诱发“整幅循环移位”。

---

## 2. 四层递进式方法论与全量实验演进表

整个项目的方法设计不再是零散的 M1–M9，而是逻辑严密的**四代范式跃迁**：

| 演进代际 | 核心方法 | 解决什么科学瓶颈 | 代表性实测战绩 |
|---|---|---|---|
| **Gen 1：1px 像素基线** | L1/SSD、修复后的 MGC + Portfolio (`compat.py`, `improve.py`) | 验证传统像素/梯度匹配在干净无缺缝时的上限，并揭示“原始 MGC 求和诱发循环移位”的数学根因 | `clean_4domain` 66/72；但 `gap_4` 暴跌至 **2/24 (8.3%)**，`gap_8` **0/24**，`piece_drift` **0/24** |
| **Gen 2：多尺度几何 + 拓扑优化** | `features_v2.py`（线性跨缝外推 + Lab/Z-score + Sobel/FFT + Sinkhorn + 难负例 HGB）+ `global_opt.py`（2×2 环路锚定 + IRLS-LP + 尺度不变循环移位） | 推迟物理缺缝相变临界点，抗独立光度漂移，并以稀疏图 IRLS-LP（`top_k=2`）解决连续松弛塌缩 | `stress/severe` 从 12/24 升至 **20/24**（8×10 从 0/8→5/8）；`gap_4` **19/24 (79.2%)**；`piece_drift` **15/24**；`jitter_crop` **16/16 (100%)**；`shred_strip` **31/32 (96.9%)** |
| **Gen 3：视觉基础模型赋能（VFM）** | `vfm_dinov2.py`：DINOv2 密集跨缝语义特征 + **一元绝对位置先验 $U(i,r,c)$** | 弥补纯局部外推在 8–12px 大缺缝上的非线性语义断层，并用一元势能打破平移对称性 | `stress/severe` **23/24 (95.8%)**；`gap_8` **17/24 (70.8%)**；`gap_12` **12/24 (50.0%, placement 0.7665)**；`piece_drift` **17/24 (70.8%)** |
| **Gen 4：神经-符号 VLM 仲裁、GPU SeamNet 与范式对决** | `vlm_arbiter.py`（AUROC=0.944 门控 + DeepSeek Vision 坏缝惩罚重搜）+ 集群 `SeamCNN2D` + `DINOv2-Base/SigLIP`（`hgb_v4_gpu_full`）+ 端到端 `Transformer+Sinkhorn` & `SDXL-Inpaint` 实证对比 | 以 GPU 空洞卷积跨缝网络与四大范式对决证明神经-符号混合架构在精度与泛化上的绝对优势，并证伪独立扩散外绘与纯端到端排列 | `hgb_v4_gpu_full` 在 `gap_8` 达 **87.67%** placement、`piece_drift` **86.37%**；DeepSeek VLM 将 `gap_12` 推至 **13/24 (54.2%)**；而端到端 `Transformer+Sinkhorn` 仅 **0/24 (~15%)**、`SDXL-Inpaint` 外绘仅 **33.3%**（对比原生 `99.0%`） |

---

## 2.5 四大范式正面交锋（6×8 网格总表，详见 `fig8_4paradigm_comparison.png`）

| 范式 | 代表方法 | `clean (6x8)` | `gap_4` | `gap_8` | `gap_12` | `piece_drift` | 核心结论 |
|---|---|---|---|---|---|---|---|
| **1. 经典局部几何** | `mgc_portfolio_v2` | 91.7% (全尺寸) | 8.3% exact / 45.8% pl | 0% / 16.2% | 0% / 12.9% | 0% / 9.3% | 缺缝与漂移下彻底崩溃 |
| **2. 多尺度 ML + 拓扑** | `hgb_v2_hybrid` | **97.2%** (全尺寸) | **79.2%** / 86.5% | 58.3% / 73.5% | 29.2% / 39.8% | 62.5% / 73.3% | 推迟相变点，2×2 环路稳住局部 |
| **3. 纯端到端神经排列** | `transformer_sinkhorn` | 0% / 15.3% | 0% / 15.4% | 0% / 14.1% | 0% / 14.4% | 0% / 13.5% | 训练集 loss=0.0004 但严重过拟合 |
| **4. 神经-符号混合 (CPU/GPU)** | `hgb_v3_dino_unary` / `hgb_v4_gpu` | **97.2%** | **79.2% / 96.1%** | **70.8% / 87.7%** | **54.2% (VLM) / 76.7%** | **70.8% / 86.4%** | 唯一兼顾小样本泛化、大缺缝语义与精确组合优化的范式 |

---

## 3. 报告（≤5 页）与现场展示（10 页 PPT）结构建议

### 5 页课程/技术报告结构映射
1. **Page 1 · 引言与问题重定义**：提出“三大崩塌机制”，展示从 31 张画作扩展到 **4 域真实世界基准（Art / Architecture / Document / Natural）+ 5 轴评测**的动机。
2. **Page 2 · 核心发现与基线诊断（串联 `insights_log.md` #01–#04）**：讲清 MGC 反向符号 Bug、为什么原始 MGC 总和会诱发循环移位（`435617_4x5` 真值 0.214 > 错图 0.146）、以及 IRLS-LP 的过约束塌缩（#07）。
3. **Page 3 · 方法架构：局部外推 → 拓扑优化 → DINOv2 一元先验**：给出端到端公式 $E(\pi) = \sum C_{\text{hybrid}} + \lambda \sum U(i,r,c)$ 与三项消融（`dino_only` 18/72 vs `hgb_v2` 70/72 vs `hgb_v3+unary`）。
4. **Page 4 · 主实验结果与相变曲线**：放入核心图表：
   - 图 1：[fig1_gap_phase_transition.png](../results/final_summary/fig1_gap_phase_transition.png)（Gap 0→12px 相变曲线）
   - 图 2：[fig2_suite_evolution.png](../results/final_summary/fig2_suite_evolution.png)（多场景演进柱状图）
   - 表：跨域零样本迁移（仅 Art 训练在 Document 18/18、Architecture 16/18、Natural 17/18）。
5. **Page 5 · 神经-符号 VLM 仲裁、Outpainting 反思与局限**：
   - 图 3：[fig3_uncertainty_calibration.png](../results/final_summary/fig3_uncertainty_calibration.png)（AUROC=0.9436）
   - 图 4、6、7、8：[fig4_vlm_pareto.png](../results/final_summary/fig4_vlm_pareto.png)、[fig6_vlm_rescues.jpg](../results/final_summary/fig6_vlm_rescues.jpg)、[fig7_gpu_sdxl_outpaint_demo.png](../results/final_summary/fig7_gpu_sdxl_outpaint_demo.png)、[fig8_4paradigm_comparison.png](../results/final_summary/fig8_4paradigm_comparison.png)
   - 诚实讨论：VLM 在小图拼版上的幻觉误判（Finding #11）、端到端 Transformer 过拟合（#14）、以及真实 `SDXL-Inpaint` 独立外绘因高频纹理发散反而不如空洞卷积跨缝匹配（#15）。

### 10 页答辩 / Showcase 演讲节奏（5 分钟高燃版）
- **Slide 1**：Hook — “如果拼图碎边磨损了 12 个像素，或者每块是在不同灯光下拍的，100% 准的算法会发生什么？”
- **Slide 2**：真实场景重构 — 展示 4 域真实数据（建筑窗户、古籍手稿、油画、自然风光）与 5 大物理退化。
- **Slide 3**：反直觉数学发现 — 展示“为什么 MGC 会故意把黑框卷进画内”（Finding #01）+ 尺度不变修复。
- **Slide 4**：传统极限 — 展示 Gap-Aware 外推 + Sinkhorn + 2×2 环路锚定如何把 `stress/severe` 从 12/24 拉到 20/24、`piece_drift` 从 0/24 拉到 15/24。
- **Slide 5**：DINOv2 破局 — 展示 `dino_only` 为什么不行（#09），而融合后 + 一元位置先验 $U(i,r,c)$（#10）如何把 `severe` 推到 **23/24 (95.8%)**、`gap_12` 推到 **50%**。
- **Slide 6**：核心视觉王牌 — 展示 **Gap Phase-Transition 相变曲线**（一条图讲透整个项目的技术含金量）。
- **Slide 7**：Agent 级创新 — Uncertainty-Gated DeepSeek VLM 仲裁闭环（0.944 AUROC 门控 + 真实救援案例对比）。
- **Slide 8**：前瞻探索 — Outpaint-then-Match（$O(N^2) \to O(N)$）视觉示例与 CPU vs Diffusion 洞见。
- **Slide 9**：跨域泛化 — 只看油画训练，零样本拼出 18/18 古籍手稿与 16/18 建筑立面。
- **Slide 10**：总结与未来展望 — 完整方法论金字塔 + 致谢。
