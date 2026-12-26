# CS182 Problem #2 · Automatic Jigsaw Reconstruction

> 自动拼图重建：给定打乱顺序、保持原朝向的画作碎片和网格尺寸，恢复每块碎片的 `(row, col)` 并拼回整幅图像。
> Python 3.10 · CPU-only · scikit-learn / OpenCV / SciPy · 21 个单元测试。

本项目是 CS182 Introduction to Machine Learning（Fall 2026）课程项目 #2。代码、压力数据集、15 份划分清单、实验记录、结果图与展示页都在本仓库；大体积原始/生成数据通过 `.gitignore` 排除，可按下文脚本重建。

---

## 1. 目前进度（2026-12-26）

- **v2 神经-符号全面升级（2026-12-26）**：
  - **4 域真实基准（`data/benchmark_v2/`）**：覆盖 `art` / `architecture` / `document` / `natural` 四大真实场景，新增物理缺缝阶梯（`gap_0`–`gap_12` px）、独立碎片光度漂移（`piece_drift`）、撕纸条切分（`shred_strip`）与裁切抖动（`jitter_crop`）。
  - **多尺度几何 + 拓扑优化 + VFM/VLM/GPU 突破**：
    - `stress/severe` 从 12/24（8×10 0/8）提升至 **23/24 (95.8%, placement 98.5%)**；
    - `gap_4` **19/24 (pl 96.1%)**、`gap_8` **17/24 (pl 87.7% with GPU)**、`gap_12` **13/24 (54.2% with DeepSeek VLM)**、`piece_drift` **17/24 (pl 87.5%)**、`jitter_crop` **16/16 (100%)**、`shred_strip` **31/32 (96.9%)**；
    - 集群 `CS172` GPU 完成 `SeamCNN2D` + `DINOv2-Base/SigLIP`、端到端 `Transformer+Sinkhorn`（0/24 实证对比）与 `SDXL-Inpaint` 外绘实测；
    - 31 个 pytest 单元测试全部通过。
  - **核心总结与叙事文档**：[`results/final_summary/master_summary.md`](results/final_summary/master_summary.md)、[`experiments/insights_log.md`](experiments/insights_log.md)（Finding #01–#15）、[`experiments/storyline_design.md`](experiments/storyline_design.md)。
- **基础流程**：生成器、solver CLI、评测器（placement / neighbor / exact / runtime）、学习模型训练与推理全部完成。
- **原课程 69 题**（23 Met 图 × 3 尺寸）：学习型 M6（Learned-HGB）OOF **69/69 exact**；经典最优 M4（MGC portfolio）**65/69**。
- **开放授权扩充 24 题**（8 Cleveland CC0 图 × 3 尺寸）：M4 **24/24**，M6 external **24/24**；来源/许可/SHA256 已记录。
- **复杂度基准**：新增退化（corruptions：clean/mild/medium/severe/low_contrast）、大网格 large（6×14/10×12/12×16）、重复纹理 repeated 三套压力数据；现有方法不再满分（severe 3/24、repeated 1/18），说明复杂度有效。
- **改进方法**：退化增强 HGB（M7）+ 多视角 rank 集成（M8）+ portfolio 搜索（M9）；mild/medium/low_contrast/large 回到满分，severe 从 3/24 提升到 **12/24**；repeated 仍是 0/18 的硬失败。
- **数据划分**：15 份冻结 JSON（`data/splits/`），含 object-disjoint 与 controlled-shift；有防泄漏校验与 SHA256 清单。
- **可视化与失败案例**：交互展示页（`showcase/`）、图集（`results/gallery/`）、按方法分类的干净失败预测图（`results/stress_failures/<suite>/<method>/sheet.jpg`）。
- **Git**：已初始化并管理；最新工作树在 `main` 上。

---

## 2. 方法总览

| ID | 方法 | 一句话原理 | 原 69 | 扩充 24 |
|---|---|---|---:|---:|
| **M1** | L1/SSD + BB | 直接比较相邻边界像素差 + best-buddy 装配 | 0 | 0 |
| **M2** | MGC + BB | 跨缝梯度连续性（MGC）+ 互惠最优装配 | 39 | 24 |
| **M3** | MGC pointer | 网格约束下传播最优右/下指针 | 58 | 23 |
| **M4** | MGC portfolio | M3 优先，无解回退 BB/beam | **65** | **24** |
| **M5** | LP + rounding | 连续位置 LP + Hungarian 取整 | 27 | 12 |
| **M6** | Learned-HGB | 18 维边界特征 + HGB；learned 分数接 BB | **69** (OOF) | **24** (external) |
| **M7** | Learned-HGB-Aug | M6 用 clean + 4 档退化增强重训 | — | — |
| **M8** | M7 + Ensemble | M7 在 raw / blur / bilateral 三视角 rank 平均 | — | — |
| **M9** | M8 + Portfolio 搜索 | M8 代价再接 pointer/beam 搜索 | — | — |

> 原课程/扩充 24 题：表中为 **exact solves**。M3/M5 未在压力集上重复跑（M3 已包含在 M4 回退里；M5 已知大网格取整塌缩）。

### 压力测试结果（exact / 总题数）

| 方法 | clean 24 | mild 24 | medium 24 | severe 24 | low_contrast 24 | large 18 | repeated 18 |
|---|---:|---:|---:|---:|---:|---:|---:|
| M1 L1/SSD+BB | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| M2 MGC+BB | 15 | 6 | 5 | 1 | 4 | 7 | 0 |
| M4 MGC portfolio | 22 | 15 | 13 | 4 | 13 | 11 | 0 |
| M6 Learned-HGB | **24** | 20 | 17 | 3 | 22 | 17 | 1 |
| M7 Learned-HGB-Aug | **24** | 23 | 23 | 9 | 23 | **18** | 0 |
| M8 M7+Ensemble | **24** | **24** | **24** | **11** | **24** | **18** | 0 |
| M9 M8+Portfolio | — | — | — | **12** | — | — | — |

完整指标、每方法原理、失败分析与复现命令见：

- [`experiments/methods_and_splits_guide.md`](experiments/methods_and_splits_guide.md)：从零讲解每种方法原理 + 15 种划分
- [`experiments/complexity_benchmark.md`](experiments/complexity_benchmark.md)：压力数据集、统一结果表、改进与失败案例
- [`results/README.md`](results/README.md)：结果文件索引

---

## 3. 数据与划分

### 数据集

| 数据集 | 来源 | 规模 |
|---|---|---:|
| 原 69 题 | 23 张 Met CC0 图 × (4×5, 6×8, 8×10) | 69 |
| 扩充 24 题 | 8 张 Cleveland CC0 图 × 3 尺寸 | 24 |
| corruptions | 8 图 × 3 尺寸：clean / mild / medium / severe / low_contrast | 24 × 5 |
| large | 6 图 × (6×14, 10×12, 12×16) | 18 |
| repeated | 6 图 × 3 尺寸，2×2 重复纹理合成 | 18 |

- 原课程数据放在相对路径 `../project-data/02-jigsaw/generated/`（不随仓库分发）。
- 扩充数据来源/许可见 [`data/open-license/sources.json`](data/open-license/sources.json) 与 [`data/open-license/README.md`](data/open-license/README.md)。
- 压力数据由 `python experiments/build_stress_datasets.py` 生成（`data/stress/` 已 gitignore）。
- 所有生成题保留打乱前坐标：`ground_truth.csv` + 每题 `manifest.json`。
- solver 只读碎片 + `(R,C)`；reference / ground truth 仅评测使用。

### 划分（`data/splits/`）

共 15 份冻结 JSON；**严格按 `object_id` 分组**（同一张画的 3 个尺寸同组）：

- **object-disjoint（11 份，可报泛化）**：IID 5-fold（original23 / combined31）、sealed 5、LOSO 23 折、nested 5×4 CV、low-data 学习曲线、Met↔Cleveland 域迁移、content non-flat↔flat、painting→print/drawing/photo 媒介迁移。
- **controlled-shift（4 份，只测鲁棒性，不代表未见原图泛化）**：size shift official（4×5+6×8→8×10）、size shift large（→6×14/10×12/12×16）、corruption shift（clean→4 档退化）、repeated texture shift（clean→repeated）。

逐条说明见 [`data/splits/README.md`](data/splits/README.md) 和 `experiments/methods_and_splits_guide.md`。校验代码在 `code/jigsaw/splits.py`；清单 SHA256 在 `data/splits/splits_manifest.json`。

---

## 4. 仓库结构

```text
jigsaw-project/
├── README.md
├── code/
│   ├── jigsaw/                 # 核心包
│   │   ├── io.py, metrics.py, evaluate.py
│   │   ├── compat.py           # L1/SSD/MGC
│   │   ├── assemble.py         # greedy / best-buddy / pointer / beam / portfolio
│   │   ├── improve.py          # 2-swap / 2×2 / 3-cycle
│   │   ├── lp_solver.py        # LP + 4×5 MILP
│   │   ├── learned.py          # 18 维特征 + HGB + OOF
│   │   ├── generator.py        # 可复现拼图生成器
│   │   ├── stress.py           # 退化 / 大网格 / 重复纹理数据构建
│   │   ├── robust.py           # 预处理与多视角 TTA
│   │   ├── splits.py           # 划分读取与防泄漏校验
│   │   ├── cli.py              # solve / eval / run-suite / train / generate
│   │   └── tests/              # 21 个 pytest
│   ├── requirements.txt
│   └── experiments/            # 全量实验与可视化脚本
├── data/
│   ├── image_labels.json       # 场景/媒介粗标签（仅分析）
│   ├── open-license/           # sources.json + 元数据 + README（raw/generated gitignore）
│   ├── splits/                 # 15 份划分 JSON + README + manifest
│   └── stress/                 # 压力数据（gitignore，可重建）
├── experiments/
│   ├── methods_and_splits_guide.md
│   ├── complexity_benchmark.md
│   ├── methods/                # 早期单方法记录（原 69 题）
│   └── log.md
├── results/
│   ├── summary.md, runs.csv, learned_oof.csv, ...
│   ├── extra/, stress/, stress_robust/, stress_preprocess/
│   ├── stress_failures/<suite>/<method>/sheet.jpg   # 按方法干净失败图
│   ├── gallery/, figures/
│   └── README.md
├── showcase/                   # 展示页 index.html / standalone / PDF / assets
└── notes/                      # 课程要求、方法调研、实验计划
```

---

## 5. 快速开始

```bash
cd code
pip install -r requirements.txt
python -m pytest jigsaw/tests -q

# 单题求解（--render 输出拼合图）
python -m jigsaw.cli solve --puzzle 435617_4x5 --method mgc_portfolio --render

# 学习方法：训练部署模型（23 张原图），再求解
python -m jigsaw.cli train --model ../results/learned_model.joblib
python -m jigsaw.cli solve --puzzle 435617_8x10 --method learned \
  --model ../results/learned_model.joblib
```

### 重建数据与复现复杂实验

```bash
cd code
# 1) 扩充数据：下载 Cleveland CC0 原图 → 生成 24 题（需课程 raw 数据已存在）
python experiments/download_open_license.py
python experiments/build_open_license.py

# 2) 压力数据与划分
python experiments/build_stress_datasets.py
python experiments/make_complex_splits.py

# 3) 压力集 baseline 与改进模型
python experiments/train_robust_learned.py
python experiments/run_robust_ensemble.py
python experiments/run_robust_ensemble.py --suites corruptions/severe \
  --search portfolio --tag ensemble_portfolio_severe

# 4) 失败案例图（按方法、干净预测、无红绿线）
python experiments/make_failure_sheets.py
```

> 需要的课程原数据路径：`../project-data/02-jigsaw/generated/`（题面数据）与其 `raw/`。本仓库不重复分发课程数据；CC0 来源与许可见 `data/open-license/sources.json` 和 `project-data/02-jigsaw/sources.json`。

---

## 6. 展示与失败案例

- **展示页**：[`showcase/README.md`](showcase/README.md)
  - `showcase/index.html`（交互，需要 `assets/`）
  - `showcase/showcase_standalone.html`（单文件，可发给别人直接打开）
  - `showcase/自动拼图重建.pdf`（3 页 PDF）
- **直观图集**：`results/gallery/`（问题碎片、成功/失败、场景分类）
- **按方法失败图**：`results/stress_failures/<suite>/<method>/sheet.jpg`
  - 每行左 Reference（干净）、右 Failed prediction（**干净预测，无红绿线**）
  - 覆盖 severe（mgc_bb / mgc_portfolio / learned / robust_ensemble_portfolio）、repeated（前三个）、large（前三个）
- **结果图**：`results/figures/`（exact、placement、runtime、content、difficulty_by_regime）

指标定义：placement = 正确绝对位置比例；neighbor = 真值相邻对仍同方向相邻比例（h/v 分开）；exact = 整题全对（全或无）；runtime = 单题耗时。

---

## 7. 局限与下一步

- **当前硬失败**：severe 的 8×10 仍 0/8；repeated 仍 0/18（近重复碎片导致局部多解）；原 MGC 还有循环列错位。
- **原因**：局部兼容性无全局语义；模型是小型表格 HGB + 手工 18 维特征；全局搜索仍是启发式；训练数据仅 23 张原图。
- **下一步方向**：更强全局搜索/loop 约束/ILP；DINOv2/CLIP 等视觉基础特征与自监督预训练；重复纹理专项与 hard-negative；多模态 LLM/VLM 只对低置信候选做重排/验证；扩散先验；conformal 不确定性/级联。

更详细的方法原理、数据集定义与 15 份划分逐条说明见 [`experiments/methods_and_splits_guide.md`](experiments/methods_and_splits_guide.md)。
