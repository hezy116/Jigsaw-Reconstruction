# 实验日志

一行一次运行：日期 · 方法 · 参数 · 结果摘要 · 结论/异常。

| 日期 | 方法 | 参数 | 结果 | 结论 |
|---|---|---|---|---|
| 2026-12-09 | E0 数据/评测 | oracle / random | oracle=100%；random≈1/N；15 个测试通过 | 基础设施可信 |
| 2026-12-09 | MGC 兼容性 | k=1, ε=1e-4 | 真相邻 top-1：H 99.06%，V 99.65%；4×5 单题 100% | MGC 是有效信号；L1/SSD 接近随机 |
| 2026-12-09 | M1 L1+BB | k=1 | placement 0.024/0.015/0.013；exact 0/69 | 原始像素差无效，负基线 |
| 2026-12-09 | M2 MGC+BB | k=1, ε=1e-4 | placement 0.650/0.510/0.611；exact 39/69 | 相对邻接好，绝对位置差 |
| 2026-12-09 | M3 MGC pointer | 全 seed，严格双指针 | 58/69 exact；返回网格时 100% 精度 | 网格约束挡住假边界边 |
| 2026-12-09 | M4 MGC portfolio | pointer→BB/beam，按违例数选 | 65/69 exact；4 例失败均为 medium/flat | 残余失败是循环列错位 |
| 2026-12-09 | 消融：M2 + 局部搜索 | 2-swap/2×2/3-cycle，20 轮 | exact 仍 39/69；neighbor 略降 | 代理目标与真值不一致，局部搜索不稳定 |
| 2026-12-09 | M5 LP | top-k=3，HiGHS，Hungarian | 4×5 20/23 exact；6×8 6/23；8×10 1/23 | 小规模可用，大规模取整塌缩 |
| 2026-12-09 | M5b 4×5 MILP | 10 s 上限 | 3/3 超时，gap=1.0，placement≤0.1 | 完整 QAP MILP 不可行，不作为主线 |
| 2026-12-09 | M6 Learned-HGB | 18 特征，5-fold by object_id | pair top-1 99.13%/99.76%；learned-only+BB **69/69 exact** | 学习型抑制假边；4 个 fold seed 复跑均 69/69 |
| 2026-12-09 | M6 融合消融 | α=0/0.25/0.5/0.75/1.0 | α=0 最好；融合反而下降 | 强 baseline 不应盲目 rank 融合 |
| 2026-12-09 | 开放授权扩展集 | 8 张 Cleveland CC0 × 3 尺寸 | 24 题；全部 tiling 逐像素一致；sources.json 记录来源/许可/SHA256 | 课程要求的扩充数据已完成 |
| 2026-12-09 | 扩展集评测 | MGC portfolio / LP / learned external | MGC 24/24；learned 24/24；LP 12/24；L1 0/24 | learned 跨机构/媒介泛化；extra 对 MGC 也更容易 |
| 2026-12-09 | 图像分类与难度 | scene / medium / regime | regime 比语义场景更能解释 MGC 失败；LP print 1/6 | 失败分层完成，见 image_taxonomy.md |
| 2026-12-23 | 压力数据 | corruptions 5 档 / large / repeated | 各 24 / 18 / 18 题；由 CC0 原图派生，坐标保留 | 复杂度基准建立 |
| 2026-12-23 | 压力集 baseline | M1/M2/M4/M6 | clean 24/15/22/24；severe 0/1/4/3；repeated 0/0/0/1 | 现有方法不再满分 |
| 2026-12-23 | M7 退化增强 | 23 张训练图 × 5 版本 | severe 3→9；large 17→18；mild/medium/low 23 | 退化增强有效 |
| 2026-12-23 | M8 多视角集成 | raw+blur+bilateral rank avg | mild/medium/low/large 满分；severe 11 | 集成进一步稳定 |
| 2026-12-23 | M9 ensemble+portfolio | severe | 11→12/24 | 搜索小幅增益 |
| 2026-12-23 | 失败图 | 按方法、干净预测 | `results/stress_failures/<suite>/<method>/sheet.jpg` | 无红绿线、按方法分类 |
| 2026-12-25 | 仓库整理 | 压缩失败图、清理临时目录、重写 README | 文档/数据划分/结果索引统一 | 准备发布 GitHub |
