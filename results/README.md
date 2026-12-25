# results/

| 路径 | 内容 |
|---|---|
| `runs.csv` / `summary.csv` / `summary.md` | 原 69 题：经典方法逐题结果、按尺寸汇总、learned OOF、非 exact 列表 |
| `learned_oof.csv` / `learned_summary.json` | learned-only 与融合 α 的 OOF 逐题结果 / pair 指标 |
| `learned_model.joblib` | `cli train` 用全部 23 张原图训练的部署模型（不用于报告分数） |
| `extra/` | 8 张 Cleveland CC0 → 24 题的结果、代表重建、来源/许可说明 |
| `extra_learned/` | 原 Met 训练的 learned 模型在扩充 24 题上的 external 测试结果 |
| `stress/` | 压力集 baseline 结果（corruptions 5 档、large、repeated） |
| `stress_robust/` | 退化增强 HGB、多视角 ensemble、ensemble+portfolio 的结果与模型 |
| `stress_preprocess/` | severe 上 MGC 的预处理/TTA 消融 |
| `stress_failures/<suite>/<method>/` | 按方法分类的干净失败预测图（`sheet.jpg`、`<pid>_pred.jpg`）与 README |
| `gallery/` | 原数据集图集：问题碎片、成功/失败、场景分类 |
| `figures/` | 报告图：exact、placement、runtime、content、difficulty_by_regime |
| `image_taxonomy.csv/.md` | 语义场景 / 媒介 / 计算 regime 的难度分析 |

说明：

- `run-suite` 会在 `<out>/predictions/<method>/<puzzle>.json` 写逐题预测；多数预测文件不纳入 git，可重跑脚本生成。
- 所有 runtime 为 CPU 单进程计时；`mgc_pointer` 的 placement 均值只对“找到网格”的题计算。
- 学习型报告数字只用 grouped OOF；`learned_model.joblib` 不能用于报告分数。
- 完整方法与结果说明见 `../experiments/methods_and_splits_guide.md` 与 `../experiments/complexity_benchmark.md`。
