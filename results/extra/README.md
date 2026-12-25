# Open-license extra set (24 puzzles)

数据：**8 张 Cleveland Museum of Art CC0 图像 × 3 种尺寸 = 24 题**。  
来源、作者、许可、原图 URL、SHA256 见 `../../data/open-license/sources.json`；  
生成方式与许可见 `../../data/open-license/README.md`。

## 结果（MGC / LP / learned）

| method | 4×5 exact | 6×8 exact | 8×10 exact | total | placement |
|---|---|---|---|---|---|
| L1/SSD + BB | 0/8 | 0/8 | 0/8 | 0/24 | 0.01–0.04 |
| MGC + BB | 8/8 | 8/8 | 8/8 | **24/24** | 1.00 |
| MGC pointer | 8/8 | 8/8 | 7/8 | 23/24 | 1.00（找到时） |
| MGC portfolio | 8/8 | 8/8 | 8/8 | **24/24** | 1.00 |
| LP + rounding | 7/8 | 3/8 | 2/8 | 12/24 | 0.93 / 0.51 / 0.41 |
| **Learned external** | 8/8 | 8/8 | 8/8 | **24/24** | 1.00 |

## 与原 69 题对比

| method | original 69 | extra 24 |
|---|---|---|
| L1/SSD + BB | 0/69 | 0/24 |
| MGC + BB | 39/69 | 24/24 |
| MGC pointer | 58/69 | 23/24 |
| MGC portfolio | 65/69 | 24/24 |
| LP + rounding | 27/69 | 12/24 |
| Learned | 69/69 (OOF) | 24/24 (external) |

## 代表性重建

![representative](representative_reconstructions.png)

- 4×5：Bellows《Stag at Sharkey's》（action / painting）
- 6×8：Dürer《Melencolia I》（print / line-art）
- 8×10：Watkins《Bridal Veil, Yosemite》（photograph / landscape）
- 均为 MGC portfolio，placement=1.00，neighbor=1.00/1.00。

## 观察

1. 新数据上 MGC portfolio 与 learned 都是 24/24 exact：说明 learned 模型（只在原 23 张 Met 图上训练）**没有过拟合原数据**，能迁移到 Cleveland 的不同媒介。
2. 但 extra 集对 MGC 也更容易（24/24），因此它**不能区分** MGC 与 learned；真正的区分仍在原 69 题的 4 个 flat/medium 失败上。
3. LP 仍然主要死于 6×8/8×10 的取整塌缩（12/24），与尺寸/方法有关，不是单纯内容难度。
4. 8×10 的 pointer 有 1 题无解（155859_8x10），但 portfolio 的 BB/beam 回退补上了。

## 复现

```bash
cd code
python experiments/build_open_license.py
python -m jigsaw.cli --data-root ../data/open-license/generated \
  run-suite --methods l1_bb,mgc_bb,mgc_pointer,mgc_portfolio,lp --out ../results/extra
python -m jigsaw.cli --data-root ../data/open-license/generated \
  run-suite --methods learned --model ../results/learned_model.joblib --out ../results/extra_learned
python experiments/make_extra_gallery.py
```
