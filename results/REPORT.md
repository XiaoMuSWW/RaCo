# RaCo 性能复测报告

日期：2026-12-11（Asia/Shanghai）。Fork：[XiaoMuSWW/RaCo](https://github.com/XiaoMuSWW/RaCo)。

使用官方发布权重对 HPatches 全部 540 对图像、20 场景的 740 个旋转图像对、排序模块和推理耗时进行了实测。以下是独立实现的论文设置复测，不是作者原始评测代码的逐位复现，也不覆盖论文所有实验。

主要发现：HPatches 的 1px/3px 重复率为 33.56% / 57.21%，接近论文的 33.9% / 58.5%；128 点预算下 ranker 将 3px 重复率从 46.26% 提升至 53.37%。1024 点旋转测试低于论文。按论文设定改用 200 点后，1/2/3px AUC 为 73.92% / 80.46% / 81.66%，相对论文为 +2.42 / +2.16 / +2.16 个百分点。完整模型耗时明显高于仅检测器，需要按应用是否使用两个附加 head 选择计时口径。

## 环境

- 源码 commit：`ee06fa68dbb20303f334fbc257dad71d4149603b`。
- GPU：NVIDIA GeForce RTX 4060 Laptop GPU（8GB），CPU：Intel Core i7-14700HX，Windows 11。
- Python：3.12.16；PyTorch：2.5.1+cu121；CUDA runtime：12.1；OpenCV：5.1.0；NumPy：2.5.4。
- batch=1、FP32、1024 个关键点，seed=2026，cuDNN benchmark=True（固定 seed 不保证所有 CUDA 操作逐位确定）。
- 官方 `raco.pth` SHA256：`79f0d862bb41abedd8dda33a9b0120f4dcd619c43a90398175bad1a019192e3a`。
- 完整包版本：[pip-freeze.txt](pip-freeze.txt)。

## 旋转鲁棒性

论文 Table 3 与本次旋转重复率 AUC（角度归一化后积分，百分比；差值单位为百分点）：

| 阈值 | 论文 | 本次 | 差值 |
|---|---:|---:|---:|
| 1px | 71.5 | 58.09 | -13.41 |
| 2px | 78.3 | 70.81 | -7.49 |
| 3px | 79.5 | 74.89 | -4.61 |

实际完成 740 对。选用排序后的前 20 个合格场景的参考帧；512×512，0–360°、10° 步长，每对独立噪声 σ=10/255。论文 §4.3 使用 200 个关键点，本表使用 1024 个点，两者预算不同。精确选图清单和随机种子也可能不同。200 点实验见 results/rotation200/。选图清单见 `summary.json`。

## HPatches 真值对应评测

108 序列、540 对图像，短边 640，双向几何 mutual nearest neighbors。对应论文 Table 1 的关键点评估，而非 README 的 LightGlue+ 匹配表格。

| 指标 | 论文 | 本次 |
|---|---:|---:|
| 平均对应数 @3px | 544 | 535.67 |
| 重复率 @1px (%) | 33.9 | 33.56 |
| 重复率 @3px (%) | 58.5 | 57.21 |
| 定位误差 (px) | 0.98 | 0.999 |

另外计算的 OpenCV 非 RANSAC 单应拟合 AUC @1/3/5px 为 **39.42 / 72.48 / 82.45%**。它使用真值对应及 OpenCV 的 DLT 初始化/精化，与论文使用 PoseLib DLT 不同，因此单独列出，不能用于声称复现了论文的单应估计 AUC。

## 排序消融

同一组 1024 个检测点，按两种分数截取预算；表中为重复率 @3px (%)：

| 预算 | detector score | ranker score |
|---:|---:|---:|
| 128 | 46.26 | 53.37 |
| 256 | 51.51 | 54.84 |
| 512 | 55.20 | 56.33 |
| 1024 | 57.21 | 57.21 |

1024 点时两种排序的集合完全相同，可作为实现一致性检查；小预算的结果反映 ranker 的筛选作用。

## 推理耗时

512×512 GPU 输入，20 次预热、100 次测量，每次 CUDA 同步；不包含图像读取、CPU→GPU 传输或匹配。

| 模式 | 平均 ms | 中位数 ms | P95 ms | 峰值 PyTorch 显存 MiB |
|---|---:|---:|---:|---:|
| detector_only | 6.04 | 5.78 | 7.23 | 307.1 |
| all_heads | 24.52 | 24.72 | 26.54 | 609.6 |

论文 Table 3 报告 RaCo 为 4.8ms，但未提供足够信息确认与本次所有计时细节一致；硬件和启用的 heads 也影响耗时。检测器和完整模型的耗时应分别使用。

## 数值与协议检查

- 全部 HPatches 模型输出有限：**True**；最小协方差特征值：**0.0102033**。这只验证数值有效性，不代表协方差已校准。
- 3 项几何检查通过：已知平移、共视区域分母、180° 旋转可逆性。
- 额外用无噪声 180° 图像对检查模型坐标，保留模型返回的 +0.5 修正。开发中额外减半像素的版本被舍弃，最终准确率结果均由修正后的脚本重新生成。

![旋转与排序结果](performance.png)

## 复现与限制

命令：`python benchmarks/evaluate.py --mode all`，随后 `python benchmarks/summarize.py`。协议细节见 [benchmarks/README.md](../benchmarks/README.md)；原始结果：[summary.json](summary.json)、[rotation.csv](rotation.csv)、[hpatches.csv](hpatches.csv)、[ranking.csv](ranking.csv)。

上游 README 链接的 Glue Factory `docs/raco.md` 检查时返回 404，当前 checkout 未找到 RaCo 专用配置。本次采用独立评测实现，插值、共视判断、坐标约定、统计聚合或选图差异均可能影响数字；不通过调整参数使结果贴近论文。

尚未复测 MegaDepth1800、ETH3D、DNIM、ETH3D 三角化/协方差标定、重新训练。LightGlue+ 补充实验见 [逐项记录](ADDITIONAL.md)。不能将本次结果解释为这些实验的复现结论。

参考：[论文正文与附录](https://arxiv.org/html/2602.15755v1)、[官方 RaCo](https://github.com/cvg/RaCo)、[Glue Factory HPatches 加载器](https://github.com/cvg/glue-factory/blob/2d17e3b3bd7d30f0c828d4c4d3eac4ecefbf283d/gluefactory/datasets/hpatches.py)、[HPatches 数据说明](https://github.com/hpatches/hpatches-dataset)。
