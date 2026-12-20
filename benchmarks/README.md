# RaCo 论文性能复测

论文：[RaCo, arXiv:2602.15755v1](https://arxiv.org/html/2602.15755v1)，重点复测 §4.2–4.4、附录 B/C。使用发布权重，不重新训练。

## 安装和数据

需要支持 CUDA 的 PyTorch、torchvision、numpy、opencv-python、matplotlib。
在仓库根目录执行 `pip install -e .`；本次复用已有的 conda `torchs` 环境，完整包版本见 `results/pip-freeze.txt`。

下载 [HPatches 完整图像序列 ZIP](https://huggingface.co/datasets/vbalnt/hpatches/resolve/main/hpatches-sequences-release.zip)，解压到 `data/`，使 `data/hpatches-sequences-release/i_ajuntament/1.ppm` 存在。ZIP 约 1.28GB，解压后需额外磁盘空间。

```powershell
python benchmarks/evaluate.py --mode all
```

也可单独执行 `--mode timing`、`--mode rotation` 或 `--mode hpatches`。`--dataset` 和 `--output` 可更改路径。相同 output 中已有 summary 会保留其他模式的结果；CSV 每次从头重算。

## 评测协议与边界

- FP32、batch=1、1024 个关键点、默认 NMS/subpixel；准确率评测打开 ranker 和 covariance 两个 head。
- HPatches：按 Glue Factory 的 HPatches 数据加载器排除 8 个大图序列，剩余 108 序列、540 对；每对为第 1 张与第 2–6 张；短边缩放到 640。使用 OpenCV AREA resize，包含实际整数尺寸和半像素偏移的真值单应变换。直接使用 RaCo 返回的像素坐标，不移除网络内部的 +0.5 修正；用无噪声 180° 图像对校验过坐标约定。
- 对应关系：双向几何 mutual nearest neighbors；两方向误差均不超过阈值；重复率取两视图各自除以其共视关键点数后的平均；定位误差为 3px 对应的双向均值。
- 旋转：使用排序后前 20 个合格序列各自的 `1.ppm`。论文未给出具体文件列表，因此这不是对作者私有选图列表的严格复现。源图中心取边长 `min(H,W)/sqrt(2)` 的正方形，从源图分别旋转/裁剪到 512×512，OpenCV bilinear；角度 0–360°、间隔 10°，每对独立加入 σ=10/255 的高斯噪声并截断到 [0,1]。固定 RNG seed=2026，AUC 按 angle/360 作梯形积分。论文 §4.3 使用每图 200 点。此处的 1024 点属于补充设置，200 点复测使用 benchmarks/rotation200.py。
- 排序：同一组 1024 个检测关键点分别按 detector/ranker score 截取 128/256/512/1024，再重新计算几何对应和重复率。
- 单应估计：使用真值几何对应，仅评估关键点定位和几何估计；OpenCV `findHomography(method=0)` 对所有 3px 对应做非 RANSAC 拟合。它包含 DLT 初始化和数值精化，**不等同论文 PoseLib DLT**，输出列明确标记 `opencv_dlt`；不能将这些数值当作 LightGlue 匹配性能。
- 计时：GPU 输入已驻留；512×512，20 次预热、100 次测量，每次 CUDA synchronize；包含 `extract` 的 Python/CUDA 调用，不包含文件读取、CPU→GPU 传输或匹配。分别测 detector-only 和所有 heads；峰值为 PyTorch allocated memory，不是整卡显存。
- 协方差：只检查有限性和正定性；未验证 ETH3D 三角化精度或 metric calibration。

参考 Glue Factory commit `2d17e3b3bd7d30f0c828d4c4d3eac4ecefbf283d` 中的排除列表。上游 README 链接的 `docs/raco.md` 在本次检查中返回 404；当前该仓库未包含 RaCo 专用配置，因此这里提供独立实现。

本次未运行 MegaDepth1800、ETH3D、DNIM、重新训练以及 README 中另行报告的 ALIKED + LightGlue+ pipeline。论文 Table 1 的 GT 对应评测与 README learned-matching 表格属于不同协议。
