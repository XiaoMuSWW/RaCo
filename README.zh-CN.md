<p align="center"><a href="README.md">English</a> · 简体中文</p>

# RaCo 关键点排序与定位不确定性估计

  <p align="center">
    <a href="https://www.linkedin.com/in/abhiramshenoi/">Abhiram Shenoi</a>
    ·
    <a href="https://www.linkedin.com/in/philipplindenberger/">Philipp Lindenberger</a>
    ·
    <a href="https://psarlin.com/">Paul-Edouard&nbsp;Sarlin</a>
    ·
    <a href="https://www.microsoft.com/en-us/research/people/mapoll/">Marc&nbsp;Pollefeys</a>
  </p>

**3DV 2026** · [中文论文详解](docs/RaCo.zh-CN.md) · [论文原文](https://arxiv.org/pdf/2602.15755) · [安装](#安装) · [快速开始](#快速开始) · [匹配性能](#匹配性能) · [本仓库复现结果](#本仓库复现结果) · [示例](#示例) · [训练](#训练) · [参数配置](#参数配置)

## 方法概览

RaCo 是面向三维视觉任务的轻量级关键点网络。检测器寻找在不同视角下能重复出现的点，排序器决定点数受限时优先保留哪些点，协方差估计器描述每个点在不同方向上的定位误差。

训练时，作者从同一张照片裁剪出两个视图，利用已知的透视变换建立对应关系，无需预先收集包含共同场景的图像对。大范围旋转增强让模型在图像发生明显平面内旋转时仍能找到稳定的对应点。

![RaCo 检测、排序与协方差估计流程](assets/pipeline.png)

[观看旋转演示](https://github.com/user-attachments/assets/a41394b5-b2d3-4341-a036-afc0fa2eb6e0)

## 安装

以下命令克隆包含评测脚本的复现分支。已在该分支的用户可直接运行最后一行。

```bash
git clone --branch evaluation/paper-reproduction https://github.com/XiaoMuSWW/RaCo.git
cd RaCo
python -m pip install -e .
```

项目要求 Python 3.8 及以上版本。安装依赖见 [pyproject.toml](pyproject.toml)，评测所需的额外环境见[评测指南](benchmarks/README.md)。

## 快速开始

在仓库根目录运行以下代码。首次运行会下载官方预训练权重。

```python
import torch
from raco import RaCo
from raco.utils import load_image

device = "cuda" if torch.cuda.is_available() else "cpu"
image = load_image("assets/i_castle.png").to(device)
model = RaCo(max_num_keypoints=1024).eval().to(device)

with torch.no_grad():
    output = model.extract(image)

for name, value in output.items():
    print(name, value.shape)

# 按排序分数选出最多 128 个点，同时保留对应的协方差
indices = output["ranker_scores"][0].argsort(descending=True)[:128]
points = output["keypoints"][0, indices]
covariances = output["covariances"][0, indices]
```

### 如何读懂输出

`extract` 每次处理一张图像。下表中的 N 是实际检测到的关键点数。

| 字段 | 形状 | 含义 |
| --- | --- | --- |
| `keypoints` | (1, N, 2) | 图像中的像素坐标 (x, y) |
| `keypoint_scores` | (1, N) | 检测器对关键点的置信度 |
| `ranker_scores` | (1, N) | 跨视图匹配的优先级，分数越高越优先 |
| `covariances` | (1, N, 2, 2) | 二维定位误差的协方差矩阵 |
| `image_size` | (1, 2) | 原图宽度和高度 |

![关键点、检测响应、排序分数与协方差方向](assets/raco_outputs.png)

<details>
<summary>如何选择关键点</summary>

排序器学习让同一场景中的对应点在不同视图里获得相近的排名。若每幅图只能保留少量点，先检测较多候选点，再按排序分数筛选。上面的示例从最多 1,024 个候选点中保留 128 个。

![按检测分数和排序分数选点的效果](assets/ranking_example.png)

</details>

<details>
<summary>如何理解协方差椭圆</summary>

椭圆长轴表示定位不确定性较大的方向。例如，沿着屋檐移动时，局部纹理变化较小，关键点可能沿边缘偏移。多视图三角化可以利用协方差降低这一方向的误差权重。

![关键点位置与协方差椭圆](assets/covariance_example.png)

</details>

## PyTorch Hub

无需克隆仓库也可以加载官方模型。请先安装 [hubconf.py](hubconf.py) 中列出的依赖。输入张量的像素值应在 `[0, 1]` 内，RGB 图像用 3 个通道，灰度图像用 1 个通道。

```python
import torch

model = torch.hub.load("cvg/RaCo", "raco", pretrained=True,
                       max_num_keypoints=1024, ranker=True,
                       covariance_estimator=True).eval()
image = torch.rand(1, 3, 480, 640)
with torch.no_grad():
    output = model.extract(image)
print(output.keys())
```

## 匹配性能

以下三张表来自[上游英文说明](https://github.com/cvg/RaCo)。RaCo 使用 ALIKED 描述子和专门训练的 LightGlue+ 匹配器。表中数值为误差阈值内的召回率曲线下面积（AUC，%），越高越好。

### HPatches

单应估计，每幅图 1,024 个点，阈值依次为 1、3、5 像素。

| 方法 | DLT | PoseLib |
| :--- | :--- | :--- |
| **SuperPoint + SuperGlue** | 32.1 / 65.0 / 75.7 | 37.0 / 68.2 / 78.7 |
| **SuperPoint + LightGlue** | 35.1 / 67.2 / 77.6 | 37.1 / 67.4 / 77.8 |
| **ALIKED + LightGlue** | 33.8 / 66.1 / 76.6 | 37.0 / 68.8 / 78.9 |
| **RaCo + LightGlue+** | **40.4** / **71.1** / **80.5** | **44.7** / **73.4** / **82.3** |

### MegaDepth-1500

相对位姿估计，每幅图 2,048 个点，阈值依次为 5°、10°、20°。

| 方法 | OpenCV | PoseLib |
| :--- | :--- | :--- |
| **SuperPoint + SuperGlue** | 48.7 / 65.6 / 79.0 | 64.8 / 77.9 / 87.0 |
| **SuperPoint + LightGlue** | 51.0 / 68.1 / 80.7 | 66.8 / **79.3** / **87.9** |
| **ALIKED + LightGlue** | **52.3** / **68.8** / **81.0** | 66.4 / 79.0 / 87.5 |
| **RaCo + LightGlue+** | 51.9 / 68.3 / 80.8 | **67.3** / **79.3** / 87.4 |

### ScanNet-1500

相对位姿估计，每幅图 2,048 个点，阈值依次为 5°、10°、20°。

| 方法 | OpenCV | PoseLib |
| :--- | :--- | :--- |
| **SuperPoint + SuperGlue** | **17.9** / **35.4** / 49.5 | **22.7** / 39.5 / 54.3 |
| **SuperPoint + LightGlue** | 17.8 / 34.0 / **52.0** | 21.9 / **39.8** / **55.7** |
| **DISK + LightGlue** | 9.0 / 18.1 / 29.2 | 12.1 / 23.1 / 35.0 |
| **ALIKED + LightGlue** | 15.4 / 31.2 / 47.5 | 19.6 / 36.5 / 52.8 |
| **RaCo + LightGlue+** | 17.1 / 33.7 / 50.0 | 21.7 / 39.2 / 55.2 |

## 本仓库复现结果

本分支保留官方模型，新增评测脚本和实验记录。上面的表格列出官方参考值，以下链接指向本分支的实测结果。

- [评测指南](benchmarks/README.md)提供运行命令和数据准备说明。
- [基础实验报告](results/REPORT.md)记录 HPatches 重复率、关键点排序、旋转和运行时间。
- [ETH3D 双视图与多视图实验](results/eth3d/README.md)对比相对位姿、等权和协方差加权三角化，附 [ETH3D 官方程序复测结果](results/eth3d/reference/README.md)。
- [DNIM 跨时间光照测试](results/dnim/README.md)比较 17 个场景中的随机时段和昼夜图像对。
- [补充实验](results/ADDITIONAL.md)说明 200 点旋转测试、线性 DLT、学习匹配及尚未复现的项目。
- [实测与参考值的差异](results/additional_deltas.csv)按方法和阈值列出对比结果。

比较时请区分真实几何对应与学习匹配。前者利用已知变换建立对应，后者还受描述子和匹配器影响。MegaDepth-1500 与论文中的 MegaDepth-1800 也使用不同的图像对。

## 示例

- [关键点提取与可视化](demo.ipynb)展示关键点、排序分数和协方差椭圆。
- [双视图匹配](matching_demo.ipynb)展示如何搭配 ALIKED 描述子与 LightGlue+。

## 训练

作者在 [Glue Factory](https://github.com/cvg/glue-factory#raco) 中维护训练代码。[分阶段训练指南](https://github.com/cvg/glue-factory/blob/main/docs/train_raco.md)涵盖 RevisitOP1M 数据准备、检测器、协方差头和排序器训练，以及检查点位置。另见[匹配配置与评测说明](https://github.com/cvg/glue-factory/blob/main/docs/raco.md)。

`weights` 支持官方权重和 Glue Factory 训练检查点。加载时会自动处理检查点封装和参数名前缀。

```python
from raco import RaCo

checkpoint = "/path/to/glue-factory/outputs/training/raco_ranker/checkpoint_best.tar"
model = RaCo(weights=checkpoint).eval()
```

## 参数配置

默认值以本分支的 [RaCo 实现](raco/raco.py) 为准。

| 参数 | 默认值 | 用途 |
| --- | --- | --- |
| `weights` | 官方预训练权重 | 可传入文件路径或 URL，传入 `None` 跳过加载 |
| `max_num_keypoints` | 2048 | 每幅图最多提取的关键点数 |
| `nms_radius` | 3 | 非极大值抑制范围，值越大，关键点通常越分散 |
| `subpixel_sampling` | True | 细化到亚像素坐标 |
| `subpixel_temp` | 0.5 | 亚像素定位的 softmax 温度，值越低，权重越集中 |
| `ranker` | True | 预测排序分数 |
| `sort_by_ranker` | False | 按排序分数排列关键点 |
| `covariance_estimator` | True | 预测二维定位协方差 |

## 引用

研究中使用 RaCo 时，请引用原论文。

```bibtex
@inproceedings{shenoi2026raco,
  title={{RaCo: Ranking and Covariance for Practical Learned Keypoints}},
  author={Shenoi, Abhiram and Lindenberger, Philipp and Sarlin, Paul-Edouard and Pollefeys, Marc},
  booktitle={International Conference on 3D Vision},
  year={2026},
}
```

## 许可证

本项目采用 [Apache License 2.0](LICENSE)。
