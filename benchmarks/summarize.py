"""Render the recorded CSV/JSON results into a readable report and static figure."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


dest = Path('results')
s = json.loads((dest/'summary.json').read_text(encoding='utf-8'))
rotation = list(csv.DictReader((dest/'rotation.csv').open()))
hp = list(csv.DictReader((dest/'hpatches.csv').open()))
ranking = list(csv.DictReader((dest/'ranking.csv').open()))
assert len(rotation) == s['rotation']['pairs'] == 740, 'Incomplete rotation run'
assert len(hp) == s['hpatches']['pairs'] == 540, 'Incomplete HPatches run'
assert len(ranking) == 540*8, 'Incomplete ranking run'
assert len({(r['scene'], r['angle']) for r in rotation}) == 740
assert len({(r['scene'], r['target']) for r in hp}) == 540
assert s['hpatches']['all_outputs_finite']
assert s['hpatches']['minimum_covariance_eigenvalue'] > 0
full_budget = [r['rep3_percent'] for r in s['hpatches']['ranking'] if r['budget']==1024]
np.testing.assert_allclose(full_budget, [s['hpatches']['repeatability_percent']['3']]*2, atol=1e-9)
angles = sorted({int(r['angle']) for r in rotation})
fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
for t in (1, 2, 3):
    y = [np.mean([float(r[f'rep{t}']) for r in rotation if int(r['angle']) == a])*100 for a in angles]
    axes[0].plot(angles, y, label=f'{t}px')
axes[0].set(xlabel='Rotation (degrees)', ylabel='Repeatability (%)', title='RaCo rotation test: 20 HPatches scenes', xticks=np.arange(0, 361, 60), ylim=(0, 100))
axes[0].legend(); axes[0].grid(alpha=.25)
ranks = s['hpatches']['ranking']
for score, label in [('keypoint_scores', 'Detector score'), ('ranker_scores', 'Ranker score')]:
    rows = [r for r in ranks if r['score'] == score]
    axes[1].plot([r['budget'] for r in rows], [r['rep3_percent'] for r in rows], marker='o', label=label)
axes[1].set(xlabel='Keypoint budget', ylabel='Repeatability at 3px (%)', title='HPatches: 540 real image pairs', xticks=[128,256,512,1024])
axes[1].legend(); axes[1].grid(alpha=.25)
fig.savefig(dest/'performance.png', dpi=180)
plt.close(fig)

e, h, rot = s['environment'], s['hpatches'], s['rotation']
fmt = lambda x: f'{x:.2f}'
rot_table = '\n'.join(f"| {t}px | {p:.1f} | {rot[f'auc_{t}px_percent']:.2f} | {rot[f'auc_{t}px_percent']-p:+.2f} |" for t,p in [(1,71.5),(2,78.3),(3,79.5)])
hp_table = '\n'.join([
    f"| 平均对应数 @3px | 544 | {h['mean_matches3']:.2f} |",
    f"| 重复率 @1px (%) | 33.9 | {h['repeatability_percent']['1']:.2f} |",
    f"| 重复率 @3px (%) | 58.5 | {h['repeatability_percent']['3']:.2f} |",
    f"| 定位误差 (px) | 0.98 | {h['mean_localization_px']:.3f} |",
])
rank_table = '\n'.join(f"| {b} | {next(r['rep3_percent'] for r in ranks if r['budget']==b and r['score']=='keypoint_scores'):.2f} | {next(r['rep3_percent'] for r in ranks if r['budget']==b and r['score']=='ranker_scores'):.2f} |" for b in [128,256,512,1024])
timing_table = '\n'.join(f"| {k} | {v['mean_ms']:.2f} | {v['median_ms']:.2f} | {v['p95_ms']:.2f} | {v['peak_allocated_mib']:.1f} |" for k,v in s['timing'].items())
text = f'''# RaCo 性能复测报告

日期：2026-12-11（Asia/Shanghai）。Fork：[XiaoMuSWW/RaCo](https://github.com/XiaoMuSWW/RaCo)。

使用官方发布权重对 HPatches 全部 540 对图像、20 场景的 740 个旋转图像对、排序模块和推理耗时进行了实测。以下是独立实现的论文设置复测，不是作者原始评测代码的逐位复现，也不覆盖论文所有实验。

主要发现：HPatches 的 1px/3px 重复率为 {h['repeatability_percent']['1']:.2f}% / {h['repeatability_percent']['3']:.2f}%，接近论文的 33.9% / 58.5%；128 点预算下 ranker 将 3px 重复率从 {ranks[0]['rep3_percent']:.2f}% 提升至 {ranks[1]['rep3_percent']:.2f}%。1024 点旋转测试低于论文。按论文设定改用 200 点后，1/2/3px AUC 为 73.92% / 80.46% / 81.66%，相对论文为 +2.42 / +2.16 / +2.16 个百分点。完整模型耗时明显高于仅检测器，需要按应用是否使用两个附加 head 选择计时口径。

## 环境

- 源码 commit：`{e['commit']}`。
- GPU：{e['gpu']}（8GB），CPU：Intel Core i7-14700HX，Windows 11。
- Python：{e['python'].split('|')[0].strip()}；PyTorch：{e['torch']}；CUDA runtime：{e['cuda']}；OpenCV：{e['opencv']}；NumPy：{e['numpy']}。
- batch=1、FP32、1024 个关键点，seed=2026，cuDNN benchmark=True（固定 seed 不保证所有 CUDA 操作逐位确定）。
- 官方 `raco.pth` SHA256：`{e['weights_sha256']}`。
- 完整包版本：[pip-freeze.txt](pip-freeze.txt)。

## 旋转鲁棒性

论文 Table 3 与本次旋转重复率 AUC（角度归一化后积分，百分比；差值单位为百分点）：

| 阈值 | 论文 | 本次 | 差值 |
|---|---:|---:|---:|
{rot_table}

实际完成 {rot['pairs']} 对。选用排序后的前 20 个合格场景的参考帧；512×512，0–360°、10° 步长，每对独立噪声 σ=10/255。论文 §4.3 使用 200 个关键点，本表使用 1024 个点，两者预算不同。精确选图清单和随机种子也可能不同。200 点实验见 results/rotation200/。选图清单见 `summary.json`。

## HPatches 真值对应评测

108 序列、{h['pairs']} 对图像，短边 640，双向几何 mutual nearest neighbors。对应论文 Table 1 的关键点评估，而非 README 的 LightGlue+ 匹配表格。

| 指标 | 论文 | 本次 |
|---|---:|---:|
{hp_table}

另外计算的 OpenCV 非 RANSAC 单应拟合 AUC @1/3/5px 为 **{' / '.join(fmt(h['opencv_dlt_auc_percent'][str(t)]) for t in [1,3,5])}%**。它使用真值对应及 OpenCV 的 DLT 初始化/精化，与论文使用 PoseLib DLT 不同，因此单独列出，不能用于声称复现了论文的单应估计 AUC。

## 排序消融

同一组 1024 个检测点，按两种分数截取预算；表中为重复率 @3px (%)：

| 预算 | detector score | ranker score |
|---:|---:|---:|
{rank_table}

1024 点时两种排序的集合完全相同，可作为实现一致性检查；小预算的结果反映 ranker 的筛选作用。

## 推理耗时

512×512 GPU 输入，20 次预热、100 次测量，每次 CUDA 同步；不包含图像读取、CPU→GPU 传输或匹配。

| 模式 | 平均 ms | 中位数 ms | P95 ms | 峰值 PyTorch 显存 MiB |
|---|---:|---:|---:|---:|
{timing_table}

论文 Table 3 报告 RaCo 为 4.8ms，但未提供足够信息确认与本次所有计时细节一致；硬件和启用的 heads 也影响耗时。检测器和完整模型的耗时应分别使用。

## 数值与协议检查

- 全部 HPatches 模型输出有限：**{h['all_outputs_finite']}**；最小协方差特征值：**{h['minimum_covariance_eigenvalue']:.6g}**。这只验证数值有效性，不代表协方差已校准。
- 3 项几何检查通过：已知平移、共视区域分母、180° 旋转可逆性。
- 额外用无噪声 180° 图像对检查模型坐标，保留模型返回的 +0.5 修正。开发中额外减半像素的版本被舍弃，最终准确率结果均由修正后的脚本重新生成。

![旋转与排序结果](performance.png)

## 复现与限制

命令：`python benchmarks/evaluate.py --mode all`，随后 `python benchmarks/summarize.py`。协议细节见 [benchmarks/README.md](../benchmarks/README.md)；原始结果：[summary.json](summary.json)、[rotation.csv](rotation.csv)、[hpatches.csv](hpatches.csv)、[ranking.csv](ranking.csv)。

上游 README 链接的 Glue Factory `docs/raco.md` 检查时返回 404，当前 checkout 未找到 RaCo 专用配置。本次采用独立评测实现，插值、共视判断、坐标约定、统计聚合或选图差异均可能影响数字；不通过调整参数使结果贴近论文。

尚未复测 MegaDepth1800、ETH3D、DNIM、ETH3D 三角化/协方差标定、重新训练。LightGlue+ 补充实验见 [逐项记录](ADDITIONAL.md)。不能将本次结果解释为这些实验的复现结论。

参考：[论文正文与附录](https://arxiv.org/html/2602.15755v1)、[官方 RaCo](https://github.com/cvg/RaCo)、[Glue Factory HPatches 加载器](https://github.com/cvg/glue-factory/blob/2d17e3b3bd7d30f0c828d4c4d3eac4ecefbf283d/gluefactory/datasets/hpatches.py)、[HPatches 数据说明](https://github.com/hpatches/hpatches-dataset)。
'''
(dest/'REPORT.md').write_text(text, encoding='utf-8')
print(text)
