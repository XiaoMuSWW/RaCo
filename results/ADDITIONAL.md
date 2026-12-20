# RaCo additional evaluations

Paper: https://arxiv.org/html/2602.15755v1 . Source weights and upstream commit are recorded in summary.json. All AUC values are percentages. A difference is measured in percentage points.

- Table 1, HPatches GT correspondences: 540 pairs, see REPORT.md. The installed PoseLib 2.0.5 exposes robust estimation and refinement but no all-correspondence DLT Python interface. The existing OpenCV all-point result includes nonlinear refinement. The additional hpatches_linear.py runner computes normalized all-point linear DLT with no refinement using the same 540 pairs.
- [DNIM sample evaluation](dnim/README.md) completed on a Kaggle mirror with 34 random-time and 34 day/night pairs. The original 428-pair protocol remains unverified.
- Table 1, DNIM: the dataset page https://zhhoper.github.io/version_0/dnim.html links to https://obj.umiacs.umd.edu/dnim/DNIM.tar.gz which returned HTTP 404. Exact sampled pairs and augmentation matrices for the paper's 428 pairs were not found in the author's Glue Factory PR.
- Table 2 / Figure 6, MegaDepth1800: the RaCo paper cites LightGlue; the author's available matching configuration uses MegaDepth1500. The checkout has an 8-scene generic test list, not the identified 4-scene 1800-pair manifest. The 1500-pair experiment is tracked separately.
- Table 2, ETH3D-Two-View: [Terrace sample](eth3d/README.md) completed on 40 high-overlap pairs. The paper-specific 1171-pair manifest across 13 scenes remains unavailable.
- Table 3: the original paper explicitly specifies 200 points. The 1024-point results in REPORT.md are a supplementary budget comparison. Run benchmarks/rotation200.py for each method. SIFT removes duplicate orientations at identical coordinates; the 1024-point SIFT baseline limits OpenCV candidates before deduplication and thus may have fewer than 1024 unique points. OpenCV's SIFT defaults, source images, rounding, clipping and chosen sequence ordering are recorded in the scripts. No new latency comparison is reported while GPU jobs overlap.
- Table 3, rotation training ablations: the cvg/RaCo release lists only raco.pth. No ReCONV or unaugmented model was located. Author PR 177 documents a roughly 450 GB training collection; checked free space was 55.6 GB on D: and 20.9 GB on C:. No trained variant performance is inferred from the official model.
- Figure 6, SuperPoint: the paper retrains its ranker on SuperPoint keypoints. benchmarks/superpoint_ranking.py tests zero-shot transfer of the public RaCo ranker. That is a separate experiment from the retrained model in the figure.
- Figures 7–8 and Table 4: [Terrace triangulation](eth3d/README.md) compares uniform and covariance weighting at two retention levels against registered scan vertices. The [official ETH3D evaluator](eth3d/reference/README.md) was also run on all four Terrace point clouds. Multi-scene F1 and mesh calibration remain unverified.
- README learned matching: benchmarks/matching.py, 540 HPatches pairs. Independent implementation using 480px short side, INTER_AREA, 1024 detections, ALIKED, fixed-depth LightGlue+, Kornia confidence-weighted DLT or PoseLib LO-RANSAC (0.5px). The threshold comes from the author's OpenCV configuration and is not confirmed as their PoseLib threshold. DLT AUC 1/3/5px: 37.77/69.63/79.72 vs 40.4/71.1/80.5. PoseLib: 35.12/61.26/72.82 vs 44.7/73.4/82.3. Raw per-pair results are in matching/pairs.csv.
- README learned pose matching: benchmarks/pose_matching.py uses 2048 detections, MegaDepth1500 long side 1600, ScanNet1500 native size. GPU-resident feature caching and per-pair CSV support resuming under the same settings. OpenCV and PoseLib use pixel thresholds of 0.5 (outdoor) or 1 (indoor). Each dataset's summary is generated after all 1500 pairs.

Author's matching/training recipe: https://github.com/cvg/glue-factory/pull/177 (f0b829a5fb219e2d40bc98a80c088f0a38463f22). Additional dependencies used here: checkout cvg/LightGlue at 5a650c444718caffc2669dc0094cde908f42dd73 in data/LightGlue, and install kornia==0.9.2, kornia_rs==0.2.0 and poselib==2.0.5 in data/evaldeps. Original environment is listed in pip-freeze.txt.

## Completed 200-point rotation results

| Detector | Measured AUC at 1/2/3 px (%) | Paper AUC (%) | Difference (pp) |
|---|---|---|---|
| RaCo | 73.92 / 80.46 / 81.66 | 71.5 / 78.3 / 79.5 | +2.42 / +2.16 / +2.16 |
| SIFT | 61.03 / 66.65 / 68.18 | 52.3 / 69.6 / 71.9 | +8.73 / -2.95 / -3.72 |
| SuperPoint | 48.49 / 68.08 / 71.73 | 25.3 / 57.7 / 67.7 | +23.19 / +10.38 / +4.03 |
| ALIKED-N16 | 9.19 / 13.47 / 17.56 | 8.4 / 12.8 / 16.7 | +0.79 / +0.67 / +0.86 |
| DISK | 8.02 / 13.10 / 18.58 | 7.3 / 13.0 / 18.1 | +0.72 / +0.10 / +0.48 |

All five runs contain 740 pairs. The largest discrepancy is SuperPoint at 1 px, warranting caution when treating the local preprocessing and detector defaults as equivalent to the paper's. The 1024-point rotation comparison is supplemental.

SuperPoint zero-shot ranking at 128/256/512 points improved 3px repeatability from 31.59/40.78/49.18% to 46.29/48.01/50.62% on 540 pairs. At 1024 points the two scores both give 53.64% to two decimals. The residual sub-0.001 percentage-point difference can arise from ordering ties in nearest-neighbor selection.

See [additional_deltas.csv](additional_deltas.csv) for machine-readable comparisons. Pose runner logs are under data/pose-*.log and its final summaries are saved per dataset.

## Table 1 linear DLT

The normalized linear DLT run completed 540 HPatches pairs. Corner-error AUC at 1/3 px was **41.2067% / 74.2817%** versus **41.2% / 74.2%** in Table 1, a difference of **+0.0067 / +0.0817 percentage points**. The runner uses NumPy SVD and the ground-truth geometric correspondences. The 3px repeatability measured earlier was 57.21% versus 58.5% in the paper. See [per-pair errors](hpatches_linear/pairs.csv) and [summary](hpatches_linear/summary.json).
