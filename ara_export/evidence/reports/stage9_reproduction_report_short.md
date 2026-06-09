# TEM Graph EGNN 工程复现阶段短报告

当前项目完成了从 TEM ImageNet v1.3 图像到 EGNN synthetic classification 的工程级复现链条。由于原文源码和原始数据不可得，本项目不做数值级复现，也不声称识别了真实 TEM 缺陷。

STEM+ML Primer 的核心启发是：STEM 已能在原子尺度提供高精度结构成像，但有意义的 ML 应用需要先把 STEM structural data 量化，并保留数据、metadata 和可复现实验记录。本项目可以看作这一思想的小规模工程实践。

已完成链条：

`TEM ImageNet image -> corrected atom centers -> corrected Delaunay graph -> graph samples -> 9D node features + relative coordinates -> synthetic labels -> EGNN ablation -> ARA trace -> Stage 8b enhanced coordinate diagnostic`

关键事实：

- 人工确认 12 张 TEM ImageNet 图像进入 Stage 2。
- 原始 position 解析 `raw_xy` 错误，已通过 Stage 2b/2c 修正为 `swapped_yx`。
- 旧 `outputs/stage3` 基于错误坐标，已作废；当前有效 graph 来自 `outputs/stage3_corrected`。
- Stage 4 共提取 958 个 graph samples，其中 834 个来自主训练候选图。
- Stage 5 intensity synthetic dataset 为 2502 个样本，三类均衡。
- Stage 6 暴露跨图像 domain shift：test `normal_f1=0`，test normal 主要被预测为 `point_defect_like`。
- Stage 7 geometry synthetic dataset 为 2502 个样本，保持 features 和 edge_index 不变，只改变 coords / rel_coords。
- Stage 8 原始 EGNN-like 坐标注入失败，with/without coords 均接近随机。
- Stage 8b 证明 geometry task 本身可分：geometry statistics RandomForest test macro F1 = 0.8986。
- Stage 8b enhanced EGNN with_coords test macro F1 = 1.0，without_coords = 0.1667，说明增强坐标输入可以被模型利用。

可以汇报的结论：

- 工程链条已跑通。
- position 坐标解释问题已被发现和修正。
- corrected graph + graph sample + 9D feature + relative coordinate 的工程复现已完成。
- intensity synthetic task 存在 domain shift。
- geometry synthetic task 证明 enhanced EGNN 可以利用坐标信息。
- ARA trace、evidence、claims、failure registry 和 skills 已沉淀，可理解为 reproducible STEM+ML infrastructure 的一次小规模实践。

禁止汇报的结论：

- 不能声称识别真实 TEM 缺陷。
- 不能声称 synthetic label 是真实 vacancy / defect 标签。
- 不能声称复现了原文真实 MoS2 vacancy / vacancy line F1。
- 不能声称当前模型具备真实材料缺陷识别能力。
- 不能声称 TEM ImageNet 这 12 张图包含真实缺陷。
- 不能声称已经完成自动化实验系统。

下一步建议：引入真实含缺陷 TEM 图像和专家标签，再做真实 normal / vacancy / line defect 分类；随后加入 ResNet patch baseline 和更接近原文的 EGNN 对照。
