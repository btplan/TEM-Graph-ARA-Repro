# TEM Graph EGNN 工程复现阶段报告

## 1. 复现背景

原文《Exploring Structure Diversity in Atomic Resolution Microscopy With Graph》的核心思路是把原子分辨显微图像转化为原子级图结构：先定位原子柱，再生成平面近邻图，随后提取局部 graph sample，并使用节点灰度特征和空间坐标进行图分类。

从 STEM+ML Primer 的角度看，STEM 已经能够在原子尺度提供高精度结构成像，但 meaningful ML applications 的前提不是直接把图像交给模型，而是先把 STEM structural data 做可量化、可追踪的结构表达。也就是说，机器学习需要建立在原子位置、局部结构、图关系、metadata 和可复现实验记录之上。

本项目中，原文源码和原始数据链接不可用，因此当前目标定义为工程级可复现，而不是数值级完全复现。工程级复现的重点是把 TEM image -> atom centers -> planar graph -> graph sample -> EGNN 的链条跑通，并完整记录每一步输入、输出、失败、修正和证据。

这一目标与 STEM+ML Primer 强调的大规模采用条件一致：如果要让 STEM+ML 从单次演示走向可复用研究基础设施，就需要数据、metadata、结构量化结果和可复现实验记录。本项目对应的小规模工程链条是：

`TEM 图像 -> 原子位置 -> Delaunay graph -> graph sample -> EGNN -> ARA trace`

本项目采用 TEM ImageNet v1.3 作为替代图像来源。该数据集提供图像和 position / radius / positionRadius companion 文件，可用于原子中心参考，但不提供本文需要的真实 normal / vacancy / vacancy line 图分类 ground truth。

## 2. 当前复现范围

当前已经完成以下范围：

- TEM ImageNet v1.3 数据审计、manifest 和 contact sheet 生成。
- 12 张多样 TEM 图像人工确认，形成 `outputs/stage1/selected_images.csv`。
- 使用 TEM ImageNet position 文件作为 oracle atom centers 的工程替代。
- 发现并修正 position 文件坐标顺序问题：原 `raw_xy` 错误，最终采用 `swapped_yx`。
- 使用 Stage 2c corrected centers 重新构建 corrected Delaunay atom graph。
- 对 corrected graph 做人工 QA，保留 6 张主训练候选图，6 张 QA-only / failure-case 图。
- 从 corrected graph 提取 hop=2 graph samples。
- 为每个节点提取 3x3 灰度 patch 并展平为 9D feature。
- 为每个 sample 构建相对空间坐标。
- 构建 Stage 5 intensity-based synthetic task。
- 构建 Stage 7 geometry-sensitive synthetic task。
- 训练 EGNN with coordinates 和 EGNN without coordinates。
- 通过 Stage 8b geometry statistics baseline 和 enhanced EGNN 验证坐标通路。
- 按 ARA 思路沉淀 `SPEC`、`TASK_GRAPH`、`EVIDENCE`、`CLAIMS`、`EXPLORATION_LOG` 和 `SKILL.md`。

## 3. 数据说明

TEM ImageNet v1.3 当前用于提供原子分辨图像和 position 等原子定位信息。position 文件在本项目中只作为原子中心点参考，不是 normal / defect / vacancy 的分类标签。

当前 selected 12 张图像为：

`14167, 13231, 14113, 08092, 13411, 13987, 04726, 00748, 00298, 08281, 13825, 06958`

这些图像不保证包含真实 vacancy / defect。除非后续引入专家标注或明确含缺陷数据集，否则不能把这些图像中的任何 graph sample 当作真实材料缺陷 ground truth。

当前 graph 分类标签均为 synthetic label：

- Stage 5 的 `normal / point_defect_like / line_defect_like` 来自 9D intensity feature depression。
- Stage 7 的 `geometry_normal / point_distortion_like / line_distortion_like` 来自坐标扰动。

因此，当前任何分类指标都只能解释为 synthetic pipeline 或工程坐标通路验证结果，不能解释为真实 TEM 缺陷识别性能。

## 4. 方法复现链条

### Stage 1：数据扫描与选图

Stage 1 扫描 TEM ImageNet v1.3，生成 dataset inventory、manifest、contact sheet、candidate list 和 manual review template。第一版候选图中存在多张原子柱不可辨或噪声主导图像，因此执行 v2 重筛。最终 v2 的 12 张候选图经人工查看后全部接受，形成 `outputs/stage1/selected_images.csv`。

### Stage 2：position 坐标解析

Stage 2 初始使用 `raw_xy` 读取 position 文件，把第一列作为 x、第二列作为 y。但后续 overlay 检查发现红点没有准确压在原子柱上。

### Stage 2b / 2c：alignment diagnostic 与 corrected centers

Stage 2b 对多种坐标解释方式进行 overlay 和统计诊断。人工查看 `alignment_compare.html` 后认为第 2 张 overlay 最准，因此统一采用 `swapped_yx`：

`x = 第二列, y = 第一列`

Stage 2c 使用 `swapped_yx` 重新生成 corrected centers，并明确旧的 Stage 2 `raw_xy` centers 作废。

### Stage 3 corrected：Delaunay graph

Stage 3 corrected 使用 `outputs/stage2c/corrected_centers` 构建 Delaunay graph。旧的 `outputs/stage3` 基于错误 `raw_xy` centers，已作废。corrected graph 是后续 graph sample 的有效输入。

### Stage 3c：人工 graph QA

Stage 3c 不重跑 Delaunay，只人工标记 graph topology。`08092` position 对齐可用，但 graph 主要是 pairwise / sparse edges，不适合主训练；`13825` graph chain-like / row-only，也不适合主训练。二者保留为 QA-only / failure case。

最终主训练候选图为：

`14167, 13231, 14113, 13411, 13987, 08281`

QA-only / not-for-main-training 图为：

`08092, 04726, 00748, 00298, 13825, 06958`

### Stage 4：graph sample 提取

Stage 4 从 corrected Delaunay graph 中提取 hop=2 graph samples。每个 node 作为中心节点，提取二阶邻居子图，保留子图内部边，并为每个节点提取 3x3 灰度 patch 作为 9D feature。同时计算相对于中心节点的归一化坐标。

Stage 4 共提取 958 个 graph samples，其中 `main_train_candidate=true` 的 samples 为 834。

### Stage 5：intensity-based synthetic labels

Stage 5 基于 Stage 4 main samples 构建 synthetic intensity task。每个 parent sample 生成三类：

- `normal`
- `point_defect_like`
- `line_defect_like`

总计 2502 个 synthetic samples，三类各 834，train / val / test 为 1485 / 294 / 723。

### Stage 6：EGNN 训练

Stage 6 训练 pure PyTorch EGNN-like 模型，包含 with coordinates 和 without coordinates 两组 ablation。该阶段证明训练、评估、confusion matrix 和指标输出链条可以运行，但指标不能解释为真实缺陷性能。

Stage 6 结果显示 train/val 很高，但 test macro F1 下降，且 `normal_f1=0`。这暴露出 Stage 5 intensity synthetic task 存在跨图像泛化失败。

### Stage 6b：domain shift 诊断

Stage 6b 不训练新模型，只分析 Stage 6 输出和 Stage 5 数据。诊断发现 test normal 样本主要来自 `14113, 14167`，并被预测为 `point_defect_like`。normal train mean feature 为 0.88409221，normal test mean feature 为 0.64623121，差值为 -0.237861，说明存在明显 intensity / domain shift。

### Stage 7：geometry-sensitive synthetic labels

Stage 7 构建 geometry-sensitive synthetic task。该任务保持 9D features 和 `edge_index` 不变，只改变 `coords / rel_coords`，生成：

- `geometry_normal`
- `point_distortion_like`
- `line_distortion_like`

总计 2502 个 samples，三类各 834。该任务用于测试坐标输入通路，而不是模拟真实缺陷。

### Stage 8：原始 EGNN-like 坐标验证失败

Stage 8 使用 Stage 7 geometry dataset 重新训练原始 EGNN-like 模型。结果 with_coords 和 without_coords 均接近随机：

- with_coords test accuracy = 0.33333333，macro F1 = 0.16922548。
- without_coords test accuracy = 0.33333333，macro F1 = 0.16666667。

loss 接近 `log(3)`，accuracy 接近 1/3，说明不是典型过拟合，而是欠拟合 / 未学习。该结果不能说明坐标无用，只说明原始坐标注入方式或 synthetic geometry task 需要诊断。

### Stage 8b：geometry statistics baseline + enhanced EGNN

Stage 8b 首先计算纯几何统计特征，不使用 9D intensity features。RandomForest statistics baseline test macro F1 = 0.89858714，说明 Stage 7 geometry task 本身可分。

随后实现 enhanced geometry EGNN。with_coords 显式使用 `dx, dy, distance, squared_distance, rel_coord_i, rel_coord_j`，并在 node 输入中加入 `rel_coords` 和 `distance_to_center`；without_coords 只能使用 9D features 和 `edge_index`。

结果：

- enhanced EGNN with_coords test macro F1 = 1.00000000。
- enhanced EGNN without_coords test macro F1 = 0.16666667。

这说明 geometry task 可分，增强坐标注入后模型能够利用坐标信息。Stage 8 原模型失败最可能来自坐标注入太弱。但 enhanced with_coords 得到 1.0 也说明当前 synthetic geometry task 对显式坐标模型可能偏容易，不能外推为真实缺陷识别能力。

## 5. 关键结果

- Stage 4 提取 958 个 graph samples。
- Stage 4 `main_train_candidate=true` samples 为 834。
- Stage 5 synthetic intensity dataset 为 2502 个样本，三类均衡。
- Stage 6 出现 train/val 高、test `normal_f1=0` 的跨图像泛化失败。
- Stage 6b 诊断出 test normal 平均 feature 显著低于 train normal：0.64623121 vs 0.88409221。
- Stage 7 geometry dataset 为 2502 个样本，features 和 edge_index 保持不变，只改变 coords / rel_coords。
- Stage 8 原始 EGNN-like 模型接近随机，说明原坐标注入方式不足。
- Stage 8b geometry statistics baseline best test macro F1 = 0.89858714。
- Stage 8b enhanced EGNN with_coords test macro F1 = 1.00000000。
- Stage 8b enhanced EGNN without_coords test macro F1 = 0.16666667。
- 当前工程结果证明了 graph pipeline 和坐标通路可以跑通，但不证明真实材料缺陷识别性能。

## 6. 失败与修正

- Stage 1 v1 候选图中有多张图像过于模糊、噪声化或原子柱不可辨，因此重筛 v2。
- Stage 2 使用 `raw_xy` 解析 position 文件错误，overlay 不对齐原子柱。
- Stage 2b 通过多 transform overlay diagnostic 和人工复核，确认统一采用 `swapped_yx`。
- 旧 Stage 3 基于错误 `raw_xy` centers 构图，已作废。
- `08092` position 对齐但 graph topology pairwise / sparse，不适合主训练。
- `13825` position 对齐但 graph topology chain-like / row-only，不适合主训练。
- Stage 6 intensity synthetic task 出现 domain shift，test normal 全部被预测为 point_defect_like。
- Stage 8 原始 EGNN-like 坐标注入太弱，geometry task 中模型未学习。
- Stage 8b 通过 geometry statistics baseline 证明任务可分，并通过 enhanced coordinate injection 修正了坐标通路验证。

## 7. 能声称什么

可以声称：

- 已跑通 TEM image -> atom centers -> Delaunay graph -> graph sample -> EGNN 的完整工程链条。
- 已完成 position 坐标解析诊断与 `swapped_yx` 修正。
- 已复现原文 graph representation 的工程核心，包括 atom graph、graph samples、9D node feature 和 relative coordinate。
- 已构建 synthetic intensity 和 geometry synthetic 两类任务。
- 已发现 intensity task 的 image/domain shift 问题。
- 已通过 geometry-sensitive synthetic task 证明增强 EGNN 能利用空间坐标。
- 已形成 ARA 风格的 trace、evidence、claims、failure registry 和 skills 记录。

## 8. 不能声称什么

必须禁止以下 claim：

- 不能声称识别真实 TEM 缺陷。
- 不能声称 `point_defect_like` 等价于真实 vacancy。
- 不能声称 `line_distortion_like` 等价于真实 vacancy line。
- 不能声称 `line_defect_like` 等价于真实 S vacancy line。
- 不能声称复现了原文真实 MoS2 vacancy classification F1。
- 不能声称当前模型具备真实材料缺陷识别能力。
- 不能声称 TEM ImageNet 这 12 张图包含真实缺陷，除非后续专家确认。
- 不能声称 Stage 8 随机结果证明坐标无用。
- 不能把 synthetic label 当作真实材料缺陷 ground truth。

## 9. ARA / Agent-native 科研范式体现

本项目不是只输出代码，而是记录完整研究 trace：

- 每个阶段的输入和输出。
- 每个失败现象和根因判断。
- 每个修正决策和证据文件。
- 每个 skill 的已知 failure modes and fixes。
- 哪些输出被作废或 superseded。
- 哪些输出属于当前有效链条。
- 哪些 claim 可以写入汇报，哪些 claim 必须禁止。

这也可以理解为对 reproducible STEM+ML infrastructure 的一次小规模实践。STEM+ML Primer 强调，原子尺度成像能力本身并不足以支撑可推广的 ML 研究；必须把结构数据量化、把数据和 metadata 组织清楚、把实验决策和失败过程记录下来。本项目的 ARA 文档体系正对应这一点：

- `selected_images.csv` 和 contact sheets 记录数据选择与人工复核。
- corrected centers 记录从图像到原子位置的结构量化结果。
- corrected Delaunay graphs 和 graph samples 记录从原子位置到可学习图表示的中间结构。
- metrics、diagnostics 和 failure registry 记录模型结果、失败模式和修正决策。
- skills 记录可复用操作经验，而不只保留一次性脚本。

因此，本项目的 ARA 文档、failure registry、evidence 和 skills 可以被理解为对“可复现 STEM+ML 基础设施”的一次局部实现。但这仍然不是自动化实验系统，也不是真实缺陷识别系统；它只是把工程复现链条和可审计科研记录组织起来。

当前有效链条记录在 `ara/REPRODUCTION_TRACE.md`，失败和 negative results 记录在 `ara/FAILURE_REGISTRY.md` 和 `ara/failure_registry.csv`。

## 10. 下一步工作

建议下一步优先级：

- 引入真实含缺陷 TEM 图像。
- 做人工 / 专家标注，明确 normal / vacancy / line defect ground truth。
- 在真实标签上重新训练 normal / vacancy / line defect 分类模型。
- 尝试更接近原文的 EGNN 结构，同时保留 enhanced coordinate injection 的可审计实现。
- 增加 ResNet patch baseline，用同一 split 和同一标签边界对照。
- 对接 ARA 平台或整理成可复用 skills，让后续复现实验可重放、可追踪、可审计。
