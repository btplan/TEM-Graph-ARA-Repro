# TEM Graph EGNN — 工程级复现

[![Python](https://img.shields.io/badge/python-3.11.9-blue.svg)](.python-version)
[![PyTorch](https://img.shields.io/badge/pytorch-2.12.0-red.svg)](https://pytorch.org/)

针对论文 *"Exploring Structure Diversity in Atomic Resolution Microscopy With Graph"* (Luo et al., Advanced Materials, 2025) 的工程级可复现研究。

> ⚠️ 原文源码和原始数据链接不可用，本项目目标是 **工程透明可审计**，而非数值级完全复现。不声称识别了真实 TEM 缺陷。

## 复现链条

```
TEM 图像 → 原子位置修正 → Delaunay 图 → Graph Sample → EGNN 分类 → ARA Trace
```

## 已完成范围

- ✅ **Stage 1**：TEM ImageNet v1.3 数据审计、manifest、contact sheet、12 张图像人工确认
- ✅ **Stage 2**：发现并修正 position 坐标顺序问题（`raw_xy` → `swapped_yx`）
- ✅ **Stage 3**：Corrected Delaunay atom graph + 人工 QA
- ✅ **Stage 4**：Hop=2 graph sample 提取（958 samples，834 主训练候选）
- ✅ **Stage 5**：Intensity-based synthetic 标签（2502 samples，三类均衡）
- ✅ **Stage 6**：EGNN ablation（with/without coordinates），暴露跨图像 domain shift
- ✅ **Stage 7**：Geometry-sensitive synthetic 标签（2502 samples）
- ✅ **Stage 8**：Geometry EGNN + Stage 8b enhanced geometry diagnostic
- ✅ **ARA**：SPEC、TASK_GRAPH、EVIDENCE、CLAIMS、FAILURE_REGISTRY、SKILLS 沉淀

## 关键发现

- position 文件原始 `raw_xy` 坐标解析错误，修正为 `swapped_yx` 后 overlay 准确
- Stage 5 intensity task：test `normal_f1=0`，存在严重 domain shift
- Stage 8b geometry task：enhanced EGNN with_coords test macro F1 = **1.0**，坐标信息可被模型利用
- 原 `outputs/stage2`/`outputs/stage3` 已作废，有效路径以 `corrected` 为准

## 项目结构

```
├── ara/                      # ARA 项目管理（SPEC、CLAIMS、EVIDENCE、FAILURE_REGISTRY、SKILLS）
├── ara_export/               # 导出包
│   ├── PAPER.md              #   完整阶段报告（中文）
│   ├── README.md             #   导出包说明
│   ├── logic/                #   问题定义、实验设计、claims、局限
│   ├── evidence/             #   图表、metrics、报告
│   ├── trace/                #   复现 trace、failure registry
│   ├── skills/               #   可复用 skill 定义
│   └── src/                  #   执行用源码和 configs
├── configs/                  # 各阶段 YAML 配置（stage1~8）
├── data/
│   ├── labels/               # 标签和 train/val/test split
│   ├── matminer/             # 材料上下文 metadata
│   └── selected_raw/         # 选中的 12 张图像及 position/radius 文件
├── outputs/                  # 各阶段输出（已上传，可直接查看）
├── papers/                   # 原始论文 + supplementary
├── reports/                  # 阶段报告与 checklist
├── scripts/                  # CLI 入口脚本
├── src/tem_graph_ara/        # 核心 Python 包
├── tests/                    # 测试套件
└── workspace_notes/          # 人工审阅笔记
```

## 环境要求

| 依赖 | 版本 |
|------|------|
| Python | 3.11.9 |
| PyTorch | 2.12.0+ |
| SciPy | 1.17.1 |
| scikit-learn | 1.9.0 |
| NumPy | (随 PyTorch 安装) |

> 使用纯 PyTorch EGNN 实现，不需要 torch-geometric。

详见 [environment.md](ara_export/src/environment.md)。

## 快速开始

```powershell
# 创建虚拟环境
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch scipy scikit-learn numpy pyyaml

# 按顺序运行各阶段（所有脚本接受 --config，随机种子 = 42）
.\.venv\Scripts\python.exe scripts\stage2c_prepare_corrected_centers.py --config configs\stage2c_corrected_centers.yaml
.\.venv\Scripts\python.exe scripts\stage3_corrected_build_delaunay_graphs.py --config configs\stage3_corrected_delaunay_graph.yaml
.\.venv\Scripts\python.exe scripts\stage4_extract_graph_samples.py --config configs\stage4_graph_samples.yaml
.\.venv\Scripts\python.exe scripts\stage5_build_synthetic_labels.py --config configs\stage5_synthetic_labels.yaml
.\.venv\Scripts\python.exe scripts\stage6_train_egnn.py --config configs\stage6_egnn_train.yaml --use_coords true
.\.venv\Scripts\python.exe scripts\stage6_train_egnn.py --config configs\stage6_egnn_train.yaml --use_coords false
# ... 继续至 Stage 8
```

## 数据说明

本项目使用 **TEM ImageNet v1.3** 作为替代图像来源。已选中的 12 张图像（`data/selected_raw/`）已包含在仓库中。

如需重新运行 Stage 1 数据审计，需下载完整 TEM ImageNet v1.3 数据集并放置于：

```
data/external/TEM-ImageNet-v1.3/
```

## 报告阅读顺序

1. [完整报告](reports/stage9_reproduction_report.md) / [短报告](reports/stage9_reproduction_report_short.md)
2. [PAPER.md](ara_export/PAPER.md)（中文完整报告）
3. [ARA SPEC](ara/SPEC.md)
4. [CLAIMS](ara/CLAIMS.md) / [EVIDENCE](ara/EVIDENCE.md)
5. [FAILURE_REGISTRY](ara/FAILURE_REGISTRY.md)

## 免责声明

- ❌ 不能声称识别真实 TEM 缺陷
- ❌ 不能声称 synthetic label 是真实 vacancy/defect 标签
- ❌ 不能声称复现了原文真实 MoS₂ vacancy F1
- ❌ 不能声称当前模型具备真实材料缺陷识别能力
