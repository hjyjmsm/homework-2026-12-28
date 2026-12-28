# 多模态课程作业仓库（Homework 2026）

本仓库用于提交《多模态》课程作业，当前包含两次作业：

| 作业 | 内容 | 位置 |
|---|---|---|
| 作业 1 | 实验一：基于多模态模型的噪声标签检测（CLIP 零样本） | [`Experiment1/`](Experiment1/) |
| 作业 2 | 本地 AI 智能文献与图像管理助手（Local Multimodal AI Agent） | [`Experiment2/`](Experiment2/) |

## 作业 1 快速导航

- **项目说明 / 文件索引 / 复现方式**：[`Experiment1/README.md`](Experiment1/README.md)
- **实验报告**：[`Experiment1/实验报告.md`](Experiment1/实验报告.md)
- **最终答案**：[`Experiment1/outputs/noisy_labels.csv`](Experiment1/outputs/noisy_labels.csv)、[`Experiment1/outputs/noisy_labels.json`](Experiment1/outputs/noisy_labels.json)
- **检测流程**：[`Experiment1/run_clip_detection.py`](Experiment1/run_clip_detection.py)；独立验证：[`Experiment1/check_consistency.py`](Experiment1/check_consistency.py)；结果整理与绘图：[`Experiment1/make_results.py`](Experiment1/make_results.py)、[`Experiment1/make_figures.py`](Experiment1/make_figures.py)

## 作业 2 快速导航

- **项目说明 / 安装与使用**：[`Experiment2/README.md`](Experiment2/README.md)
- **演示报告（PDF，含实机运行截图与测试汇总）**：[`Experiment2/docs/demo_report.pdf`](Experiment2/docs/demo_report.pdf)
- **统一入口**：[`Experiment2/main.py`](Experiment2/main.py)，支持 6 个命令行子命令：
  - `index_papers`：导入论文库（PDF 按页抽取、分块、向量化）
  - `index_images`：导入图片库（CLIP 图像向量）
  - `add_paper`：单篇论文自动分类并归档、同步索引
  - `organize_papers`：批量一键整理论文库
  - `search_paper`：语义搜索论文（返回文件 + 相似度 + 片段 + 页码；`--files-only` 仅返回文件列表）
  - `search_image`：以文搜图（中文/英文自然语言检索本地图片）

## 数据与模型说明

为保证仓库轻量，作业 1 的原始数据（441 张图片与标注文件，约 53MB）和作业 2 的测试数据（50 篇 arXiv 论文、COCO128 图片）、模型权重、虚拟环境与向量库均未提交；获取与重建方式分别见 [`Experiment1/README.md`](Experiment1/README.md) 和 [`Experiment2/README.md`](Experiment2/README.md) 第五节。

## 目录结构

```text
.
├── README.md                 # 本文件（作业总目录）
├── Experiment1/              # 作业 1：CLIP 零样本噪声标签检测
│   ├── README.md             # 说明与复现步骤
│   ├── 实验报告.md
│   ├── run_clip_detection.py # CLIP 检测主流程
│   ├── check_consistency.py  # synset 一致性交叉验证
│   ├── make_results.py       # 结果整理
│   ├── make_figures.py       # 绘图
│   └── outputs/              # 最终 50 张清单、全部 441 张得分、验证结果与配图
└── Experiment2/              # 作业 2：Local Multimodal AI Agent
    ├── main.py               # 统一命令行入口（6 个子命令）
    ├── requirements.txt
    ├── README.md             # 项目详细说明
    ├── src/                  # 核心模块
    ├── scripts/              # 数据/模型下载脚本
    └── docs/                 # 演示报告、实机运行截图、原始运行日志
```