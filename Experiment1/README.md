# 实验一：基于多模态模型的噪声标签检测（CLIP 零样本）

给定 441 张图片、97 个类别、其中 50 张标注错误，用 CLIP（ViT-L/14 + ViT-B/32 提示词集成）做零样本判别，输出 50 张噪声图片及其真实类别。

- **完整实验报告（含方法、公式、结果与 50 条清单节选）**：[`实验报告.md`](实验报告.md)
- **最终答案**：[`outputs/noisy_labels.csv`](outputs/noisy_labels.csv) / [`outputs/noisy_labels.json`](outputs/noisy_labels.json)
- **全部 441 张得分（便于复核阈值）**：[`outputs/clip_full_scores.csv`](outputs/clip_full_scores.csv)
- 其余输出：`outputs/clip_flagged_top50.csv`（纯 CLIP 排序前 50）、`outputs/synset_consistency_check.csv`（synset 一致性检查）、`outputs/table50.md`（50 条清单）、`outputs/examples.png`、`outputs/score_distribution.png`

## 结论摘要

| 项目 | 结果 |
|---|---|
| 噪声检测 | CLIP 零样本打分（margin = 标注类与最强竞争类的对数概率间隔）+ 类内原型一致性，取最可疑 50 张 |
| margin 区间 | 判为噪声 50 张：−22.2 ~ −10.1；保留 391 张：−2.34 ~ +15.2；两组间空档 7.75，无样本落入 |
| 真实标签 | 49/50 由 CLIP top-1 直接给出；1 张 `n03759954_18744.JPEG`（黑白演唱会照片）人工看图修正为 `microphone, mike` |
| 独立验证 | 文件名 synset 一致性检查（完全不依赖模型）同样得到 50 张，与 CLIP top-50 **完全重合**（TP=50，precision=1.0，recall=1.0） |
| 运行环境与耗时 | RTX 3050 Laptop 4GB，全流程约 2 分钟（含两个 CLIP 模型特征提取与打分） |

## 文件说明

| 文件 | 说明 |
|---|---|
| `run_clip_detection.py` | CLIP 零样本噪声标签检测主流程，输出 `outputs/clip_flagged_top50.csv` 与 `outputs/clip_full_scores.csv` |
| `check_consistency.py` | 独立的 synset 一致性交叉验证，输出 `outputs/synset_consistency_check.csv` |
| `make_results.py` | 结果整理，生成最终 `outputs/noisy_labels.csv` / `.json` |
| `make_figures.py` | 绘制 `outputs/score_distribution.png` 与 `outputs/examples.png` |
| `实验报告.md` | 实验报告（含 50 条清单节选） |
| `outputs/` | 最终答案、全部得分、验证结果、清单与配图 |

## 复现方式

> 原始数据（`experiment_1_infos.json`、`Experiment1_Image.zip`、解压后的 441 张图，约 53MB）体积较大，**未纳入仓库**。复现时请将原始数据目录放到本目录下的 `Experiment1/Experiment1/`（即 `Experiment1/Experiment1/experiment_1_infos.json`、`Experiment1/Experiment1/Experiment1_Image.zip`，脚本会自动解压图片）。

环境：`pytorch` conda 环境（Python 3.12、torch 2.5.0+cu121、transformers 4.46.3），首次运行需联网下载 CLIP 权重（可设 `HF_ENDPOINT=https://hf-mirror.com`）。

```bash
python run_clip_detection.py     # 特征提取 + 打分 + 输出 outputs/clip_flagged_top50.csv
python check_consistency.py      # synset 一致性交叉验证
python make_results.py           # 生成最终 noisy_labels.csv / .json
python make_figures.py           # 生成两张配图
```