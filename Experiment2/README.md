# 本地 AI 智能文献与图像管理助手 (Local Multimodal AI Agent)

基于 Python 的本地多模态 AI 助手：用**语义搜索**和**自动分类**管理本地 PDF 文献与图片素材，告别“只能按文件名搜索”。所有向量与索引都保存在本机，除可选的大模型分类/RAG 问答外**完全离线运行**。

- 统一命令行入口 `main.py`，6 个核心子命令覆盖作业全部要求
- 论文：语义搜索（返回**文件 + 最佳片段 + 页码**）、只返回文件列表、单篇自动归类归档、整目录“一键整理”
- 图片：以文搜图（**中文**/英文自然语言描述均可） 
- 支持增量索引：重复执行不会重复入库；论文移动/整理后索引自动同步

---

## 一、核心功能

| 功能 | 对应命令 | 说明 |
|---|---|---|
| 导入论文库 | `python main.py index_papers <dir>` | 递归扫描目录下全部 PDF，按页抽取文字、滑窗分块（默认 220 词/重叠 50 词）并写入向量库 |
| 导入图片库 | `python main.py index_images <dir>` | 递归扫描 jpg/png/webp/bmp，用 CLIP 提取图像向量写入向量库 |
| 添加/分类论文 | `python main.py add_paper <path> --topics "CV,NLP,RL"` | 读取论文标题+摘要，判断最匹配的主题，**移动**到 `<原目录>/<主题>/` 子文件夹；可选 `--copy` 复制、`--dry-run` 预览 |
| 批量整理论文 | `python main.py organize_papers <dir> --topics "CV,NLP,RL"` | 对混乱目录“一键整理”：扫描全部 PDF → 逐篇识别主题 → 归档到对应子文件夹，并打印整理前后统计；重复运行自动跳过已整理文件 |
| 搜索论文 | `python main.py search_paper "问题"` | 语义检索最相关论文，返回文件名、相似度、**最佳片段所在页码与原文片段**；`--files-only` 仅返回文件列表；`--topk`、`--json` 可选 |
| 以文搜图 | `python main.py search_image "海边的日落"` | 用自然语言描述检索本地图片库，返回 Top-K 图片路径、相似度、尺寸；`--topk`、`--json` 可选 |

---

## 二、运行效果预览

> 以下均为 Windows 11 + Windows Terminal 的**实机运行截图**（仅裁去窗口下方空白；原始运行日志见 [`docs/run_logs/`](docs/run_logs/)，完整演示报告见 [`docs/demo_report.pdf`](docs/demo_report.pdf)）。运行环境：RTX 3050 Laptop 4GB / Python 3.12 / torch 2.5.0+cu121。

### 1. 论文语义搜索（返回片段 + 页码）

![论文语义搜索](docs/screenshots/02_search_paper.png)

### 2. 批量整理：一键归档 50 篇论文

![批量整理](docs/screenshots/04_organize_papers.png)

![整理后的目录结构](docs/screenshots/05_folder_structure.png)

### 3. 以文搜图（中文自然语言 → 本地图片）

![以文搜图终端输出](docs/screenshots/07a_search_image_sunset.png)

![检索命中的 COCO128 原图](docs/screenshots/07c_search_image_hits.png)

---

## 三、技术选型

| 模块 | 选型 | 说明 |
|---|---|---|
| PDF 解析 | **PyMuPDF (fitz)** | 按页抽取文字，保留页码信息，支撑“返回片段/页码”；扫描版无文字层的 PDF 会提示失败并跳过 |
| 文本嵌入 | **BAAI/bge-m3**（1024 维，多语言） | 中→英跨语言检索效果好（见下方对比）；GPU 自动启用 fp16（速度约 3 倍，余弦误差 <0.002）；约 2.3GB，从 ModelScope 下载 |
| 文本嵌入（轻量备选） | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`（384 维） | 约 470MB，索引 50 篇约 45 秒，精度略低；设置环境变量 `MMA_TEXT_MODEL` 即可切换（切换模型后需 `--rebuild`） |
| 图像嵌入 | **CLIP `openai/clip-vit-base-patch32`**（经 SentenceTransformers `clip-ViT-B-32` 加载，512 维） | OpenAI 经典图文匹配模型，约 600MB |
| 图像检索文字侧 | **`sentence-transformers/clip-ViT-B-32-multilingual-v1`** | 多语言 CLIP 文本编码器，与图像侧处于同一向量空间，中文描述可直接检索图片 |
| 向量数据库 | **ChromaDB**（PersistentClient，嵌入式） | 两个集合：`papers`（块级向量）/`images`（图级向量），余弦距离；向量由本项目自己计算后传入 |
| 自动分类 | **主题原型向量相似度**（离线） | 为常见主题（CV/NLP/RL/Multimodal/Generative/Embodied/LLM 及中文别名）内置英文主题描述，与“标题×2 + 摘要”向量算余弦相似度取最高；未预置的主题自动使用通用描述仍可分类 |
| 自动分类（可选进阶） | DeepSeek API（`--backend llm`） | OpenAI 兼容接口，需设置 `DEEPSEEK_API_KEY`；不可用时自动回退本地方案 |
| 元数据/增量 | `manifest.json` + 文件 SHA256（与向量库同放在数据目录） | 记录已索引文件哈希、块数、标题等；重复 `index_papers/index_images` 自动跳过未变化文件 |
| 命令行 | Python `argparse` 子命令 | `python main.py <command> ...` |

**为什么文本嵌入从 MiniLM 换成了 bge-m3？** 实测 8 条中文查询在 50 篇英文论文上的 Top-1 命中：MiniLM 约 5/8，bge-m3 约 8/8（索引 5099 块：GPU fp16 约 3–4 分钟；MiniLM 约 45 秒）。低配 / 纯 CPU 机器可切回 MiniLM。

---

## 四、目录结构

```
LocalMultimodalAgent/
├── main.py                      # 统一命令行入口（6 个子命令）
├── requirements.txt             # 依赖清单（含已验证版本）
├── README.md
├── docs/
│   ├── demo_report.pdf          # 演示报告（运行截图 + 测试汇总）
│   ├── screenshots/             # Windows Terminal 实机运行截图（PNG）
│   └── run_logs/                # 各命令的真实运行输出文本
├── scripts/
│   ├── download_papers.py       # 下载附录 50 篇 arXiv 论文到 datasets/papers_corpus/
│   └── download_models.py       # 从 ModelScope 下载 bge-m3 到本地模型目录
├── src/
│   ├── config.py                # 路径、模型名、分块参数（均可用环境变量覆盖）
│   ├── embedder.py              # 文本/图像/图像查询编码封装（模型懒加载）
│   ├── pdf_utils.py             # PDF 按页抽取、滑窗分块、标题/摘要提取
│   ├── classifier.py            # 主题种子描述 + 向量相似度分类
│   ├── paper_manager.py         # 论文索引 / 搜索 / add_paper / organize_papers
│   ├── image_manager.py         # 图片索引 / 以文搜图
│   ├── llm_backend.py           # 可选：DeepSeek 分类 / RAG 问答
│   ├── store.py                 # ChromaDB 客户端 + manifest 清单
│   └── utils.py                 # 哈希、路径、防重名等工具
├── datasets/                    # （gitignore，需自行下载）测试数据
│   ├── papers_corpus/           # 50 篇论文（整理后会变为 CV/ NLP/ RL/ ... 子目录）
│   └── images/coco128/images/train2017/
└── data/ 或系统数据目录          # （gitignore，可重新生成）向量库 + manifest.json
```

> 运行后会多出 `data/`（向量库、清单）与 `.venv/`（可选）。它们都已写入 `.gitignore`，**不会提交到仓库**。

---

## 五、环境配置与依赖安装

- 操作系统：Windows / macOS / Linux（本项目在 Windows 11 + PowerShell 验证）
- Python ≥ 3.10（验证版本 3.12）
- 内存 ≥ 8GB；磁盘预留 ≥ 5GB（模型 + 数据）；GPU 可选（NVIDIA 4GB 显存即可明显加速）

```bash
# 1) 创建并激活环境
conda create -n multimodal python=3.12 -y
conda activate multimodal

# 2) 安装 PyTorch（按本机 CUDA 版本选择；CPU 机器可跳过 --index-url 直接装 CPU 版）
pip install torch==2.5.0 torchvision==0.20.0 --index-url https://download.pytorch.org/whl/cu121

# 3) 安装项目依赖
pip install -r requirements.txt
```

**关于下载模型（国内网络）**

- 程序内置默认环境变量 `HF_ENDPOINT=https://hf-mirror.com`，首次运行会自动经镜像下载 CLIP 相关模型（约 1GB）。
- 默认文本模型 `BAAI/bge-m3`（约 2.3GB）推荐用脚本从 **ModelScope** 下载（比 HF 镜像更稳定）：
  ```bash
  python scripts/download_models.py          # 下载到本地模型目录；重复执行自动跳过已有文件
  ```
  下载完成后程序会**自动优先加载本地目录**，不再访问网络。
- 如需更换镜像/代理：`set HF_ENDPOINT=https://hf-mirror.com`（Windows）或 `export HF_ENDPOINT=...`。
- 低配机器（纯 CPU / 内存紧张）：改用轻量文本模型（约 470MB，会自动从 HF 镜像下载），**切换模型后需要重建索引**：
  ```powershell
  $env:MMA_TEXT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
  python main.py index_papers datasets/papers_corpus --rebuild
  ```

**准备测试数据（数据集不提交到仓库）**

```bash
# 50 篇论文（来自作业附录的 arXiv 链接，自动重试，已存在自动跳过）
python scripts/download_papers.py --workers 4          # -> datasets/papers_corpus/

# 128 张图片：下载 coco128.zip 解压，使用其中 images/train2017/
#   https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip
#   （GitHub 直连不稳定时可在地址前拼接 https://ghproxy.net/ 加速）
#   -> datasets/images/coco128/images/train2017/
```

---

## 六、详细使用说明（命令行示例）

所有命令均在项目根目录执行；`python` 指已激活的虚拟环境解释器（Windows 下为 `.venv\Scripts\python.exe` 或 `conda activate` 后的 `python`）。

### 1. 导入论文库

```bash
python main.py index_papers datasets/papers_corpus
python main.py index_papers datasets/papers_corpus --rebuild   # 清空旧索引后重建（更换嵌入模型后必须执行）
```

输出示例（节选）：

```
[  1/50] 已索引: 01_Deep_Residual_Learning_for_Image_Recognition.pdf -> 57 块 / 12 页
...
[ 50/50] 已索引: 50_Qwen-VLA_Unifying_Vision-Language-Action_Modeling_across_Tasks_Environ.pdf -> 115 块 / 34 页
索引完成: 新索引 50 篇，跳过 0 篇，失败 0 篇，共 5099 个向量块，用时 221.2s
```

![论文索引](docs/screenshots/01_index_papers.png)

### 2. 搜索论文（语义搜索）

```bash
python main.py search_paper "Transformer 的核心架构是什么？" --topk 3
python main.py search_paper 扩散模型 如何生成图像 --topk 5      # 不加引号也可以，多个词自动拼接
python main.py search_paper "检索增强生成" --topk 5 --files-only   # 文件索引模式：只返回文件路径
python main.py search_paper "reinforcement learning" --topk 3 --json   # 机器可读 JSON
```

输出示例：

```
查询: Transformer 的核心架构是什么？
最相关的 3 篇论文:

[1] 11_Attention_Is_All_You_Need.pdf
    相似度: 0.6231 | 最佳片段位置: 第 3 页
    路径: .../datasets/papers_corpus/.../11_Attention_Is_All_You_Need.pdf
    片段: Transformer follows this overall architecture using stacked self-attention ... Encoder: The encoder is composed of a stack of N = 6 identical layers. ...
```

- 检索方式：查询编码为向量 → 在 5099 个文本块中取最相似的若干块（余弦相似度）→ **按文件聚合取最高分** → 返回 Top-K 文件及该文件最匹配的块（含页码与片段）。
- 中文提问可直接检索英文论文（多语言嵌入）。

文件索引模式（`--files-only`）仅返回相关文件路径：

![文件索引模式](docs/screenshots/08_search_paper_files_only.png)

### 3. 添加/分类单篇论文

```bash
# 识别主题并移动到对应子文件夹，同时同步索引
python main.py add_paper path/to/new_paper.pdf --topics "CV,NLP,RL"

# 只预览不移动 / 复制而不是移动 / 使用 DeepSeek 大模型辅助分类（可选）
python main.py add_paper path/to/new_paper.pdf --topics "CV,NLP,RL" --dry-run
python main.py add_paper path/to/new_paper.pdf --topics "CV,NLP,RL" --copy
python main.py add_paper path/to/new_paper.pdf --topics "CV,NLP,RL" --backend llm
```

输出示例：

```
论文: new_paper.pdf
识别标题: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning
候选主题: CV, NLP, RL
分类结果: RL  （依据: 余弦相似度 0.587（次高: NLP=0.575, CV=0.519））
目标目录: .../new_paper 所在目录/RL
已移动到: .../RL/new_paper.pdf
索引已同步更新。
```

![添加/分类论文](docs/screenshots/03_add_paper.png)

### 4. 批量整理论文库（一键整理）

```bash
python main.py organize_papers datasets/papers_corpus --topics "CV,NLP,RL,Multimodal,Generative,Embodied,LLM"
python main.py organize_papers datasets/papers_corpus --topics "CV,NLP,RL" --dry-run   # 先预览每篇的归类结果
python main.py organize_papers datasets/papers_corpus --topics "CV,NLP,RL" --copy     # 复制保留原目录
```

整理后的目录结构（实际运行结果，见下方截图）：

```
datasets/papers_corpus/                                  共 50 篇
├── CV/          11 篇   ResNet, ViT, YOLO, DETR, Mask R-CNN, MAE, DINOv3, SAM, SAM 3, Florence-2, V-JEPA 2.1
├── NLP/          5 篇   Attention Is All You Need, BERT, Sentence-BERT, DPR, RAG
├── LLM/          8 篇   GPT-3 (Few-Shot Learners), Llama 3, DeepSeek-R1, Qwen3, DeepSeek-V4, GPT-4,
│                        Visual Instruction Tuning, Qwen3-VL
├── Multimodal/   8 篇   DINOv2, CLIP, BLIP, BLIP-2, Flamingo, SigLIP, SigLIP 2, V-JEPA 2
├── Generative/  10 篇   VAE, GAN, DDPM, DDIM, LDM, DiT, Flow Matching, Rectified Flow, Wan, Mage-Flow
├── RL/           4 篇   DQN (Playing Atari), PPO, SAC, World Models
└── Embodied/     4 篇   RT-2, OpenVLA, π₀, Qwen-VLA
```

> 说明：约 45/50 篇的归属毫无争议；其余约 5 篇是跨领域边界论文——DINOv2 / Florence-2 / V-JEPA 2.1 属于视觉自监督与视觉基础模型（也常被归为多模态），Visual Instruction Tuning（LLaVA）与 Qwen3-VL 是“视觉 + 大语言模型”的多模态大模型（候选里没有单独的多模态大模型类时归入 LLM 也合理）。若需更严格的多模态/LLM 区分，可用 `--backend llm` 或把 `--topics` 拆得更细（如增加 `VLM`）。

![整理后的目录结构](docs/screenshots/05_folder_structure.png)

- 已在 `<dir>/<主题>/` 直下目录中的 PDF 会被视为“已整理”自动跳过，重复执行幂等。
- `--topics` 可传任意主题名（如 `"CV,NLP,RL,推荐系统"`），未预置的主题也能参与分类。

### 5. 导入图片库

```bash
python main.py index_images datasets/images/coco128/images/train2017
```

输出示例：

```
共发现图片 128 张：待索引 128 张，已是最新跳过 0 张
  已索引 16/128
  ...
图片索引完成: 新索引 128 张，跳过 0 张，失败 0 张，图片库共 128 张，用时 14.3s
```

### 6. 以文搜图

```bash
python main.py search_image "海边的日落" --topk 5
python main.py search_image "a giraffe" --topk 3
python main.py search_image "红色双层巴士" --topk 3 --json
```

输出示例：

```
查询: 海边的日落
最匹配的 5 张图像:

[1] 000000000520.jpg   相似度: 0.2493   尺寸: 640x480
    路径: .../datasets/images/coco128/images/train2017/000000000520.jpg
...
```

![图片索引](docs/screenshots/06_index_images.png)

### 参数速查

| 命令 | 必选参数 | 可选参数 |
|---|---|---|
| `index_papers` | `dir_path` | `--rebuild` |
| `index_images` | `dir_path` | `--rebuild` |
| `add_paper` | `path`、`--topics "A,B,C"` | `--copy`、`--dry-run`、`--backend embedding\|llm` |
| `organize_papers` | `dir_path`、`--topics "A,B,C"` | `--copy`、`--dry-run`、`--backend embedding\|llm` |
| `search_paper` | `query` | `--topk N`（默认 5）、`--files-only`、`--json` |
| `search_image` | `query` | `--topk N`（默认 5）、`--json` |

`python main.py -h` / `python main.py <command> -h` 可查看内置帮助。

---

## 七、实现原理简述

1. **论文索引入库**：PyMuPDF 逐页抽取文字 → 去掉多余空白并合并断词 → 按“词”滑窗切成 220 词的小块（相邻块重叠 50 词），每块记录起止页码 → bge-m3 编码（CUDA 上 fp16）→ 存入 ChromaDB 的 `papers` 集合，元数据含 `path/file_name/page_start/page_end/title`。清单文件记录每篇文件的 SHA256、块数与标题，重复运行时未变化的文件直接跳过。
2. **语义搜索**：查询文本用同一文本模型编码 → 在 `papers` 集合取余弦最相似的前若干块 → 以文件为单位聚合（取该文件最高分块作为文件得分）→ 返回 Top-K 文件，并给出最佳块的页码与去掉换行的原文片段。`--files-only` 仅输出文件路径列表。
3. **自动分类**：取论文“标题×2 + 首页/第二页前 1800 字符”作为分类文本 → 与各候选主题的种子描述向量（内置 7 个常见领域英文描述，中文别名如“计算机视觉/强化学习/具身智能”自动映射；未预置主题使用通用描述）计算余弦相似度 → 取最高者。`--backend llm` 时改由 DeepSeek 在候选主题中选择，失败自动回退。
4. **归档与索引同步**：`add_paper`/`organize_papers` 移动文件后，会删除旧路径的向量与清单项，并在新路径下重建向量（`--copy` 则保留原路径索引）；目标同名文件自动追加 `_1`、`_2` 后缀，绝不覆盖。
5. **以文搜图**：图像经 CLIP 图像编码器（`clip-ViT-B-32`，512 维）；查询经多语言 CLIP 文本编码器（`clip-ViT-B-32-multilingual-v1`，512 维，与其共享向量空间）→ 在 `images` 集合做余弦 Top-K。图片按路径+内容哈希去重，增量索引。

---

## 八、演示结果汇总

| 测试项 | 结果 |
|---|---|
| 论文数据 | 附录 50 篇 arXiv 论文全部下载成功（50/50），共 5099 个文本块 |
| 论文语义搜索（中文提问） | 8 条代表性查询中 7–8 条 Top-1 正确（如“Transformer 的核心架构是什么？”→ *Attention Is All You Need*；“目标检测的实时方法”→ *YOLO*；“视觉语言动作模型控制机器人”→ *RT-2*；“图像分割的大模型”→ *Segment Anything*） |
| 批量整理（7 个主题） | 50 篇全部归档成功，0 失败；分布 CV 11 / NLP 5 / LLM 8 / Multimodal 8 / Generative 10 / RL 4 / Embodied 4；约 45/50 归属完全准确，其余 5 篇为跨领域边界论文且归属合理；再次运行 50 篇全部识别为“已整理”跳过 |
| 单篇 add_paper | 临时改名论文 `new_paper.pdf`（DeepSeek-R1）在 `CV,NLP,RL` 中被分到 `RL/` 并正确移动 |
| 图片数据 | COCO128 共 128 张，索引 128/128 成功，0 失败，用时 14.3s |
| 以文搜图 | 中文“海边的日落”→ 第 1 张为落日水面场景；“红色双层巴士”→ Top-3 均为 bus；“一只狗”→ Top-5 均为 dog；英文 “a giraffe”→ Top-4 均为 giraffe |

完整截图、运行日志与测试说明见 [`docs/demo_report.pdf`](docs/demo_report.pdf)。

---

## 九、注意事项与常见问题 (FAQ)

**Q1：数据（向量库）存在哪里？为什么报“项目路径含中文”？**
ChromaDB 1.x 的磁盘 HNSW 索引在包含中文等非 ASCII 字符的路径下无法重新加载（重启后报 `Error loading hnsw index`，这是其已知限制）。程序会自动检测：若项目路径含中文，就把数据目录切换到纯英文路径 `%LOCALAPPDATA%\LocalMultimodalAgent\data`（启动时会打印提示）。也可手动指定：`set MMA_DATA_DIR=D:\mma_data`。**代码、数据集仍留在项目目录**，只是向量库存放位置变了；换机器重新运行 `index_papers` 即可重建。

**Q2：为什么首次运行很慢？**
首次需要下载模型：CLIP 图像模型 + 多语言文本模型（约 1GB，来自 hf-mirror 镜像）；bge-m3（约 2.3GB）请先运行 `python scripts/download_models.py` 从 ModelScope 下载到本地。之后不会再联网。索引 50 篇论文 GPU 约 4 分钟、CPU 会明显更慢；可改用 MiniLM 轻量模型（见第五节）。

**Q3：`transformers` 装到了 5.x 报错 `NameError: name 'nn' is not defined`？**
transformers 5.x 要求 torch ≥ 2.6。torch 2.5 环境请锁定 `requirements.txt` 中的 `transformers==4.46.3`、`tokenizers==0.20.4`、`sentence-transformers==3.4.1`（或将 torch 升级到 ≥2.6）。

**Q4：ChromaDB 数据损坏 / 想从头重建？**
删除数据目录（`data/` 或 `%LOCALAPPDATA%\LocalMultimodalAgent\data`），或对论文/图片分别执行 `--rebuild`。注意清单 `manifest.json` 与向量库在同一目录，应一起清理。

**Q5：LLM 进阶功能怎么启用？**
```powershell
$env:DEEPSEEK_API_KEY = "sk-xxxx"      # 也支持 DEEPSEEK_BASE_URL / DEEPSEEK_MODEL 自定义
python main.py add_paper paper.pdf --topics "CV,NLP,RL" --backend llm
```
未配置 Key 时功能不受影响（默认使用离线 `embedding` 后端）。

**Q6：`index_papers` 对个别 PDF 报“未能提取到文字”？**
该 PDF 可能是纯扫描图片版（没有文字层），程序会记录失败并继续处理其他文件，不影响索引结果；不影响作业给的 50 篇论文（全部成功）。

**Q7：搜索相似度数值为什么是 0.5～0.7 之间？**
这是余弦相似度原值（bge-m3 向量文本间通常 0.4–0.7 为高相关），只用于同一查询下排序，不代表百分比概率。

---

## 十、已知限制与可扩展方向

- 分类基于“主题描述原型”，对边界论文（如 *Visual Instruction Tuning* 同时属于 Multimodal 与 LLM）给出单一归属，可用 `--backend llm` 提升或调整 `--topics` 粒度。
- 仅解析 PDF 文字层，不处理扫描版 OCR；表格/公式排版会被抽取为线性文本，可能影响片段可读性。
- 以文搜图使用 CLIP ViT-B/32（英文图文对齐 + 多语言文本侧），对颜色/数量等细粒度属性不敏感；中文查询效果略弱于英文，可换用更强的中文 CLIP / SigLIP 模型。
- 可扩展方向：Gradio 网页界面、RAG 问答（项目已内置 `llm_backend.answer` 可直接接检索片段）、对论文生成摘要/标签、支持 Markdown/Word 文档入库。

---

## 十一、数据与致谢

- 50 篇论文：作业附录提供的 arXiv 链接，`scripts/download_papers.py` 逐篇下载。
- 128 张图片：Ultralytics [COCO128](https://docs.ultralytics.com/datasets/detect/coco128)（COCO 数据集的 128 张小样本）。
- 模型：BAAI（bge-m3）、OpenAI CLIP、SentenceTransformers 组织的中文/多语言 CLIP 文本适配模型。
- 数据库：ChromaDB；PDF 解析：PyMuPDF。