# -*- coding: utf-8 -*-
"""全局配置：路径、模型名、分块参数都可以通过环境变量覆盖。"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _is_ascii(p: Path | str) -> bool:
    return str(p).isascii()


def _resolve_data_dir() -> tuple[Path, str]:
    """决定数据目录，并返回说明文字。

    已知限制：ChromaDB 1.x 的磁盘 HNSW 索引在含中文等非 ASCII 字符的路径下无法加载
    （重启后报 "Error loading hnsw index"）。因此当项目路径含中文时，向量库自动
    放到纯英文路径下；仍可用环境变量 MMA_DATA_DIR 手动指定。
    """
    env = os.environ.get("MMA_DATA_DIR")
    if env:
        return Path(env), ""
    default = PROJECT_ROOT / "data"
    if _is_ascii(default):
        return default, ""
    if os.name == "nt":
        candidates = [
            Path(os.environ.get("LOCALAPPDATA", "")) / "LocalMultimodalAgent" / "data",
            Path(os.environ.get("PUBLIC", "")) / "LocalMultimodalAgent" / "data",
            Path(os.environ.get("SystemDrive", "C:") + "\\") / "LocalMultimodalAgent_data",
        ]
    else:
        home = Path.home()
        candidates = [
            home / ".local" / "share" / "LocalMultimodalAgent" / "data",
            Path("/tmp") / "LocalMultimodalAgent" / "data",
        ]
    for cand in candidates:
        if str(cand) and _is_ascii(cand):
            return cand, f"[提示] 项目路径含中文，ChromaDB 在中文路径下无法持久化，向量库自动存放于: {cand}"
    return default, ""


# 数据目录：向量库 + 已索引清单（默认 <项目根>/data；项目路径含中文时自动改用英文路径）
DATA_DIR, DATA_DIR_NOTE = _resolve_data_dir()
CHROMA_DIR = DATA_DIR / "chroma"
MANIFEST_PATH = DATA_DIR / "manifest.json"

PAPER_COLLECTION = "papers"
IMAGE_COLLECTION = "images"

# 文本嵌入模型：默认 BAAI/bge-m3（多语言检索效果最好；模型约 2.3GB，GPU 上启用 fp16）
# 低配/纯 CPU 机器可通过环境变量换成轻量模型：
#   MMA_TEXT_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2  (约 470MB，速度快，精度略低)
TEXT_MODEL_NAME = os.environ.get("MMA_TEXT_MODEL", "BAAI/bge-m3")

# 本地模型目录：scripts/download_models.py 会把 bge-m3 从 ModelScope 下载到这里，
# sentence-transformers 加载时会优先使用该本地目录（不依赖 HuggingFace 网络）
LOCAL_MODELS_DIR = DATA_DIR.parent / "models"
LOCAL_TEXT_MODEL_DIR = LOCAL_MODELS_DIR / "bge-m3"

# 图像嵌入模型（图像侧）与其多语言文本侧（文字侧）
CLIP_IMAGE_MODEL_NAME = os.environ.get("MMA_CLIP_IMAGE_MODEL", "clip-ViT-B-32")
CLIP_TEXT_MODEL_NAME = os.environ.get(
    "MMA_CLIP_TEXT_MODEL", "sentence-transformers/clip-ViT-B-32-multilingual-v1"
)

# PDF 分块参数（按“词”计）
CHUNK_WORDS = int(os.environ.get("MMA_CHUNK_WORDS", "220"))
CHUNK_OVERLAP = int(os.environ.get("MMA_CHUNK_OVERLAP", "50"))

# 支持的图片后缀
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# 自动分类：未指定 --backend 时的默认后端（embedding 离线 / llm 需配置 DEEPSEEK_API_KEY）
DEFAULT_CLASSIFY_BACKEND = os.environ.get("MMA_CLASSIFY_BACKEND", "embedding")
DEEPSEEK_BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DEEPSEEK_MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")


def ensure_data_dirs() -> None:
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)