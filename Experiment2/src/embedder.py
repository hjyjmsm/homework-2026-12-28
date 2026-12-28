# -*- coding: utf-8 -*-
"""嵌入模型封装：论文/查询文本、图片三个编码入口，模型按需懒加载。

- 文本嵌入: paraphrase-multilingual-MiniLM-L12-v2 (384 维，中英双语)
- 图像嵌入: clip-ViT-B-32 的图像侧 (512 维)
- 图像检索的文字侧: clip-ViT-B-32-multilingual-v1 (512 维，与图像侧同一向量空间)
"""
from __future__ import annotations

import os

# 必须在导入 sentence_transformers / huggingface_hub 之前设置：国内默认走 hf-mirror 镜像
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "180")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import logging
from pathlib import Path

import numpy as np

from . import config

logging.getLogger("sentence_transformers").setLevel(logging.ERROR)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)

_MODEL_CACHE: dict[str, object] = {}
_DEVICE: str | None = None


def _device() -> str:
    global _DEVICE
    if _DEVICE is None:
        import torch

        _DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    return _DEVICE


def _get_model(name: str, kind: str):
    key = f"{kind}:{name}"
    if key not in _MODEL_CACHE:
        import torch
        from sentence_transformers import SentenceTransformer

        kwargs = {}
        if kind == "text" and _device() == "cuda":
            kwargs["model_kwargs"] = {"torch_dtype": torch.float16}  # 半精度推理，速度约 3 倍
        model = SentenceTransformer(name, device=_device(), **kwargs)
        if kind == "text":
            model.max_seq_length = 512  # 检索用截断长度，避免个别超长块拖慢整体
        _MODEL_CACHE[key] = model
    return _MODEL_CACHE[key]


def _text_model_source() -> str:
    """默认 bge-m3 优先用本地模型目录（由 scripts/download_models.py 下载）。"""
    if config.TEXT_MODEL_NAME == "BAAI/bge-m3":
        local = config.LOCAL_TEXT_MODEL_DIR
        if (local / "config.json").exists() and (local / "pytorch_model.bin").exists():
            return str(local)
    return config.TEXT_MODEL_NAME


def encode_texts(texts: list[str], is_query: bool = False) -> np.ndarray:
    """论文文本或查询文本 -> 归一化向量（bge-m3 为 1024 维）。"""
    model = _get_model(_text_model_source(), "text")
    vecs = model.encode(
        texts,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    return np.asarray(vecs, dtype=np.float32)


def encode_images(paths: list[str | Path]) -> np.ndarray:
    """图片 -> 归一化向量 (N, 512)。"""
    from PIL import Image

    model = _get_model(config.CLIP_IMAGE_MODEL_NAME, "image")
    images = []
    for p in paths:
        with Image.open(p) as im:
            images.append(im.convert("RGB"))
    vecs = model.encode(
        images,
        batch_size=16,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    return np.asarray(vecs, dtype=np.float32)


def encode_image_query(query: str) -> np.ndarray:
    """中文/英文自然语言描述 -> 归一化向量 (512)，与 encode_images 同一空间。"""
    model = _get_model(config.CLIP_TEXT_MODEL_NAME, "clip_text")
    vec = model.encode(
        [query],
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    return np.asarray(vec, dtype=np.float32)