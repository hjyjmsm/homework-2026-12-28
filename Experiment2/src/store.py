# -*- coding: utf-8 -*-
"""持久化层：ChromaDB 向量库 + JSON 清单（记录已索引文件的哈希，支持跳过重复文件）。"""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from . import config

_LOCK = threading.Lock()
_CLIENT = None
_MANIFEST: dict[str, Any] | None = None


def get_client():
    """Chroma 持久化客户端（单例）。"""
    global _CLIENT
    if _CLIENT is None:
        import chromadb
        from chromadb.config import Settings

        config.ensure_data_dirs()
        _CLIENT = chromadb.PersistentClient(
            path=str(config.CHROMA_DIR),
            settings=Settings(anonymized_telemetry=False, allow_reset=False),
        )
    return _CLIENT


def get_collection(name: str):
    client = get_client()
    return client.get_or_create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"},
        embedding_function=None,  # 向量全部由我们自己算好传入
    )


def _load_manifest() -> dict[str, Any]:
    global _MANIFEST
    if _MANIFEST is None:
        if config.MANIFEST_PATH.exists():
            try:
                _MANIFEST = json.loads(config.MANIFEST_PATH.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                _MANIFEST = {}
        else:
            _MANIFEST = {}
        _MANIFEST.setdefault("papers", {})
        _MANIFEST.setdefault("images", {})
    return _MANIFEST


def save_manifest() -> None:
    with _LOCK:
        config.ensure_data_dirs()
        config.MANIFEST_PATH.write_text(
            json.dumps(_load_manifest(), ensure_ascii=False, indent=1), encoding="utf-8"
        )


def manifest_section(kind: str) -> dict[str, Any]:
    """kind: 'papers' 或 'images'"""
    return _load_manifest().setdefault(kind, {})


def manifest_get(kind: str, path_key: str) -> dict[str, Any] | None:
    return manifest_section(kind).get(path_key)


def manifest_set(kind: str, path_key: str, value: dict[str, Any]) -> None:
    manifest_section(kind)[path_key] = value


def manifest_pop(kind: str, path_key: str) -> dict[str, Any] | None:
    return manifest_section(kind).pop(path_key, None)


def collection_count(name: str) -> int:
    try:
        return get_collection(name).count()
    except Exception:  # noqa: BLE001
        return 0


def reset_collection(name: str) -> None:
    """删除并重建集合（--rebuild 时使用）。"""
    try:
        get_client().delete_collection(name)
    except Exception:  # noqa: BLE001
        pass
    get_collection(name)


def shutdown() -> None:
    """进程退出前调用：保存清单并关闭 Chroma 客户端（触发 HNSW 索引刷盘）。"""
    global _CLIENT
    try:
        save_manifest()
    except Exception:  # noqa: BLE001
        pass
    if _CLIENT is not None:
        try:
            _CLIENT.close()
        except Exception:  # noqa: BLE001
            pass
        _CLIENT = None


def delete_by_path(collection_name: str, path_key: str) -> None:
    """删除某个文件对应的全部向量（文件移动/重建索引时调用）。"""
    col = get_collection(collection_name)
    try:
        col.delete(where={"path": path_key})
    except Exception:  # noqa: BLE001
        pass