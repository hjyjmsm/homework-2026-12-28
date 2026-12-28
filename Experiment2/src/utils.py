# -*- coding: utf-8 -*-
"""小工具函数：哈希、文件名处理、终端输出。"""
from __future__ import annotations

import hashlib
import os
import sys
import unicodedata
from pathlib import Path


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk_size)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def set_windows_utf8() -> None:
    """Windows 控制台默认可能是 GBK，统一改成 UTF-8 避免中文/特殊字符报错。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass


def normalize_path(path: str | os.PathLike) -> str:
    """统一成绝对路径字符串，作为清单和向量库里的文件主键。"""
    return os.path.normcase(str(Path(path).resolve()))


def safe_filename(name: str) -> str:
    """把主题名等转成可用作文件夹名的字符串。"""
    name = unicodedata.normalize("NFKC", name).strip()
    for ch in '\\/:*?"<>|':
        name = name.replace(ch, "_")
    return name or "Untitled"


def unique_dest(dest: Path) -> Path:
    """目标已存在同名文件时，自动追加 _1、_2 避免覆盖。"""
    if not dest.exists():
        return dest
    stem, suffix = dest.stem, dest.suffix
    i = 1
    while True:
        cand = dest.with_name(f"{stem}_{i}{suffix}")
        if not cand.exists():
            return cand
        i += 1


def human_size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f}{unit}" if unit != "B" else f"{n}B"
        n /= 1024.0
    return f"{n}B"