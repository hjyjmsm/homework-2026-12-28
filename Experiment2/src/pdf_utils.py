# -*- coding: utf-8 -*-
"""PDF 读取与分块：用 PyMuPDF 按页抽取文字，再把全文切成带页码信息的小块。"""
from __future__ import annotations

import re
from pathlib import Path

import fitz  # PyMuPDF


def _clean(text: str) -> str:
    text = text.replace("\u00ad", "")
    text = re.sub(r"-\n(?=[a-z])", "", text)  # 合并换行断词
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def extract_pages(pdf_path: str | Path) -> list[tuple[int, str]]:
    """返回 [(页码从1开始, 该页文本)]；扫描版无文字层时返回空文本页。"""
    pages: list[tuple[int, str]] = []
    with fitz.open(str(pdf_path)) as doc:
        for i, page in enumerate(doc, 1):
            try:
                txt = _clean(page.get_text("text"))
            except Exception:  # noqa: BLE001
                txt = ""
            pages.append((i, txt))
    return pages


def extract_meta(pdf_path: str | Path) -> dict:
    """读取 PDF 元数据（标题、作者），缺失时标题留空。"""
    meta = {"title": "", "author": ""}
    try:
        with fitz.open(str(pdf_path)) as doc:
            info = doc.metadata or {}
            meta["title"] = (info.get("title") or "").strip()
            meta["author"] = (info.get("author") or "").strip()
    except Exception:  # noqa: BLE001
        pass
    return meta


def guess_title(pages: list[tuple[int, str]], pdf_path: str | Path) -> str:
    """标题优先取 PDF 元数据；没有就取首页第一行较长的文字；再不行用文件名。"""
    meta_title = extract_meta(pdf_path).get("title", "")
    if meta_title and 3 <= len(meta_title) <= 200 and "untitled" not in meta_title.lower():
        return meta_title
    if pages and pages[0][1]:
        for line in pages[0][1].split("\n")[:8]:
            line = line.strip()
            if len(line) >= 8 and not line.lower().startswith(("arxiv", "published", "preprint")):
                return line[:200]
    return Path(pdf_path).stem


def chunk_pages(
    pages: list[tuple[int, str]], chunk_words: int = 220, overlap: int = 50
) -> list[dict]:
    """把按页文本切成滑动窗口块，每块记录起止页码。

    返回: [{"index": 0, "text": "...", "page_start": 1, "page_end": 1}, ...]
    """
    words: list[tuple[str, int]] = []
    for page_no, txt in pages:
        for w in txt.split():
            words.append((w, page_no))
    if not words:
        return []
    step = max(1, chunk_words - overlap)
    chunks: list[dict] = []
    start = 0
    while start < len(words):
        end = min(len(words), start + chunk_words)
        seg = words[start:end]
        text = " ".join(w for w, _ in seg).strip()
        if len(text) >= 20:  # 过滤掉只有页眉页脚碎片的块
            chunks.append(
                {
                    "index": len(chunks),
                    "text": text,
                    "page_start": seg[0][1],
                    "page_end": seg[-1][1],
                }
            )
        if end >= len(words):
            break
        start += step
    return chunks


def abstract_text(pages: list[tuple[int, str]], title: str, max_chars: int = 1800) -> str:
    """取用于分类的“标题 + 摘要”：标题重复两次以加强权重，再拼上首页/第二页前若干字符。"""
    body = ""
    for _, txt in pages[:2]:
        body += " " + txt
    body = re.sub(r"\s+", " ", body).strip()
    if not body:
        return title
    return f"{title}. {title}. {body[:max_chars]}"