# -*- coding: utf-8 -*-
"""论文侧核心逻辑：建索引、语义搜索、单篇分类归档、批量整理。"""
from __future__ import annotations

import hashlib
import shutil
import time
from datetime import datetime
from pathlib import Path

from . import config, store
from .classifier import classify_text, parse_topics
from .embedder import encode_texts
from .pdf_utils import abstract_text, chunk_pages, extract_pages, guess_title
from .utils import normalize_path, safe_filename, sha256_file, unique_dest


# ----------------------------------------------------------------------------
# 索引
# ----------------------------------------------------------------------------
def _paper_doc_id(path_key: str, chunk_idx: int) -> str:
    return f"{hashlib.md5(path_key.encode('utf-8')).hexdigest()[:12]}-{chunk_idx}"


def _index_single(
    pdf_path: Path,
    col,
    force: bool = False,
    verbose: bool = True,
    prefix: str = "",
) -> tuple[str, int, str]:
    """索引单个 PDF。返回 (状态, 块数, 标题)；状态为 ok / skip。"""
    key = normalize_path(pdf_path)
    sha = sha256_file(pdf_path)
    entry = store.manifest_get("papers", key)
    if not force and entry and entry.get("sha256") == sha and entry.get("chunks", 0) > 0:
        if verbose:
            print(f"{prefix}跳过（内容未变化）: {pdf_path.name}")
        return "skip", int(entry.get("chunks", 0)), entry.get("title", pdf_path.stem)

    pages = extract_pages(pdf_path)
    title = guess_title(pages, pdf_path)
    chunks = chunk_pages(pages, config.CHUNK_WORDS, config.CHUNK_OVERLAP)
    if not chunks:
        raise ValueError("未能从 PDF 中提取到文字（可能是扫描版/纯图片 PDF）")

    texts = [c["text"] for c in chunks]
    vecs = encode_texts(texts)

    # 先清掉该路径旧向量，避免重复
    store.delete_by_path(config.PAPER_COLLECTION, key)
    ids = [_paper_doc_id(key, c["index"]) for c in chunks]
    metas = [
        {
            "path": key,
            "file_name": pdf_path.name,
            "title": title[:200],
            "page_start": int(c["page_start"]),
            "page_end": int(c["page_end"]),
            "chunk_index": int(c["index"]),
        }
        for c in chunks
    ]
    col.add(ids=ids, embeddings=vecs.tolist(), documents=texts, metadatas=metas)

    store.manifest_set(
        "papers",
        key,
        {
            "path": key,
            "file_name": pdf_path.name,
            "sha256": sha,
            "size": pdf_path.stat().st_size,
            "pages": len(pages),
            "chunks": len(chunks),
            "title": title[:200],
            "indexed_at": datetime.now().isoformat(timespec="seconds"),
        },
    )
    if verbose:
        print(f"{prefix}已索引: {pdf_path.name} -> {len(chunks)} 块 / {len(pages)} 页", flush=True)
    return "ok", len(chunks), title


def index_papers(dir_path: str, rebuild: bool = False) -> dict:
    """递归索引目录下全部 PDF（按文件粒度的增量：内容没变的跳过）。"""
    root = Path(dir_path)
    if not root.exists():
        raise FileNotFoundError(f"目录不存在: {root}")
    root = root.resolve()

    col = store.get_collection(config.PAPER_COLLECTION)
    if rebuild:
        store.reset_collection(config.PAPER_COLLECTION)
        col = store.get_collection(config.PAPER_COLLECTION)
        store.manifest_section("papers").clear()

    pdfs = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() == ".pdf")
    stats = {"indexed": 0, "skipped": 0, "failed": 0, "chunks": 0, "failed_files": []}
    if not pdfs:
        print(f"[!] 在 {root} 下没有找到 PDF 文件")
        return stats

    t0 = time.time()
    total = len(pdfs)
    for i, pdf in enumerate(pdfs, 1):
        prefix = f"[{i:>3}/{total}] "
        try:
            status, n_chunks, _title = _index_single(pdf, col, verbose=True, prefix=prefix)
            stats["indexed" if status == "ok" else "skipped"] += 1
            stats["chunks"] += n_chunks if status == "ok" else 0
        except Exception as e:  # noqa: BLE001
            stats["failed"] += 1
            stats["failed_files"].append((str(pdf), str(e)))
            print(f"{prefix}[失败] {pdf.name}: {e}", flush=True)
        finally:
            store.save_manifest()

    store.save_manifest()
    dt = time.time() - t0
    print(
        f"\n索引完成: 新索引 {stats['indexed']} 篇，跳过 {stats['skipped']} 篇，失败 {stats['failed']} 篇，"
        f"共 {store.collection_count(config.PAPER_COLLECTION)} 个向量块，用时 {dt:.1f}s"
    )
    return stats


def reindex_after_move(old_path: Path, new_path: Path, copied: bool = False) -> None:
    """文件移动/复制后同步索引：删掉旧路径向量（移动时），在新路径下重新建立索引。"""
    col = store.get_collection(config.PAPER_COLLECTION)
    old_key = normalize_path(old_path)
    if not copied and old_key != normalize_path(new_path):
        store.delete_by_path(config.PAPER_COLLECTION, old_key)
        store.manifest_pop("papers", old_key)
    try:
        _index_single(new_path, col, force=True, verbose=False)
    except Exception as e:  # noqa: BLE001
        print(f"  [警告] 已移动但重建索引失败: {new_path.name}: {e}")
    store.save_manifest()


# ----------------------------------------------------------------------------
# 语义搜索
# ----------------------------------------------------------------------------
def search_papers(query: str, topk: int = 5, files_only: bool = False) -> list[dict]:
    """语义搜索论文：块级检索 -> 按文件取最高分 -> 返回文件列表及最佳片段/页码。"""
    total = store.collection_count(config.PAPER_COLLECTION)
    if total == 0:
        raise RuntimeError("论文库为空，请先运行: python main.py index_papers <dir_path>")

    qvec = encode_texts([query])[0]
    col = store.get_collection(config.PAPER_COLLECTION)
    n_fetch = min(total, max(topk * 8, 30))
    res = col.query(
        query_embeddings=[qvec.tolist()],
        n_results=n_fetch,
        include=["documents", "metadatas", "distances"],
    )

    best: dict[str, dict] = {}
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        path = meta["path"]
        if not Path(path).exists():
            continue
        score = 1.0 - float(dist)  # cosine 距离 -> 余弦相似度
        if path not in best or score > best[path]["score"]:
            snippet = " ".join(str(doc).split())
            if len(snippet) > 420:
                snippet = snippet[:420].rstrip() + " …"
            best[path] = {
                "file_name": meta.get("file_name", Path(path).name),
                "path": path,
                "title": meta.get("title", ""),
                "score": score,
                "page_start": int(meta.get("page_start", 0)),
                "page_end": int(meta.get("page_end", 0)),
                "snippet": snippet,
            }

    ranked = sorted(best.values(), key=lambda x: -x["score"])[:topk]
    for i, r in enumerate(ranked, 1):
        r["rank"] = i
    return ranked


def print_search_results(query: str, results: list[dict], files_only: bool = False) -> None:
    if files_only:
        print(f"检索到 {len(results)} 篇相关论文（仅文件列表）:")
        for r in results:
            print(f"  {r['path']}")
        return

    print(f"查询: {query}")
    if not results:
        print("未找到相关论文。")
        return
    print(f"最相关的 {len(results)} 篇论文:\n")
    for r in results:
        page_info = f"第 {r['page_start']} 页" if r["page_start"] == r["page_end"] else f"第 {r['page_start']}-{r['page_end']} 页"
        print(f"[{r['rank']}] {r['file_name']}")
        print(f"    相似度: {r['score']:.4f} | 最佳片段位置: {page_info}")
        print(f"    路径: {r['path']}")
        print(f"    片段: {r['snippet']}")
        print()


# ----------------------------------------------------------------------------
# 自动分类
# ----------------------------------------------------------------------------
def _classify_paper(pages: list[tuple[int, str]], title: str, topics: list[str], backend: str) -> dict:
    """返回 {"topic": 主题, "score": 相似度或 None, "method": "embedding"/"llm", "reason": str}"""
    text = abstract_text(pages, title)
    if backend == "llm":
        from . import llm_backend

        try:
            out = llm_backend.classify(text, topics)
            return {"topic": out["topic"], "score": None, "method": "llm", "reason": out.get("reason", "")}
        except Exception as e:  # noqa: BLE001
            print(f"  [提示] LLM 分类不可用（{e}），自动回退到本地嵌入分类。")
    ranked = classify_text(text, topics)
    top = ranked[0]
    others = ", ".join(f"{r['topic']}={r['score']:.3f}" for r in ranked[1:3])
    reason = f"余弦相似度 {top['score']:.3f}" + (f"（次高: {others}）" if others else "")
    return {"topic": top["topic"], "score": top["score"], "method": "embedding", "reason": reason}


def _load_paper(path: Path) -> tuple[list[tuple[int, str]], str]:
    if not path.exists():
        raise FileNotFoundError(f"文件不存在: {path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"不是 PDF 文件: {path}")
    pages = extract_pages(path)
    if not any(t.strip() for _, t in pages):
        raise ValueError(f"未能从 PDF 提取到文字（可能是扫描版）: {path}")
    return pages, guess_title(pages, path)


def _move_paper(src: Path, topic: str, copy: bool = False) -> Path:
    """把论文移动到 <原目录>/<topic>/ 下，返回新路径（重名自动加后缀，不覆盖）。"""
    dest_dir = src.parent / safe_filename(topic)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = unique_dest(dest_dir / src.name)
    if copy:
        shutil.copy2(src, dest)
    else:
        shutil.move(str(src), str(dest))
    return dest


def add_paper(path: str, topics_raw: str, copy: bool = False, dry_run: bool = False, backend: str = "embedding") -> dict:
    """添加单篇论文：识别主题并移动到对应子文件夹，同时写入索引。"""
    topics = parse_topics(topics_raw)
    if not topics:
        raise ValueError("--topics 不能为空，例如: --topics \"CV,NLP,RL\"")
    src = Path(path).resolve()
    pages, title = _load_paper(src)
    info = _classify_paper(pages, title, topics, backend)
    topic = info["topic"]
    # 若文件已在某个候选主题子文件夹内，则以该父目录为根，避免出现 CV/CV 嵌套
    root_dir = src.parent
    if src.parent.name in {safe_filename(t) for t in topics}:
        root_dir = src.parent.parent
    dest_dir = root_dir / safe_filename(topic)

    print(f"论文: {src.name}")
    print(f"识别标题: {title}")
    print(f"候选主题: {', '.join(topics)}")
    print(f"分类结果: {topic}  （依据: {info['reason']}）")
    print(f"目标目录: {dest_dir}")

    if src.parent == dest_dir:
        print("该论文已经在对应主题目录中，无需移动。")
        if dry_run:
            return {"topic": topic, "dest": str(src), "moved": False}
        reindex_after_move(src, src, copied=True)
        return {"topic": topic, "dest": str(src), "moved": False}

    if dry_run:
        print("[dry-run] 未实际移动文件。")
        return {"topic": topic, "dest": str(unique_dest(dest_dir / src.name)), "moved": False}

    dest = _move_paper(src, topic, copy=copy)
    print(f"{'已复制' if copy else '已移动'}到: {dest}")
    reindex_after_move(src, dest, copied=copy)
    print("索引已同步更新。")
    return {"topic": topic, "dest": str(dest), "moved": True}


def organize_papers(
    dir_path: str,
    topics_raw: str,
    copy: bool = False,
    dry_run: bool = False,
    backend: str = "embedding",
) -> dict:
    """批量整理：扫描目录下所有 PDF，按主题归入 <dir>/<Topic>/ 子文件夹。"""
    topics = parse_topics(topics_raw)
    if not topics:
        raise ValueError("--topics 不能为空，例如: --topics \"CV,NLP,RL\"")
    root = Path(dir_path)
    if not root.exists():
        raise FileNotFoundError(f"目录不存在: {root}")
    root = root.resolve()

    topic_dir_names = {safe_filename(t) for t in topics}
    all_pdfs = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() == ".pdf")
    # 已经在 <root>/<Topic>/ 下（且主题属于本次候选）的视为已整理，跳过
    todo = [p for p in all_pdfs if not (p.parent.parent == root and p.parent.name in topic_dir_names)]
    already = len(all_pdfs) - len(todo)

    print(f"扫描目录: {root}")
    print(f"候选主题: {', '.join(topics)}")
    print(f"共发现 PDF {len(all_pdfs)} 篇，其中已在目标主题目录中 {already} 篇（跳过），待整理 {len(todo)} 篇\n")
    if not todo:
        print("没有需要整理的论文。")
        return {"moved": 0, "skipped": already, "failed": 0, "per_topic": {}}

    per_topic: dict[str, int] = {t: 0 for t in topics}
    moved = failed = 0
    for i, pdf in enumerate(todo, 1):
        prefix = f"[{i:>2}/{len(todo)}] "
        try:
            pages, title = _load_paper(pdf)
            info = _classify_paper(pages, title, topics, backend)
            topic = info["topic"]
            if dry_run:
                dest = unique_dest(pdf.parent / safe_filename(topic) / pdf.name)
                print(f"{prefix}{pdf.name}  ->  {topic}  ({info['reason']})  [dry-run]")
                per_topic[topic] += 1
                continue
            dest = _move_paper(pdf, topic, copy=copy)
            reindex_after_move(pdf, dest, copied=copy)
            per_topic[topic] += 1
            moved += 1
            print(f"{prefix}{pdf.name}  ->  {topic}/  ({info['reason']})", flush=True)
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"{prefix}[失败] {pdf.name}: {e}", flush=True)

    print("\n整理统计:")
    for t, c in per_topic.items():
        print(f"  {safe_filename(t)}: {c} 篇")
    print(f"  成功{'（预览）' if dry_run else '移动'}: {moved if not dry_run else sum(per_topic.values())}，失败: {failed}，跳过(已整理): {already}")

    if not dry_run and moved > 0:
        print("\n整理后的目录结构:")
        for t in topics:
            d = root / safe_filename(t)
            if d.exists():
                files = sorted(x.name for x in d.glob("*.pdf"))
                print(f"  {safe_filename(t)}/  ({len(files)} 篇)")
                for fn in files[:3]:
                    print(f"    - {fn}")
                if len(files) > 3:
                    print(f"    - ... 共 {len(files)} 篇")

    return {"moved": moved, "skipped": already, "failed": failed, "per_topic": per_topic}