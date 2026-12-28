# -*- coding: utf-8 -*-
"""图片侧核心逻辑：建索引（CLIP 图像向量）、以文搜图（多语言 CLIP 文本向量）。"""
from __future__ import annotations

import hashlib
import time
from datetime import datetime
from pathlib import Path

from PIL import Image

from . import config, store
from .embedder import encode_image_query, encode_images
from .utils import normalize_path, sha256_file


def _image_id(path_key: str) -> str:
    return "img-" + hashlib.md5(path_key.encode("utf-8")).hexdigest()[:16]


def index_images(dir_path: str, rebuild: bool = False) -> dict:
    """递归索引目录下所有图片（按文件内容哈希做增量跳过）。"""
    root = Path(dir_path)
    if not root.exists():
        raise FileNotFoundError(f"目录不存在: {root}")
    root = root.resolve()

    if rebuild:
        store.reset_collection(config.IMAGE_COLLECTION)
        store.manifest_section("images").clear()
    col = store.get_collection(config.IMAGE_COLLECTION)

    images = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in config.IMAGE_EXTS
    )
    stats = {"indexed": 0, "skipped": 0, "failed": 0, "failed_files": []}
    if not images:
        print(f"[!] 在 {root} 下没有找到图片（支持: {', '.join(sorted(config.IMAGE_EXTS))}）")
        return stats

    # 先筛出需要处理的
    pending: list[tuple[Path, str, str]] = []
    for p in images:
        key = normalize_path(p)
        sha = sha256_file(p)
        entry = store.manifest_get("images", key)
        if not rebuild and entry and entry.get("sha256") == sha:
            stats["skipped"] += 1
            continue
        pending.append((p, key, sha))

    print(f"共发现图片 {len(images)} 张：待索引 {len(pending)} 张，已是最新跳过 {stats['skipped']} 张")
    t0 = time.time()
    batch = 16
    for start in range(0, len(pending), batch):
        part = pending[start : start + batch]
        ok_paths, ok_meta = [], []
        for p, key, sha in part:
            try:
                with Image.open(p) as im:
                    im.verify()  # 校验图片是否损坏
                with Image.open(p) as im:
                    w, h = im.size
                ok_paths.append(p)
                ok_meta.append((p, key, sha, w, h))
            except Exception as e:  # noqa: BLE001
                stats["failed"] += 1
                stats["failed_files"].append((str(p), f"无法读取图片: {e}"))
                print(f"  [失败] {p.name}: {e}")
        if not ok_paths:
            continue
        vecs = encode_images(ok_paths)
        ids, metas = [], []
        for p, key, sha, w, h in ok_meta:
            store.delete_by_path(config.IMAGE_COLLECTION, key)
            ids.append(_image_id(key))
            metas.append(
                {"path": key, "file_name": p.name, "width": int(w), "height": int(h), "sha256": sha}
            )
            store.manifest_set(
                "images",
                key,
                {
                    "path": key,
                    "file_name": p.name,
                    "sha256": sha,
                    "width": int(w),
                    "height": int(h),
                    "indexed_at": datetime.now().isoformat(timespec="seconds"),
                },
            )
            stats["indexed"] += 1
        col.add(ids=ids, embeddings=vecs.tolist(), documents=[p.name for p in ok_paths], metadatas=metas)
        store.save_manifest()
        print(f"  已索引 {min(start + batch, len(pending))}/{len(pending)}", flush=True)

    store.save_manifest()
    print(
        f"\n图片索引完成: 新索引 {stats['indexed']} 张，跳过 {stats['skipped']} 张，失败 {stats['failed']} 张，"
        f"图片库共 {store.collection_count(config.IMAGE_COLLECTION)} 张，用时 {time.time() - t0:.1f}s"
    )
    return stats


def search_images(query: str, topk: int = 5) -> list[dict]:
    """以文搜图：返回按相似度降序的图片列表。"""
    total = store.collection_count(config.IMAGE_COLLECTION)
    if total == 0:
        raise RuntimeError("图片库为空，请先运行: python main.py index_images <dir_path>")
    qvec = encode_image_query(query)[0]
    col = store.get_collection(config.IMAGE_COLLECTION)
    n = min(total, max(topk, 1))
    res = col.query(
        query_embeddings=[qvec.tolist()],
        n_results=n,
        include=["metadatas", "distances"],
    )
    out = []
    for meta, dist in zip(res["metadatas"][0], res["distances"][0]):
        path = meta["path"]
        if not Path(path).exists():
            continue
        out.append(
            {
                "file_name": meta.get("file_name", Path(path).name),
                "path": path,
                "score": 1.0 - float(dist),
                "width": meta.get("width"),
                "height": meta.get("height"),
            }
        )
    for i, r in enumerate(out, 1):
        r["rank"] = i
    return out


def print_image_results(query: str, results: list[dict]) -> None:
    print(f"查询: {query}")
    if not results:
        print("未找到相关图片。")
        return
    print(f"最匹配的 {len(results)} 张图像:\n")
    for r in results:
        print(f"[{r['rank']}] {r['file_name']}   相似度: {r['score']:.4f}   尺寸: {r['width']}x{r['height']}")
        print(f"    路径: {r['path']}")
    print()