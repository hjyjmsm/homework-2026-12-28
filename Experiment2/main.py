# -*- coding: utf-8 -*-
"""本地 AI 智能文献与图像管理助手 —— 统一命令行入口。

用法示例:
    python main.py index_papers datasets/papers_corpus
    python main.py index_images datasets/images/coco128/images/train2017
    python main.py add_paper path/to/paper.pdf --topics "CV,NLP,RL"
    python main.py organize_papers datasets/papers_corpus --topics "CV,NLP,RL,Multimodal,Generative,Embodied,LLM"
    python main.py search_paper "Transformer 的核心架构是什么？"
    python main.py search_image "海边的日落"
"""
from __future__ import annotations

import argparse
import json
import sys

from src import config
from src.utils import set_windows_utf8

set_windows_utf8()
if config.DATA_DIR_NOTE:
    print(config.DATA_DIR_NOTE, file=sys.stderr, flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="本地多模态 AI 智能文献与图像管理助手（语义搜索 / 自动分类 / 以文搜图）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="示例:\n"
        "  python main.py index_papers datasets/papers_corpus\n"
        "  python main.py search_paper \"Transformer 的核心架构是什么？\"\n"
        "  python main.py add_paper paper.pdf --topics \"CV,NLP,RL\"\n"
        "  python main.py organize_papers datasets/papers_corpus --topics \"CV,NLP,RL\"\n"
        "  python main.py index_images datasets/images\n"
        "  python main.py search_image \"海边的日落\"\n",
    )
    sub = parser.add_subparsers(dest="command", required=True, metavar="<command>")

    # ---- 论文 ----
    p = sub.add_parser("index_papers", help="导入论文库：索引目录下所有 PDF")
    p.add_argument("dir_path", help="论文所在目录（会递归扫描子目录）")
    p.add_argument("--rebuild", action="store_true", help="清空已有论文索引后全部重建")

    p = sub.add_parser("index_images", help="导入图片库：索引目录下所有图片")
    p.add_argument("dir_path", help="图片所在目录（会递归扫描子目录）")
    p.add_argument("--rebuild", action="store_true", help="清空已有图片索引后全部重建")

    p = sub.add_parser("add_paper", help="添加/分类单篇论文：识别主题并移动到对应子文件夹")
    p.add_argument("path", help="PDF 文件路径")
    p.add_argument("--topics", required=True, help='候选主题，逗号分隔，如 "CV,NLP,RL"')
    p.add_argument("--copy", action="store_true", help="复制到主题目录而不是移动（保留原文件）")
    p.add_argument("--dry-run", action="store_true", help="只预览分类结果，不移动文件")
    p.add_argument("--backend", choices=["embedding", "llm"], default="embedding",
                   help="分类后端：embedding 本地向量(默认) / llm 大模型(需 DEEPSEEK_API_KEY)")

    p = sub.add_parser("organize_papers", help="批量整理论文库：一键扫描并自动归档到主题子文件夹")
    p.add_argument("dir_path", help="待整理的论文目录（会递归扫描）")
    p.add_argument("--topics", required=True, help='候选主题，逗号分隔，如 "CV,NLP,RL"')
    p.add_argument("--copy", action="store_true", help="复制而不是移动（保留原文件）")
    p.add_argument("--dry-run", action="store_true", help="只预览分类结果，不移动文件")
    p.add_argument("--backend", choices=["embedding", "llm"], default="embedding",
                   help="分类后端：embedding 本地向量(默认) / llm 大模型(需 DEEPSEEK_API_KEY)")

    p = sub.add_parser("search_paper", help="语义搜索论文：返回最相关论文及片段/页码")
    p.add_argument("query", nargs="+", help="自然语言问题或描述（含空格可不加引号）")
    p.add_argument("--topk", type=int, default=5, help="返回文件数量，默认 5")
    p.add_argument("--files-only", action="store_true", help="仅返回相关文件列表（文件索引模式）")
    p.add_argument("--json", action="store_true", help="以 JSON 格式输出结果")

    # ---- 图片 ----
    p = sub.add_parser("search_image", help="以文搜图：用自然语言描述查找最匹配的本地图片")
    p.add_argument("query", nargs="+", help="自然语言描述（中英文均可）")
    p.add_argument("--topk", type=int, default=5, help="返回图片数量，默认 5")
    p.add_argument("--json", action="store_true", help="以 JSON 格式输出结果")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cmd = args.command

    try:
        if cmd == "index_papers":
            from src.paper_manager import index_papers

            stats = index_papers(args.dir_path, rebuild=args.rebuild)
            return 0 if stats["failed"] == 0 else 1

        if cmd == "index_images":
            from src.image_manager import index_images

            stats = index_images(args.dir_path, rebuild=args.rebuild)
            return 0 if stats["failed"] == 0 else 1

        if cmd == "add_paper":
            from src.paper_manager import add_paper

            add_paper(args.path, args.topics, copy=args.copy, dry_run=args.dry_run, backend=args.backend)
            return 0

        if cmd == "organize_papers":
            from src.paper_manager import organize_papers

            res = organize_papers(
                args.dir_path, args.topics, copy=args.copy, dry_run=args.dry_run, backend=args.backend
            )
            return 0 if res["failed"] == 0 else 1

        if cmd == "search_paper":
            from src.paper_manager import print_search_results, search_papers

            query = " ".join(args.query)
            results = search_papers(query, topk=args.topk, files_only=args.files_only)
            if args.json:
                print(json.dumps(results, ensure_ascii=False, indent=2))
            else:
                print_search_results(query, results, files_only=args.files_only)
            return 0

        if cmd == "search_image":
            from src.image_manager import print_image_results, search_images

            query = " ".join(args.query)
            results = search_images(query, topk=args.topk)
            if args.json:
                print(json.dumps(results, ensure_ascii=False, indent=2))
            else:
                print_image_results(query, results)
            return 0

    except (FileNotFoundError, ValueError, RuntimeError) as e:
        print(f"[错误] {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\n已取消。", file=sys.stderr)
        return 130

    parser.print_help()
    return 1


if __name__ == "__main__":
    try:
        _code = main()
    finally:
        # 保证 Chroma 向量索引完整落盘（Windows 下不关闭客户端可能丢失 HNSW 索引）
        from src import store

        store.shutdown()
    sys.exit(_code)