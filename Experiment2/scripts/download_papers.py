# -*- coding: utf-8 -*-
"""下载作业附录中的 50 篇 arXiv 论文到本地论文目录。

用法:
    python scripts/download_papers.py [--out datasets/papers_corpus] [--workers 4]

特性: 已存在且大小正常的文件自动跳过；失败自动重试；最后打印下载报告。
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# (序号, 文件名简称, arXiv 链接)
PAPERS = [
    ("Deep Residual Learning for Image Recognition", "1512.03385"),
    ("An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale", "2010.11929"),
    ("You Only Look Once: Unified, Real-Time Object Detection", "1506.02640"),
    ("End-to-End Object Detection with Transformers", "2005.12872"),
    ("Mask R-CNN", "1703.06870"),
    ("Masked Autoencoders Are Scalable Vision Learners", "2111.06377"),
    ("DINOv2: Learning Robust Visual Features without Supervision", "2304.07193"),
    ("DINOv3", "2508.10104"),
    ("Segment Anything", "2304.02643"),
    ("SAM 3: Segment Anything with Concepts", "2511.16719"),
    ("Attention Is All You Need", "1706.03762"),
    ("BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding", "1810.04805"),
    ("Language Models are Few-Shot Learners", "2005.14165"),
    ("Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks", "1908.10084"),
    ("Dense Passage Retrieval for Open-Domain Question Answering", "2004.04906"),
    ("Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks", "2005.11401"),
    ("The Llama 3 Herd of Models", "2407.21783"),
    ("DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning", "2501.12948"),
    ("Qwen3 Technical Report", "2505.09388"),
    ("DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence", "2606.19348"),
    ("Learning Transferable Visual Models From Natural Language Supervision", "2103.00020"),
    ("BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation", "2201.12086"),
    ("BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models", "2301.12597"),
    ("Flamingo: a Visual Language Model for Few-Shot Learning", "2204.14198"),
    ("Visual Instruction Tuning", "2304.08485"),
    ("Sigmoid Loss for Language Image Pre-Training", "2303.15343"),
    ("Florence-2: Advancing a Unified Representation for a Variety of Vision Tasks", "2311.06242"),
    ("GPT-4 Technical Report", "2303.08774"),
    ("SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding, Localization, and Dense Features", "2502.14786"),
    ("Qwen3-VL Technical Report", "2511.21631"),
    ("Auto-Encoding Variational Bayes", "1312.6114"),
    ("Generative Adversarial Networks", "1406.2661"),
    ("Denoising Diffusion Probabilistic Models", "2006.11239"),
    ("Denoising Diffusion Implicit Models", "2010.02502"),
    ("High-Resolution Image Synthesis with Latent Diffusion Models", "2112.10752"),
    ("Scalable Diffusion Models with Transformers", "2212.09748"),
    ("Flow Matching for Generative Modeling", "2210.02747"),
    ("Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow", "2209.03003"),
    ("Wan: Open and Advanced Large-Scale Video Generative Models", "2503.20314"),
    ("Mage-Flow: An Efficient Native-Resolution Foundation Model for Image Generation and Editing", "2607.19064"),
    ("Playing Atari with Deep Reinforcement Learning", "1312.5602"),
    ("Proximal Policy Optimization Algorithms", "1707.06347"),
    ("Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor", "1801.01290"),
    ("World Models", "1803.10122"),
    ("RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control", "2307.15818"),
    ("OpenVLA: An Open-Source Vision-Language-Action Model", "2406.09246"),
    ("π₀: A Vision-Language-Action Flow Model for General Robot Control", "2410.24164"),
    ("V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning", "2506.09985"),
    ("V-JEPA 2.1: Unlocking Dense Features in Video Self-Supervised Learning", "2603.14482"),
    ("Qwen-VLA: Unifying Vision-Language-Action Modeling across Tasks, Environments, and Robot Embodiments", "2605.30280"),
]

HEADERS = {"User-Agent": "Mozilla/5.0 (course-project paper downloader)"}


def safe_name(idx: int, title: str) -> str:
    keep = []
    for ch in title:
        if ch.isalnum() or ch in " -_":
            keep.append(ch)
        else:
            keep.append("_")
    stem = "".join(keep).replace(" ", "_")
    stem = "_".join(part for part in stem.split("_") if part)
    return f"{idx:02d}_{stem[:70]}.pdf"


def download_one(idx: int, title: str, arxiv_id: str, out_dir: Path, retries: int = 4):
    fname = safe_name(idx, title)
    dest = out_dir / fname
    url = f"https://arxiv.org/pdf/{arxiv_id}"
    if dest.exists() and dest.stat().st_size > 20_000:
        return idx, title, "skip", dest.stat().st_size, ""
    last_err = ""
    for attempt in range(1, retries + 1):
        try:
            with requests.get(url, headers=HEADERS, timeout=(10, 120), stream=True, allow_redirects=True) as r:
                r.raise_for_status()
                tmp = dest.with_suffix(".part")
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 15):
                        if chunk:
                            f.write(chunk)
                if tmp.stat().st_size < 20_000 or open(tmp, "rb").read(4) != b"%PDF":
                    tmp.unlink(missing_ok=True)
                    raise RuntimeError("返回内容不是有效 PDF（可能不存在该 arXiv 编号）")
                tmp.replace(dest)
                return idx, title, "ok", dest.stat().st_size, ""
        except Exception as e:  # noqa: BLE001
            last_err = str(e)
            time.sleep(2 * attempt)
    return idx, title, "fail", 0, last_err


def main():
    ap = argparse.ArgumentParser(description="下载附录 50 篇 arXiv 论文")
    ap.add_argument("--out", default=str(PROJECT_ROOT / "datasets" / "papers_corpus"))
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(download_one, i, t, a, out_dir) for i, (t, a) in enumerate(PAPERS, 1)]
        for fut in as_completed(futs):
            idx, title, status, size, err = fut.result()
            results.append((idx, title, status, size, err))
            tag = {"ok": "OK  ", "skip": "SKIP", "fail": "FAIL"}[status]
            print(f"[{tag}] {idx:02d} {title[:60]} {size/1e6:.1f}MB {err if err else ''}", flush=True)

    results.sort()
    ok = sum(r[2] in ("ok", "skip") for r in results)
    print(f"\n完成: 成功/已存在 {ok}/{len(PAPERS)}，失败 {len(PAPERS) - ok}")
    for r in results:
        if r[2] == "fail":
            print(f"  失败: {r[0]:02d} {r[1]} -> {r[4]}")
    sys.exit(0 if ok == len(PAPERS) else 1)


if __name__ == "__main__":
    main()