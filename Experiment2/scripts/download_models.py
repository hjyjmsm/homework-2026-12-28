# -*- coding: utf-8 -*-
"""从 ModelScope（国内可直连）下载默认文本嵌入模型 BAAI/bge-m3 到本地模型目录。

用法:
    python scripts/download_models.py            # 下载 bge-m3（约 2.3GB）
    python scripts/download_models.py --check    # 只检查本地是否已有

说明: sentence-transformers 默认会从 HuggingFace 下载；本脚本改为从 ModelScope 拉取，
      下完放到 <数据目录的上级>/models/bge-m3，程序会自动优先加载这个本地目录。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src import config  # noqa: E402

BASE_URL = "https://modelscope.cn/models/BAAI/bge-m3/resolve/master/"
FILES = [
    "config.json",
    "config_sentence_transformers.json",
    "modules.json",
    "sentence_bert_config.json",
    "sentencepiece.bpe.model",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "1_Pooling/config.json",
    "pytorch_model.bin",
]


def is_ready(dst: Path) -> bool:
    return all((dst / f).exists() and (dst / f).stat().st_size > 0 for f in FILES)


def main() -> int:
    ap = argparse.ArgumentParser(description="下载 BAAI/bge-m3 到本地模型目录")
    ap.add_argument("--out", default=str(config.LOCAL_TEXT_MODEL_DIR))
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    dst = Path(args.out)

    if args.check:
        print(f"本地模型目录: {dst}  ->  {'已就绪' if is_ready(dst) else '未下载'}")

    for f in FILES:
        out = dst / Path(f)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists() and out.stat().st_size > 0:
            print(f"[跳过] {f} 已存在 ({out.stat().st_size / 1e6:.1f}MB)")
            continue
        t0 = time.time()
        print(f"[下载] {f} ...", flush=True)
        with requests.get(BASE_URL + f, stream=True, timeout=(15, 300)) as r:
            r.raise_for_status()
            tmp = out.with_suffix(out.suffix + ".part")
            with open(tmp, "wb") as fh:
                for ch in r.iter_content(1 << 20):
                    if ch:
                        fh.write(ch)
            tmp.replace(out)
        print(f"       完成 {out.stat().st_size / 1e6:.1f}MB，用时 {time.time() - t0:.1f}s", flush=True)
    print("全部完成:", dst)
    return 0


if __name__ == "__main__":
    sys.exit(main())