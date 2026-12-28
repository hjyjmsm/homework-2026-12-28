"""
Lab 1: Noisy Label Detection with Multimodal Models (CLIP zero-shot)

Pipeline
--------
1. Build a prompt ensemble for each of the 97 class names (multi-synonym names
   are expanded so every synonym gets its own prompt).
2. Extract L2-normalised image / text embeddings with CLIP, logits = 100 * cos.
3. Confidence score: log P(annotated label) - max_{c != label} log P(c).
   A negative margin means the model prefers another class -> candidate noise.
4. Second view: prototype consistency, cosine similarity between an image and
   the mean embedding of the *other* images sharing its annotated label.
5. Rank fusion of (3) and (4) over the model ensemble; the 50 most suspicious
   images are flagged, and each one's CLIP top-1 class is reported as the
   recovered true label.
"""

import argparse
import json
import os
import zipfile
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "Experiment1")
IMG_DIR = os.path.join(DATA_DIR, "Experiment1_Image")
OUT_DIR = os.path.join(ROOT, "outputs")

PROMPT_TEMPLATES = [
    "a photo of a {}.",
    "a photo of the {}.",
    "a photo of one {}.",
    "a close-up photo of a {}.",
    "a cropped photo of a {}.",
    "a bright photo of a {}.",
    "a dark photo of a {}.",
    "a photo of a {}, a type of object.",
    "a good photo of the {}.",
    "a photograph of a {}.",
]


def load_meta():
    if not os.path.isdir(IMG_DIR):  # extract once
        with zipfile.ZipFile(os.path.join(DATA_DIR, "Experiment1_Image.zip")) as z:
            z.extractall(DATA_DIR)
    with open(os.path.join(DATA_DIR, "experiment_1_infos.json"), encoding="utf-8") as f:
        meta = json.load(f)
    for m in meta:
        m["label"] = m.get("label") or m.get("annotation_cls")
        m["image_name"] = m.get("image_name") or m.get("filename")
    return meta


def class_prompts(class_names):
    """One prompt set per class; multi-synonym names contribute all synonyms."""
    per_class = []
    for name in class_names:
        syns = [s.strip() for s in name.split(",") if s.strip()]
        texts = []
        for t in PROMPT_TEMPLATES:
            for s in syns:
                texts.append(t.format(s))
        per_class.append(texts)
    return per_class


@torch.no_grad()
def encode_text(model, processor, per_class, device):
    feats = []
    for texts in tqdm(per_class, desc="text", leave=False):
        batch = processor(text=texts, return_tensors="pt", padding=True, truncation=True)
        batch = {k: v.to(device) for k, v in batch.items()}
        f = model.get_text_features(**batch)
        f = f / f.norm(dim=-1, keepdim=True)
        feats.append(f.mean(0))  # average the prompt ensemble of one class
    T = torch.stack(feats)
    return (T / T.norm(dim=-1, keepdim=True)).float().cpu()


@torch.no_grad()
def encode_images(model, processor, paths, device, batch_size=16):
    feats = []
    for i in tqdm(range(0, len(paths), batch_size), desc="image", leave=False):
        chunk = paths[i : i + batch_size]
        imgs = [Image.open(p).convert("RGB") for p in chunk]
        batch = processor(images=imgs, return_tensors="pt")
        batch = {k: (v.half() if v.is_floating_point() else v).to(device) for k, v in batch.items()}
        f = model.get_image_features(**batch)
        f = f / f.norm(dim=-1, keepdim=True)
        feats.append(f.float().cpu())
    return torch.cat(feats)


def run_model(name, meta, class_names, class_idx, device):
    print(f"\n=== {name} ===")
    model = CLIPModel.from_pretrained(name, torch_dtype=torch.float16).to(device).eval()
    processor = CLIPProcessor.from_pretrained(name)

    T = encode_text(model, processor, class_prompts(class_names), device)
    paths = [os.path.join(IMG_DIR, m["image_name"]) for m in meta]
    I = encode_images(model, processor, paths, device)

    logits = 100.0 * I @ T.T                                  # zero-shot logits
    logp = torch.log_softmax(logits, dim=-1).numpy()
    prob = np.exp(logp)

    y = np.array([class_idx[m["label"]] for m in meta])
    rows = np.arange(len(y))
    p_true = prob[rows, y]

    # margin: log-prob of the annotated label vs. the best competing class
    masked = logp.copy()
    masked[rows, y] = -np.inf
    margin = logp[rows, y] - masked.max(1)

    # prototype consistency within the annotated class
    If = I.numpy()
    proto = np.zeros(len(y))
    by_label = defaultdict(list)
    for i, yy in enumerate(y):
        by_label[yy].append(i)
    for yy, idxs in by_label.items():
        if len(idxs) < 2:                      # singleton -> text prototype
            proto[idxs] = If[idxs] @ T[yy].numpy()
            continue
        for i in idxs:
            c = If[[j for j in idxs if j != i]].mean(0)
            c /= np.linalg.norm(c) + 1e-8
            proto[i] = float(If[i] @ c)

    top1 = logits.argmax(1).numpy()
    del model
    torch.cuda.empty_cache()
    return {"margin": margin, "proto": proto, "p_true": p_true, "top1": top1}


def zscore(x):
    x = np.asarray(x, dtype=float)
    return (x - x.mean()) / (x.std() + 1e-8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+",
                    default=["openai/clip-vit-large-patch14", "openai/clip-vit-base-patch32"])
    ap.add_argument("--topk", type=int, default=50)
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, torch.cuda.get_device_name(0) if device == "cuda" else "")

    meta = load_meta()
    class_names = sorted({m["label"] for m in meta})
    class_idx = {c: i for i, c in enumerate(class_names)}
    y_true_idx = np.array([class_idx[m["label"]] for m in meta])
    print(f"{len(meta)} images / {len(class_names)} classes")

    results = [run_model(n, meta, class_names, class_idx, device) for n in args.models]

    # fuse the two views (rank fusion) across the model ensemble
    n = len(meta)
    fused = np.zeros(n)
    for r in results:
        fused += zscore(-r["margin"]) + zscore(-r["proto"])
    fused /= len(results)

    # majority vote of the ensemble's top-1 prediction -> recovered label
    votes = defaultdict(Counter)
    for r in results:
        for i, c in enumerate(r["top1"]):
            votes[i][class_names[c]] += 1

    df = pd.DataFrame(meta)
    df["p_annotated"] = np.mean([r["p_true"] for r in results], axis=0)
    df["margin"] = np.mean([r["margin"] for r in results], axis=0)
    df["proto_sim"] = np.mean([r["proto"] for r in results], axis=0)
    df["noise_score"] = fused
    df["clip_top1"] = [votes[i].most_common(1)[0][0] for i in range(n)]
    df["clip_agree"] = np.mean(
        [(r["top1"] == y_true_idx).astype(float) for r in results], axis=0
    )
    df["clip_correct"] = (df["clip_top1"].values == df["label"].values)

    df = df.sort_values("noise_score", ascending=False).reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)
    df.to_csv(os.path.join(OUT_DIR, "clip_full_scores.csv"), index=False, encoding="utf-8-sig")

    flagged = df.head(args.topk)[
        ["rank", "image_name", "label", "clip_top1", "p_annotated", "margin", "proto_sim"]
    ].copy()
    flagged.columns = ["rank", "image_name", "annotated_label", "predicted_true_label",
                       "p_annotated", "margin", "proto_sim"]
    flagged.to_csv(os.path.join(OUT_DIR, "clip_flagged_top50.csv"), index=False,
                   encoding="utf-8-sig")

    print("\n--- top-50 flagged ---")
    print(flagged.head(12).to_string(index=False))
    print(f"\nzero-shot top-1 accuracy on clean-looking subset: "
          f"{df.query('rank > 50')['clip_correct'].mean():.3f}")
    print(f"saved -> {OUT_DIR}")


if __name__ == "__main__":
    main()
