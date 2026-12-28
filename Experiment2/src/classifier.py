# -*- coding: utf-8 -*-
"""论文主题自动分类（默认离线方案：主题原型向量相似度）。

思路：给每个主题准备一段“主题描述”，与论文的“标题+摘要”分别编码成向量，
余弦相似度最高的主题即归类结果。常见主题（CV/NLP/RL 等）内置了较丰富的描述；
遇到未预置的主题名（例如 "Robotics"、"系统"）会自动用通用描述，依然可用。
"""
from __future__ import annotations

import numpy as np

from .embedder import encode_texts

# 常见主题别名 -> 规范名
_ALIASES = {
    "cv": "CV", "computer vision": "CV", "vision": "CV", "计算机视觉": "CV", "视觉": "CV", "图像": "CV",
    "nlp": "NLP", "natural language processing": "NLP", "自然语言处理": "NLP", "自然语言": "NLP",
    "rl": "RL", "reinforcement learning": "RL", "强化学习": "RL",
    "multimodal": "Multimodal", "multi-modal": "Multimodal", "多模态": "Multimodal", "vlm": "Multimodal",
    "generative": "Generative", "generative models": "Generative", "生成模型": "Generative",
    "生成": "Generative", "diffusion": "Generative", "aigc": "Generative",
    "embodied": "Embodied", "embodied ai": "Embodied", "robotics": "Embodied", "具身智能": "Embodied",
    "机器人": "Embodied", "vla": "Embodied",
    "llm": "LLM", "large language model": "LLM", "large language models": "LLM",
    "大模型": "LLM", "大语言模型": "LLM",
}

# 规范主题 -> 英文种子描述（与英文论文摘要同一语言，匹配更稳）
_SEEDS = {
    "CV": (
        "Computer vision: image classification, object detection, semantic segmentation, instance segmentation, "
        "visual recognition, convolutional neural networks, vision transformers, self-supervised visual representation "
        "learning, image backbone, YOLO, Mask R-CNN, Segment Anything, DINO, MAE."
    ),
    "NLP": (
        "Natural language processing: language understanding, machine translation, text classification, question "
        "answering, sentence embeddings, dense passage retrieval, retrieval-augmented generation, sequence-to-sequence "
        "transformer architecture, attention mechanism, BERT, tokenization."
    ),
    "RL": (
        "Reinforcement learning: Markov decision processes, policy gradient, Q-learning, actor-critic, reward "
        "maximization, game playing agents, policy optimization, value function, world models."
    ),
    "Multimodal": (
        "Multimodal learning: vision-language pre-training, image-text contrastive learning, visual question answering, "
        "image captioning, cross-modal alignment, CLIP, BLIP, Flamingo, visual instruction tuning, multimodal large "
        "models, video self-supervised learning."
    ),
    "Generative": (
        "Generative models: diffusion models, GANs, variational autoencoders, image generation and synthesis, flow "
        "matching, rectified flow, video generation, text-to-image generation, image editing."
    ),
    "Embodied": (
        "Embodied AI and robotics: robot manipulation, vision-language-action models, robot control, embodied agents, "
        "sim-to-real transfer, robotic grasping, RT-2, OpenVLA, robot policy."
    ),
    "LLM": (
        "Large language models: GPT, Llama, Qwen, DeepSeek, pre-training, instruction tuning, few-shot in-context "
        "learning, chain-of-thought reasoning, scaling laws, LLM technical report, language model alignment."
    ),
}


def _canonical(topic: str) -> str:
    return _ALIASES.get(topic.strip().lower(), "")


def topic_description(topic: str) -> str:
    canon = _canonical(topic)
    if canon:
        return _SEEDS[canon]
    # 未预置主题：英文 + 中文两种通用描述取平均，尽量兼顾
    return f"Academic research papers and methods about {topic}."


def classify_text(text: str, topics: list[str]) -> list[dict]:
    """返回按相似度降序排列的 [{"topic": 原始主题名, "score": 余弦相似度, "prob": 概率}, ...]。"""
    topics = [t.strip() for t in topics if t.strip()]
    if not topics:
        raise ValueError("topics 不能为空")
    if len(topics) == 1:
        return [{"topic": topics[0], "score": 1.0, "prob": 1.0}]

    descs = [topic_description(t) for t in topics]
    # 对未预置主题额外加一遍“中文名本身”的描述，提升中文主题名命中率（如 "推荐系统"）
    extra_idx = [i for i, t in enumerate(topics) if not _canonical(t)]
    vecs = encode_texts([text] + descs + [topics[i] for i in extra_idx])
    q = vecs[0]
    topic_vecs = vecs[1 : 1 + len(topics)]
    for j, i in enumerate(extra_idx):
        topic_vecs[i] = (topic_vecs[i] + vecs[1 + len(topics) + j]) / 2.0
        topic_vecs[i] /= np.linalg.norm(topic_vecs[i]) + 1e-9

    sims = topic_vecs @ q
    # 余弦相似度做温度缩放后的 softmax，仅用于展示“置信度”
    ex = np.exp((sims - sims.max()) / 0.05)
    probs = ex / ex.sum()
    order = np.argsort(-sims)
    return [
        {"topic": topics[i], "score": float(sims[i]), "prob": float(probs[i])}
        for i in order
    ]


def parse_topics(raw: str) -> list[str]:
    """把 "CV, NLP, RL" 解析成去重后的列表（兼容中文逗号）。"""
    raw = raw.replace("，", ",")
    seen, out = set(), []
    for t in raw.split(","):
        t = t.strip()
        if t and t.lower() not in seen:
            seen.add(t.lower())
            out.append(t)
    return out