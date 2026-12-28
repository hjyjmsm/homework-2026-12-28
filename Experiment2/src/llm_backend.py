# -*- coding: utf-8 -*-
"""可选的大模型后端（DeepSeek，OpenAI 兼容接口）。

仅用于两处进阶功能，不配置也能完整使用全部核心功能：
1. `add_paper / organize_papers --backend llm`：让大模型在给定主题中选一个；
2. RAG 问答（可选，见 README）。
需要环境变量 DEEPSEEK_API_KEY；可用 DEEPSEEK_BASE_URL / DEEPSEEK_MODEL 覆盖默认值。
"""
from __future__ import annotations

import json
import os

import requests

from . import config


class LLMUnavailable(RuntimeError):
    pass


def is_available() -> bool:
    return bool(os.environ.get("DEEPSEEK_API_KEY"))


def _chat(messages: list[dict], temperature: float = 0.0, max_tokens: int = 200) -> str:
    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        raise LLMUnavailable("未设置环境变量 DEEPSEEK_API_KEY")
    resp = requests.post(
        f"{config.DEEPSEEK_BASE_URL.rstrip('/')}/chat/completions",
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json={
            "model": config.DEEPSEEK_MODEL,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        },
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def classify(text: str, topics: list[str]) -> dict:
    """让大模型从 topics 中选一个主题，返回 {"topic", "reason"}。"""
    prompt = (
        "你是一名科研论文分类助手。请根据下面论文的标题和摘要片段，从候选主题中选择最匹配的一个。\n"
        f"候选主题: {', '.join(topics)}\n"
        "只输出 JSON，格式: {\"topic\": \"候选中的某一个原文\", \"reason\": \"一句话理由\"}\n\n"
        f"论文内容:\n{text[:3000]}"
    )
    content = _chat(
        [
            {"role": "system", "content": "你是严谨的学术论文分类助手，只输出 JSON。"},
            {"role": "user", "content": prompt},
        ],
        max_tokens=150,
    )
    start, end = content.find("{"), content.rfind("}")
    data = json.loads(content[start : end + 1])
    topic = str(data.get("topic", "")).strip()
    # 容错：大小写/别名不一致时映射回候选原文
    for t in topics:
        if t.lower() == topic.lower():
            return {"topic": t, "reason": data.get("reason", "")}
    return {"topic": topics[0], "reason": f"模型返回了未知主题 {topic!r}，已回退到第一个候选"}


def answer(question: str, contexts: list[dict]) -> str:
    """RAG 问答：根据检索到的论文片段作答，并标注出处 [编号]。"""
    blocks = []
    for i, c in enumerate(contexts, 1):
        blocks.append(f"[{i}] 文件: {c['file_name']} (第 {c['page_start']} 页)\n{c['text']}")
    prompt = (
        "请仅根据下面提供的论文片段回答问题，并在引用处用 [编号] 标注来源。"
        "如果片段中没有足够信息，请直说不知道。\n\n"
        + "\n\n".join(blocks)
        + f"\n\n问题: {question}"
    )
    return _chat(
        [
            {"role": "system", "content": "你是严谨的科研文献助手，回答简洁准确，不编造文献内容。"},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
        max_tokens=600,
    )