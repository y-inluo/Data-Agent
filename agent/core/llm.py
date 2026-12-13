# -*- coding: utf-8 -*-
"""LLM 层：DeepSeek（OpenAI 兼容接口）。

职责只有三件事：
  1. plan_eda —— 根据数据画像决定这次该看什么、画哪几种图（智能体的"决策"）
  2. narrate  —— 把执行结果写成中文解读
  3. answer   —— 回答用户对本次分析结果的追问

任何一步失败都返回 None，由调用方降级为规则模式，保证页面不会因为 API 挂掉而不可用。
"""

from __future__ import annotations

import json
import os
import re

from openai import OpenAI

DEFAULT_BASE = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-chat"

# 与 plots.PLOT_KINDS 保持一致，LLM 只能从这里选
ALLOWED_PLOTS = ["label_dist", "missing", "hist", "corr_heatmap",
                 "top_corr_label", "box_by_label"]


def cfg(api_key: str | None = None):
    """供应商无关：优先读 LLM_*，兼容旧的 DEEPSEEK_*。换平台只改 .env 两行。"""
    key = (api_key or os.getenv("LLM_API_KEY", "")
           or os.getenv("DEEPSEEK_API_KEY", "")).strip()
    base = (os.getenv("LLM_BASE_URL", "") or os.getenv("DEEPSEEK_BASE_URL", "")
            or DEFAULT_BASE).strip()
    model = (os.getenv("LLM_MODEL", "") or os.getenv("DEEPSEEK_MODEL", "")
             or DEFAULT_MODEL).strip()
    return key, base, model


def is_ready(api_key: str | None = None) -> bool:
    return bool(cfg(api_key)[0])


def _chat(messages, api_key=None, temperature=0.3, max_tokens=1600):
    key, base, model = cfg(api_key)
    if not key:
        raise RuntimeError("未配置 DEEPSEEK_API_KEY")
    client = OpenAI(api_key=key, base_url=base, timeout=90, max_retries=1)
    resp = client.chat.completions.create(
        model=model, messages=messages,
        temperature=temperature, max_tokens=max_tokens,
    )
    return resp.choices[0].message.content


def _extract_json(text: str):
    """LLM 有时会包 ```json 代码块或加解释文字，这里尽量把对象抠出来。"""
    if not text:
        return None
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    raw = m.group(1) if m else None
    if raw is None:
        i, j = text.find("{"), text.rfind("}")
        if i == -1 or j <= i:
            return None
        raw = text[i:j + 1]
    try:
        return json.loads(raw)
    except Exception:
        return None


def fallback_plan(profile: dict) -> dict:
    """规则模式的分析计划：不依赖模型，永远可用。"""
    o = profile["overview"]
    plots = ["label_dist", "missing", "hist", "corr_heatmap"]
    if profile.get("label_info"):
        plots += ["top_corr_label", "box_by_label"]
    focus = [f["column"] for f in profile["findings"]
             if f["level"] == "warn"][:8]
    return {
        "source": "rule",
        "plots": plots,
        "focus_columns": focus,
        "risks": [f"{f['column']}: {f['issue']}" for f in profile["findings"][:6]],
        "note": f"规则模式：共 {o['n_rows']} 行 {o['n_cols']} 列，按固定清单执行检查。",
    }


def plan_eda(profile: dict, profile_text: str, api_key=None):
    sys_p = (
        "你是一名严谨的数据分析助手。你会收到一份数据体检报告，任务是决定这一轮 EDA 该做什么。"
        "只输出 JSON，不要任何解释文字。"
    )
    user_p = f"""数据体检报告：
{profile_text}

可用图表类型（只能从这些里选，值为英文 key）：
- label_dist: 标签分布
- missing: 缺失情况
- hist: 数值列直方图
- corr_heatmap: 相关性热图
- top_corr_label: 与标签相关性最高的特征
- box_by_label: 关键特征按标签分组箱线图

请输出如下 JSON：
{{
  "plots": ["按优先级排序的图表 key，最多6个"],
  "focus_columns": ["最需要关注的列名，最多8个"],
  "risks": ["这份数据在建模前最需要注意的风险，中文，最多5条，每条一句话"],
  "note": "一两句话说明你为什么要看这些"
}}"""
    try:
        txt = _chat([{"role": "system", "content": sys_p},
                     {"role": "user", "content": user_p}],
                    api_key=api_key, temperature=0.2, max_tokens=900)
        obj = _extract_json(txt)
        if not obj:
            return None
        plots = [p for p in obj.get("plots", []) if p in ALLOWED_PLOTS]
        if not plots:
            return None
        obj["plots"] = list(dict.fromkeys(plots))[:6]
        obj["source"] = "llm"
        obj.setdefault("risks", [])
        obj.setdefault("focus_columns", [])
        obj.setdefault("note", "")
        return obj
    except Exception:
        return None


def narrate(profile_text: str, plan: dict, exec_summary: str, api_key=None):
    """把"计划 + 执行结果"写成给临床/业务读者看的中文解读。"""
    sys_p = ("你是一名数据分析师，正在为《数据科学与工程》课程的大作业写 EDA 结论。"
             "语言要具体、克制，只说数据能支持的结论，不要编造医学因果。")
    user_p = f"""数据体检报告：
{profile_text}

本轮分析计划：
- 关注列：{plan.get('focus_columns')}
- 生成的图：{plan.get('plots')}
- 预判风险：{plan.get('risks')}

执行结果补充：
{exec_summary}

请写一段中文解读，结构如下（不要用 Markdown 标题，用短段落）：
1. 这份数据整体是什么样（规模、标签、特征构成）
2. 三个最需要注意的数据质量问题，每个说清楚位置和后果
3. 建模前建议的处理顺序
控制在 350 字以内。"""
    try:
        return _chat([{"role": "system", "content": sys_p},
                      {"role": "user", "content": user_p}],
                     api_key=api_key, temperature=0.3, max_tokens=900)
    except Exception:
        return None


def answer(question: str, context: str, api_key=None):
    sys_p = ("你是数据分析助手。只根据下面给出的分析结果回答，"
             "不知道就说不知道，不要猜。回答控制在 150 字内。")
    user_p = f"""本次分析结果：
{context}

用户问题：{question}"""
    try:
        return _chat([{"role": "system", "content": sys_p},
                      {"role": "user", "content": user_p}],
                     api_key=api_key, temperature=0.2, max_tokens=600)
    except Exception as e:
        return f"（调用模型失败：{type(e).__name__}）"
