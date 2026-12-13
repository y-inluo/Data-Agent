# -*- coding: utf-8 -*-
"""数据画像：把一张表变成结构化的体检报告，供 EDA 规划与 LLM 解读使用。

本模块是"预处理智能体"的决策层：它不直接改数据，而是负责判断
这份数据有哪些问题、该建议怎么处理。真正动手清洗在 app 层按建议执行。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LABEL_CANDIDATES = ("y", "label", "target", "aki", "outcome", "tag")
NEAR_CONST = 0.95          # 单一取值占比超过这个 -> 近常量列
HIGH_CORR = 0.95           # 相关系数超过这个 -> 疑似重复/共线
SKEW_THRESH = 3.0          # 偏度超过这个 -> 强长尾


def detect_label(df: pd.DataFrame):
    """优先按常见名匹配，其次看最后一列是不是二值 0/1。"""
    for c in df.columns:
        if str(c).strip().lower() in LABEL_CANDIDATES:
            return c
    last = df.columns[-1]
    vals = df[last].dropna()
    if len(vals) and vals.isin([0, 1]).all() and vals.nunique() == 2:
        return last
    return None


def _col_stats(s: pd.Series) -> dict:
    s_num = pd.to_numeric(s, errors="coerce")
    n = len(s)
    miss = int(s.isna().sum())
    is_num = bool(pd.api.types.is_numeric_dtype(s))
    # 文本列不能走 pd.to_numeric（会全变 NaN 导致唯一值恒为 0），必须用原序列统计
    uniq = int(s_num.nunique(dropna=True)) if is_num else int(s.nunique(dropna=True))
    d = {
        "column": str(s.name),
        "dtype": str(s.dtype),
        "missing": miss,
        "missing_rate": round(miss / n, 4) if n else 0.0,
        "n_unique": uniq,
        "is_numeric": is_num,
        # 文本列的空集合会被 set() <= {0,1} 判成 True，必须先用 is_num 拦住
        "is_binary": bool(is_num and 1 <= uniq <= 2
                          and set(s_num.dropna().unique()) <= {0, 1}),
    }
    # 近常量判定对所有列都适用（文本列也可能 99% 是同一个值），所以统一用原序列算
    if uniq > 0:
        d["top_share"] = round(float(s.value_counts(normalize=True, dropna=True).iloc[0]), 4)
    if d["is_numeric"] and uniq > 0:
        d["min"] = float(np.nanmin(s_num))
        d["median"] = float(np.nanmedian(s_num))
        d["max"] = float(np.nanmax(s_num))
        d["skew"] = float(s_num.skew()) if uniq > 2 else 0.0
        top_share = float(s_num.value_counts(normalize=True, dropna=True).iloc[0])
        d["top_share"] = round(top_share, 4)
    return d


def build_profile(df: pd.DataFrame, label: str | None = None) -> dict:
    label = label or detect_label(df)
    n, p = df.shape
    cols = [_col_stats(df[c]) for c in df.columns]

    findings = []
    for c in cols:
        name = c["column"]

        # 1) 伪缺失：整数型变量里出现 0/1，但主体取值远大于 1
        if (c.get("is_numeric") and not c["is_binary"]
                and c["dtype"].startswith("int") and c.get("median", 0) >= 10):
            s = pd.to_numeric(df[name], errors="coerce")
            small = int((s <= 1).sum())
            if 0 < small / n < 0.15:
                findings.append({
                    "level": "warn", "column": name, "issue": "疑似伪缺失",
                    "detail": f"{small} 个样本取值 ≤1（{small / n:.1%}），而中位数为 {c['median']:.0f}，"
                              f"取值区间断裂，可能是缺失被填成 0/1",
                    "suggestion": "建议还原为 NaN 后再插补，并保留缺失指示变量",
                })

        # 2) 近常量（top_share 只对有取值的列存在；标签列不参与判定）
        if name != label and c.get("top_share") is not None and c["top_share"] >= NEAR_CONST:
            findings.append({
                "level": "info", "column": name, "issue": "近常量列",
                "detail": f"单一取值占 {c['top_share']:.1%}，方差极小",
                "suggestion": "对模型几乎无信息量，可考虑剔除（但答辩时要说明理由）",
            })

        # 3) 三分类以下的类别列，但被存成数字
        if c.get("is_numeric") and 2 < c["n_unique"] <= 9 and c.get("max", 99) <= 9:
            if not c["is_binary"]:
                findings.append({
                    "level": "info", "column": name, "issue": "疑似有序分级",
                    "detail": f"取值 {c['n_unique']} 个，范围 {c['min']:.0f}–{c['max']:.0f}",
                    "suggestion": "若有等级含义，保留整数有序编码；确认 0 是否表示'未评估'",
                })

        # 4) 强长尾
        if c.get("skew") is not None and abs(c.get("skew", 0)) >= SKEW_THRESH:
            findings.append({
                "level": "warn", "column": name, "issue": "强长尾分布",
                "detail": f"偏度 {c['skew']:.2f}，最大值 {c['max']:.0f} 远超中位数 {c['median']:.2f}",
                "suggestion": "用 log1p 或 RobustScaler，不要直接用 z-score 标准化",
            })

        # 5) 唯一值等于行数 -> 疑似 ID
        if c["n_unique"] == n and n > 0:
            findings.append({
                "level": "warn", "column": name, "issue": "疑似 ID 列",
                "detail": "每行取值唯一，不具备作为特征的意义",
                "suggestion": "建模前剔除，否则会造成无意义的切分",
            })

    # 6) 高相关列对
    num = df.drop(columns=[label] if label else [], errors="ignore").select_dtypes("number")
    corr_pairs = []
    if num.shape[1] > 1:
        cm = num.corr(numeric_only=True).abs()
        cols_n = cm.columns.tolist()
        for i in range(len(cols_n)):
            for j in range(i + 1, len(cols_n)):
                v = cm.iloc[i, j]
                if pd.notna(v) and v >= HIGH_CORR:
                    corr_pairs.append({"a": cols_n[i], "b": cols_n[j], "r": round(float(v), 4)})
        corr_pairs.sort(key=lambda x: -x["r"])

    for cp in corr_pairs[:5]:
        findings.append({
            "level": "warn", "column": f"{cp['a']} ↔ {cp['b']}", "issue": "高度共线",
            "detail": f"相关系数 {cp['r']:.4f}",
            "suggestion": "线性模型会不稳定；树模型可保留，但报告里要说明",
        })

    # 标签
    label_info = None
    if label and label in df.columns:
        vc = df[label].value_counts().sort_index()
        label_info = {
            "column": label,
            "n_classes": int(vc.size),
            "counts": {str(k): int(v) for k, v in vc.items()},
            "positive_rate": round(float(vc.iloc[-1] / len(df)), 4) if vc.size == 2 else None,
            "imbalance": round(float(vc.iloc[0] / vc.iloc[-1]), 2) if vc.size == 2 and vc.iloc[-1] else None,
        }

    total_missing = int(sum(c["missing"] for c in cols))
    # 统计特征构成时把标签列本身排除，否则数值列/二值列各多算 1 个
    feats = [c for c in cols if c["column"] != label]
    return {
        "overview": {
            "n_rows": int(n), "n_cols": int(p),
            "n_numeric": int(sum(1 for c in feats if c["is_numeric"])),
            "n_binary": int(sum(1 for c in feats if c["is_binary"])),
            "total_missing": total_missing,
            "label": label,
        },
        "label_info": label_info,
        "columns": cols,
        "findings": findings,
        "corr_pairs": corr_pairs[:10],
    }


def profile_to_text(profile: dict, max_cols: int = 60) -> str:
    """压成一段紧凑文本喂给 LLM，控制 token 消耗。"""
    o = profile["overview"]
    lines = [
        f"样本 {o['n_rows']} 行，{o['n_cols']} 列；数值列 {o['n_numeric']} 个，"
        f"二值列 {o['n_binary']} 个；缺失单元格总数 {o['total_missing']}。",
    ]
    li = profile.get("label_info")
    if li:
        lines.append(f"标签列 {li['column']}：{li['counts']}，"
                     f"阳性率 {li['positive_rate']}，不平衡比 {li['imbalance']}:1。")
    else:
        lines.append("未识别到标签列。")
    cols = profile["columns"][:max_cols]
    lines.append("列概况（列名/类型/缺失/唯一值/范围）：")
    for c in cols:
        rng = (f"{c.get('min', '')}~{c.get('max', '')}" if "min" in c else "")
        lines.append(f"  {c['column']}: {c['dtype']}, miss={c['missing']}, "
                     f"uniq={c['n_unique']}, {rng}")
    if len(profile["columns"]) > max_cols:
        lines.append(f"  ... 其余 {len(profile['columns']) - max_cols} 列略")
    if profile["findings"]:
        lines.append("已发现的问题：")
        for f in profile["findings"][:15]:
            lines.append(f"  [{f['level']}] {f['column']}: {f['issue']} — {f['detail']}")
    return "\n".join(lines)
