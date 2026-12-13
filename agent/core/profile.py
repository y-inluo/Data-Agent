"""数据体检；只计算和建议，不修改原始数据。"""
from __future__ import annotations

import json
import numpy as np
import pandas as pd


# AI 辅助：标签识别及非有限值规范化。待使用者逐段审阅。
def detect_label(df):
    lookup = {str(c).strip().lower(): c for c in df.columns}
    return next((lookup[c] for c in ("y", "label", "target", "outcome", "tag") if c in lookup), None)


def numeric_features(df, label=None):
    return df.drop(columns=[label], errors="ignore").select_dtypes(include="number").replace([np.inf, -np.inf], np.nan)


# AI 辅助：通用阈值体检。阈值统一适用于上传表格，不按列名硬编码结论。
def build_profile(df, label=None):
    if df.empty or len(df.columns) == 0:
        raise ValueError("数据表为空，请上传至少含一行数据和一列字段的表格。")
    if not df.columns.is_unique:
        raise ValueError("字段名重复，请先为每一列设置唯一名称。")
    if label is not None and label not in df.columns:
        raise ValueError("所选标签列不存在。")
    num = numeric_features(df, label)
    n = len(df)
    columns, findings = [], []

    def add(kind, cols, detail, suggestion):
        findings.append({"kind": kind, "columns": cols, "detail": detail, "suggestion": suggestion})

    for c in df.columns:
        s = df[c]
        clean = s.dropna()
        counts = clean.value_counts()
        unique = int(clean.nunique())
        dominant = float(counts.iloc[0] / len(clean)) if len(clean) else 0.0
        row = {"name": str(c), "dtype": str(s.dtype), "missing": int(s.isna().sum()),
               "missing_rate": round(float(s.isna().mean()), 4), "unique": unique}
        if c in num:
            finite = num[c].dropna()
            row.update({"min": float(finite.min()) if len(finite) else None,
                        "max": float(finite.max()) if len(finite) else None,
                        "skew": float(finite.skew()) if len(finite) > 2 and finite.nunique() > 1 else 0.0})
        columns.append(row)
        if row["missing"]:
            add("missing", [str(c)], f"{c} 缺失 {row['missing']} 例（{row['missing_rate']:.1%}）。", "先确认缺失原因；插补参数须在训练集拟合。")
        if c == label:
            continue
        if unique <= 1:
            add("constant", [str(c)], f"{c} 为常量或全缺失列。", "确认字段含义后考虑删除。")
        elif dominant >= 0.95:
            add("near_constant", [str(c)], f"{c} 近常量，最常见值占 {dominant:.1%}。", "检查稀有值是否有业务意义，再决定保留。")
        if c not in num:
            if len(clean) >= 20 and unique / len(clean) >= 0.98:
                add("possible_id", [str(c)], f"{c} 高基数字符串，疑似 ID 或自由文本。", "核实是否可作特征，避免标识符泄露。")
            continue
        finite = num[c].dropna()
        inf_count = int(np.isinf(s.to_numpy(dtype=float, na_value=np.nan)).sum())
        if inf_count:
            add("non_finite", [str(c)], f"{c} 含 {inf_count} 个无穷值。", "核实来源后转换为缺失，再决定处理方式。")
        if len(finite) < 3 or finite.nunique() <= 1:
            continue
        skew = float(finite.skew())
        if abs(skew) > 3 and finite.nunique() > 10:
            add("long_tail", [str(c)], f"{c} 强长尾，偏度 {skew:.2f}。", "核实极端值；非负变量可用 log1p 展示，勿直接删除。")
        integer = bool(np.allclose(finite, np.round(finite)))
        if integer and 3 <= finite.nunique() <= 10:
            add("possible_ordinal", [str(c)], f"{c} 有 {finite.nunique()} 个整数取值，疑似有序分级或分类变量。", "需字段字典确认顺序，不能仅凭编码判定连续变量。")
        if (len(finite) >= 20 and finite.nunique() / len(finite) >= 0.98 and integer
                and finite.is_monotonic_increasing):
            add("possible_id", [str(c)], f"{c} 为几乎唯一的递增整数，疑似 ID。", "核实是否为记录编号，通常不应作为特征。")
        # 对量级明显分离的低值作提示；不能认定低值必然无效。
        low = finite <= 1
        high = finite[~low]
        if low.any() and low.mean() <= 0.1 and len(high) and high.median() >= 20 and high.min() > 1:
            add("possible_sentinel", [str(c)], f"{c} 疑似伪缺失：{int(low.sum())} 例 ≤1（{low.mean():.1%}），其余值中位数 {high.median():.2f}。", "低值仅为候选哨兵值，须核实单位及有效范围，未经确认不替换。")

    corr_pairs = []
    corr = num.corr()
    for i, a in enumerate(corr.columns):
        for b in corr.columns[i + 1:]:
            r = corr.loc[a, b]
            if pd.notna(r) and abs(r) >= 0.9:
                pair = {"a": str(a), "b": str(b), "r": round(float(r), 4)}
                corr_pairs.append(pair)
                add("collinear", [str(a), str(b)], f"{a} ↔ {b} 强共线，Pearson r={r:.4f}。", "核实重复测量；后续建模可择一保留或使用正则化，相关不代表因果。")
    corr_pairs.sort(key=lambda p: abs(p["r"]), reverse=True)
    label_info = {}
    if label is not None:
        counts = df[label].value_counts()
        label_info = {"n_classes": len(counts), "counts": {str(k): int(v) for k, v in counts.items()},
                      "missing": int(df[label].isna().sum())}
        if 0 < len(counts) <= 20:
            label_info["imbalance"] = round(float(counts.max() / counts.min()), 2)
        if set(counts.index).issubset({0, 1}) and len(counts):
            label_info["positive_rate"] = round(float((df[label].dropna() == 1).mean()), 4)
    return {"overview": {"n_rows": n, "n_cols": len(df.columns), "n_numeric": len(num.columns),
                         "n_binary": sum(num[c].nunique() == 2 for c in num),
                         "total_missing": int(df.isna().sum().sum()), "label": label,
                         "duplicate_rows": int(df.duplicated().sum())},
            "columns": columns, "findings": findings, "corr_pairs": corr_pairs, "label_info": label_info}


# AI 辅助：构造有限长度的统计摘要，不传送原始记录或分类取值。
def profile_to_text(profile, max_chars=6500):
    safe_label = {k: v for k, v in profile["label_info"].items() if k != "counts"}
    summary = {"overview": profile["overview"], "label_info": safe_label,
               "corr_pairs": profile["corr_pairs"][:10],
               "findings": [f["detail"] for f in profile["findings"][:30]]}
    text = json.dumps(summary, ensure_ascii=False, default=str)
    return text[:max_chars]
