"""白名单绘图工具；不执行模型返回的代码。"""
from __future__ import annotations

import threading
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.text import Text
from core.profile import numeric_features

# AI 辅助：直接注册随程序分发的字体文件，不依赖云端安装或字体缓存。
FONT_PATH = Path(__file__).resolve().parents[1] / "assets" / "fonts" / "NotoSansCJKsc-Regular.otf"
_bundled_name = None
if FONT_PATH.is_file():
    font_manager.fontManager.addfont(str(FONT_PATH))
    _bundled_name = font_manager.FontProperties(fname=str(FONT_PATH)).get_name()
_available = {f.name for f in font_manager.fontManager.ttflist}
_candidates = [_bundled_name, "Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Zen Hei", "SimHei"]
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = [f for f in _candidates if f in _available] + ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 110
PLOT_LOCK = threading.RLock()
PLOT_KINDS = ("label_dist", "missing", "hist", "corr_heatmap", "top_corr_label", "box_by_label",
              "box_all", "category_dist", "scatter")
PLOT_VERSION = 3


def _finish(title, fig):
    # 将具体字体文件绑定到每个文字对象，保留字号；即便其他库重设rcParams也有效。
    if FONT_PATH.is_file():
        for text in fig.findobj(match=Text):
            properties = text.get_fontproperties().copy()
            properties.set_file(str(FONT_PATH))
            text.set_fontproperties(properties)
    fig.tight_layout()
    return title, fig


# AI 辅助：每页最多9列，覆盖所有数值列（包括常量、全缺失列及数值标签）。
def _distribution_pages(kind, df):
    numeric = df.select_dtypes(include="number").replace([np.inf, -np.inf], np.nan)
    if kind == "box_all":
        cols = list(numeric.columns)
        heading = "逐变量箱线图（原始尺度，显示离群点）"
    else:
        cols = [c for c in df if c not in numeric or df[c].nunique() <= 10]
        heading = "分类与低基数离散字段频数（类型需核实）"
    for start in range(0, len(cols), 9):
        batch = cols[start:start + 9]
        ncols = min(3, len(batch))
        nrows = (len(batch) + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 3.5 * nrows), squeeze=False)
        for ax, c in zip(axes.flat, batch):
            if kind == "box_all":
                values = numeric[c].dropna()
                if values.empty:
                    ax.text(0.5, 0.5, "无有限数值，无法计算箱线图", ha="center", va="center", transform=ax.transAxes)
                    ax.set_xticks([])
                else:
                    ax.boxplot(values.to_numpy(), showfliers=True, patch_artist=True,
                               boxprops={"facecolor": "#93c5fd"}, medianprops={"color": "#b91c1c"},
                               flierprops={"marker": ".", "markersize": 3, "alpha": 0.5})
                    ax.set_xticks([1], ["分布"])
                    ax.set_ylabel("原始值")
                ax.set_title(f"{c} · 有效n={len(values)}")
            else:
                counts = df[c].dropna().value_counts()
                top = counts.head(15)
                names, values = [str(x)[:24] for x in top.index], list(top.values)
                if len(counts) > 15:
                    names.append("（其余类别合计）")
                    values.append(int(counts.iloc[15:].sum()))
                missing = int(df[c].isna().sum())
                if missing:
                    names.append("（缺失）")
                    values.append(missing)
                ax.barh(range(len(names)), values, color="#0d9488")
                ax.set_yticks(range(len(names)), names)
                ax.invert_yaxis()
                ax.set_xlabel("样本数")
                ax.set_title(str(c))
        for ax in list(axes.flat)[len(batch):]:
            ax.set_visible(False)
        title = f"{heading} · 第{start // 9 + 1}/{(len(cols) + 8) // 9}页"
        fig.suptitle(title, fontsize=11)
        yield _finish(title, fig)


def render_many(kind, df, label=None, columns=None):
    """完整渲染入口：逐变量图分页全部输出，不受模型选列或6列上限影响。"""
    if kind in ("box_all", "category_dist"):
        yield from _distribution_pages(kind, df)
    else:
        result = render(kind, df, label, columns)
        if result:
            yield result


def _ranked_numeric(df, label=None, columns=None):
    num = numeric_features(df, label)
    num = num.loc[:, num.nunique() > 1]
    if columns:
        picked = [c for c in columns if c in num]
        num = num[picked + [c for c in num if c not in picked]]
    return num


# AI 辅助：单页图表；多页逐变量图请通过 render_many 完整读取。
def render(kind, df, label=None, columns=None):
    if kind not in PLOT_KINDS:
        raise ValueError("不支持的图表类型")
    if kind in ("box_all", "category_dist"):
        return next(_distribution_pages(kind, df), None)
    num = _ranked_numeric(df, label, columns)
    if kind == "label_dist":
        if label is None:
            return None
        s = df[label].dropna()
        if s.empty:
            return None
        fig, ax = plt.subplots(figsize=(8, 4))
        if s.nunique() <= 20:
            counts = s.value_counts()
            ax.bar([str(c) for c in counts.index], counts.values, color="#2563eb")
            ax.set_ylabel("样本数")
        elif pd.api.types.is_numeric_dtype(s):
            ax.hist(s.replace([np.inf, -np.inf], np.nan).dropna(), bins=25, color="#2563eb")
        else:
            counts = s.value_counts().head(15)
            ax.barh([str(c) for c in counts.index], counts.values)
        title = f"标签分布：{label}"
    elif kind == "missing":
        missing = df.isna().mean().sort_values(ascending=False).head(20)
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.bar(range(len(missing)), missing.values * 100, color="#0d9488")
        ax.set_xticks(range(len(missing)), missing.index, rotation=65, ha="right")
        ax.set_ylabel("缺失比例（%）")
        title = "缺失值概览（最多20列）"
        if not missing.any():
            ax.text(0.5, 0.65, "未发现显式缺失值", transform=ax.transAxes, ha="center")
    elif kind == "hist":
        if num.empty:
            return None
        # 优先展示强长尾字段；仅改变绘图尺度，不修改数据。
        order = list(num.skew().abs().sort_values(ascending=False).index) if not columns else list(num.columns)
        cols = order[:6]
        fig, axes = plt.subplots(2, 3, figsize=(12, 7))
        transformed = False
        for ax, c in zip(axes.flat, cols):
            s = num[c].dropna()
            use_log = bool(s.min() >= 0 and abs(s.skew()) > 3 and s.nunique() > 10)
            if use_log:
                s = np.log1p(s)
                transformed = True
            ax.hist(s, bins=20, color="#2563eb", alpha=0.8)
            ax.set_title(f"{c}" + (" · log1p" if use_log else ""))
            ax.set_ylabel("频数")
        for ax in list(axes.flat)[len(cols):]:
            ax.set_visible(False)
        title = "数值分布" + ("（长尾列已取 log1p）" if transformed else "")
        fig.suptitle(title)
        return _finish(title, fig)
    elif kind == "corr_heatmap":
        if len(num.columns) < 2:
            return None
        corr = num.iloc[:, :20].corr()
        fig, ax = plt.subplots(figsize=(9, 7))
        im = ax.imshow(corr.to_numpy(), vmin=-1, vmax=1, cmap="RdBu_r")
        ax.set_xticks(range(len(corr)), corr.columns, rotation=90)
        ax.set_yticks(range(len(corr)), corr.columns)
        fig.colorbar(im, ax=ax, label="Pearson r")
        title = "数值特征相关矩阵（最多20列）"
    elif kind == "top_corr_label":
        if label is None or not pd.api.types.is_numeric_dtype(df[label]) or num.empty:
            return None
        y = df[label].replace([np.inf, -np.inf], np.nan)
        r = num.corrwith(y).dropna()
        r = r.reindex(r.abs().sort_values(ascending=False).index).head(15).sort_values()
        if r.empty:
            return None
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.barh(r.index, r.values, color="#0d9488")
        ax.set_xlabel("Pearson r（相关不代表因果）")
        title = f"与标签 {label} 的相关性"
    elif kind == "scatter":
        continuous = num.loc[:, num.nunique() > 2]
        if len(continuous.columns) < 2:
            return None
        corr = continuous.corr()
        pairs = [(a, b, float(corr.loc[a, b])) for i, a in enumerate(corr.columns)
                 for b in corr.columns[i + 1:] if pd.notna(corr.loc[a, b])]
        pairs.sort(key=lambda p: abs(p[2]), reverse=True)
        pairs = pairs[:3]
        if not pairs:
            return None
        fig, axes = plt.subplots(1, len(pairs), figsize=(5 * len(pairs), 4), squeeze=False)
        for ax, (a, b, r) in zip(axes.flat, pairs):
            paired = continuous[[a, b]].dropna()
            ax.scatter(paired[a], paired[b], s=9, alpha=0.4, color="#2563eb", edgecolors="none")
            ax.set_xlabel(str(a))
            ax.set_ylabel(str(b))
            ax.set_title(f"r={r:.3f} · 有效n={len(paired)}")
        title = "特征关系散点图（相关性最强的最多3对，原始尺度）"
        fig.suptitle(title, fontsize=11)
        return _finish(title, fig)
    else:
        if label is None or not 2 <= df[label].nunique() <= 10 or num.empty:
            return None
        groups = list(df[label].dropna().unique())
        cols = list(num.columns[:4])
        fig, axes = plt.subplots(1, len(cols), figsize=(4 * len(cols), 4), squeeze=False)
        for ax, c in zip(axes.flat, cols):
            values = [num.loc[df[label] == g, c].dropna().to_numpy() for g in groups]
            ax.boxplot(values, tick_labels=[str(g) for g in groups], showfliers=False)
            ax.set_title(str(c))
            ax.set_xlabel(str(label))
        title = "按标签分组的箱线图（隐藏离群点标记，未删除数据）"
        fig.suptitle(title, fontsize=11)
        return _finish(title, fig)
    ax.set_title(title)
    return _finish(title, fig)
