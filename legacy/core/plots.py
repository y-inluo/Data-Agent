# -*- coding: utf-8 -*-
"""EDA 绘图：按"图类型白名单"生成图片。

LLM 规划时只能从这个白名单里选，避免它给出无法执行的图形要求。
每个函数返回 (标题, Figure)，无法绘制时返回 None。
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402

# 中文字体：按平台优先级回退，matplotlib 会依次尝试直到找到有该字形的字体。
# Windows/macOS 自带中文字体，按名字就能命中；Linux（Streamlit Cloud）没有，
# 必须靠**仓库根目录**的 packages.txt 安装 fonts-wqy-zenhei（注意：放在子目录里
# 平台不会读取），再由下面的 _register_cjk_fonts() 把字体文件显式注册进来。
# 末尾的 DejaVu Sans 不含中文，只作兜底防止找不到任何字体时报错。
_CJK_FONT_FILES = [
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJKsc-Regular.otf",
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "/System/Library/Fonts/PingFang.ttc",
]


def _register_cjk_fonts():
    """把磁盘上能找到的中文字体文件注册给 matplotlib。

    只往 rcParams 里写字体名是不够的：font_manager 的缓存可能没扫到新装的字体，
    直接 addfont() 能绕开缓存问题。返回注册成功的文件名列表，便于排查。
    """
    registered = []
    for path in _CJK_FONT_FILES:
        try:
            if os.path.exists(path):
                font_manager.fontManager.addfont(path)
                registered.append(os.path.basename(path))
        except Exception:  # 单文件失败不应影响出图
            continue
    return registered


CJK_FONTS_FOUND = _register_cjk_fonts()

plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei",      # Windows
    "SimHei",               # Windows 备选
    "PingFang SC",          # macOS
    "Hiragino Sans GB",     # macOS 备选
    "WenQuanYi Zen Hei",    # Linux: apt fonts-wqy-zenhei
    "WenQuanYi Micro Hei",  # Linux: apt fonts-wqy-microhei
    "Noto Sans CJK SC",     # Linux: apt fonts-noto-cjk
    "DejaVu Sans",          # 兜底（无中文）
]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 110
plt.rcParams["axes.grid"] = False

PLOT_KINDS = {
    "label_dist": "标签分布（正负比例）",
    "missing": "缺失情况（各列缺失数）",
    "hist": "数值列分布直方图",
    "corr_heatmap": "特征相关性热图",
    "top_corr_label": "与标签相关性最高的特征",
    "box_by_label": "关键特征按标签分组箱线图",
}


def _fig(w, h):
    f, ax = plt.subplots(figsize=(w, h))
    return f, ax


def plot_label_dist(df, label):
    if not label or label not in df.columns:
        return None
    vc = df[label].value_counts().sort_index()
    f, ax = _fig(4.4, 3.0)
    bars = ax.bar([str(i) for i in vc.index], vc.values,
                  color=["#8fb8de", "#2f6f9f"][: len(vc)])
    for b, v in zip(bars, vc.values):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v}\n{v / len(df):.1%}",
                ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("样本数")
    ax.set_title("标签分布")
    ax.set_ylim(0, vc.values.max() * 1.22)
    f.tight_layout()
    return f"标签分布（{label}）", f


def plot_missing(df):
    miss = df.isna().sum()
    miss = miss[miss > 0]
    f, ax = _fig(5.0, 2.8)
    if miss.empty:
        ax.axis("off")
        ax.text(0.5, 0.5, "本表 isna() 未检测到缺失\n（注意：可能存在被填成 0/1 的伪缺失）",
                ha="center", va="center", fontsize=11, color="#555555")
    else:
        ax.barh(miss.index[::-1], miss.values[::-1], color="#c96a5a")
        ax.set_xlabel("缺失数")
        ax.set_title("各列缺失情况")
    f.tight_layout()
    return "缺失情况", f


def plot_hist(df, label=None, max_cols=6):
    num = df.drop(columns=[label] if label else [], errors="ignore").select_dtypes("number")
    # 二值列画直方图没有意义，排除
    num = num[[c for c in num.columns if num[c].dropna().nunique() > 2]]
    if num.shape[1] == 0:
        return None
    # 优先画偏度大的列，它们更需要被看见
    order = num.skew(numeric_only=True).abs().sort_values(ascending=False).index
    cols = list(order[:max_cols])
    rows = int(np.ceil(len(cols) / 3))
    f, axes = plt.subplots(rows, 3, figsize=(10, 2.5 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, c in zip(axes, cols):
        s = pd.to_numeric(df[c], errors="coerce").dropna()
        sk = float(s.skew())
        if sk > 3 and s.min() >= 0:
            # 长尾列取 log1p，否则整张图会被极值压成一根线
            v, tag = np.log1p(s), "，log1p"
        else:
            v, tag = s, ""
        ax.hist(v, bins=30, color="#6b9bc3", edgecolor="white")
        ax.set_title(f"{c}（偏度 {sk:.1f}{tag}）", fontsize=9)
        ax.tick_params(labelsize=8)
    for ax in axes[len(cols):]:
        ax.axis("off")
    f.tight_layout()
    return f"数值列分布（按偏度取前 {len(cols)} 列，长尾列已取 log1p）", f


def plot_corr_heatmap(df, label=None, max_cols=30):
    num = df.drop(columns=[label] if label else [], errors="ignore").select_dtypes("number")
    if num.shape[1] < 2:
        return None
    if num.shape[1] > max_cols:
        keep = num.skew(numeric_only=True).abs().sort_values(ascending=False).index[:max_cols]
        num = num[keep]
    cm = num.corr(numeric_only=True)
    f, ax = _fig(7.6, 6.2)
    im = ax.imshow(cm.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cm.columns)))
    ax.set_xticklabels(cm.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(cm.index)))
    ax.set_yticklabels(cm.index, fontsize=7)
    ax.set_title(f"相关性热图（显示 {len(cm.columns)} 列）", fontsize=10)
    f.colorbar(im, ax=ax, shrink=0.8, label="Pearson r")
    f.tight_layout()
    return "相关性热图", f


def plot_top_corr_label(df, label, top=12):
    if not label or label not in df.columns:
        return None
    num = df.drop(columns=[label], errors="ignore").select_dtypes("number")
    if num.shape[1] == 0:
        return None
    r = num.corrwith(pd.to_numeric(df[label], errors="coerce")).dropna()
    r = r.reindex(r.abs().sort_values(ascending=False).index)[:top][::-1]
    f, ax = _fig(5.6, max(2.6, 0.26 * len(r) + 1.2))
    colors = ["#c96a5a" if v > 0 else "#5b8cba" for v in r.values]
    ax.barh(r.index, r.values, color=colors)
    ax.axvline(0, color="#888888", lw=0.8)
    ax.set_xlabel("与标签的相关系数")
    ax.set_title("相关性最高的特征（红色为正相关）", fontsize=10)
    ax.tick_params(labelsize=8)
    f.tight_layout()
    return "与标签相关性最高的特征", f


def plot_box_by_label(df, label, top=6):
    if not label or label not in df.columns or df[label].nunique() != 2:
        return None
    num = df.drop(columns=[label], errors="ignore").select_dtypes("number")
    # 只对非二值列画箱线图
    num = num[[c for c in num.columns if num[c].dropna().nunique() > 2]]
    if num.shape[1] == 0:
        return None
    r = num.corrwith(pd.to_numeric(df[label], errors="coerce")).abs().dropna()
    cols = list(r.sort_values(ascending=False).index[:top])
    rows = int(np.ceil(len(cols) / 3))
    f, axes = plt.subplots(rows, 3, figsize=(10, 2.4 * rows))
    axes = np.atleast_1d(axes).ravel()
    groups = sorted(df[label].dropna().unique())
    for ax, c in zip(axes, cols):
        data = [pd.to_numeric(df.loc[df[label] == g, c], errors="coerce").dropna() for g in groups]
        bp = ax.boxplot(data, patch_artist=True, widths=0.55)
        # 不传 labels=/tick_labels=：matplotlib 3.9 弃用 labels、新版已移除，
        # 而旧版又没有 tick_labels。用 set_xticks + set_xticklabels 全版本通用。
        ax.set_xticks(range(1, len(groups) + 1))
        ax.set_xticklabels([f"{label}={g}" for g in groups], fontsize=8)
        for patch, col in zip(bp["boxes"], ["#8fb8de", "#c96a5a"]):
            patch.set_facecolor(col)
            patch.set_alpha(0.8)
        ax.set_title(c, fontsize=9)
        ax.tick_params(labelsize=8)
    for ax in axes[len(cols):]:
        ax.axis("off")
    f.tight_layout()
    return "关键特征按标签分组的分布", f


RENDERERS = {
    "label_dist": lambda df, label: plot_label_dist(df, label),
    "missing": lambda df, label: plot_missing(df),
    "hist": lambda df, label: plot_hist(df, label),
    "corr_heatmap": lambda df, label: plot_corr_heatmap(df, label),
    "top_corr_label": lambda df, label: plot_top_corr_label(df, label),
    "box_by_label": lambda df, label: plot_box_by_label(df, label),
}


def render(kind, df, label=None):
    fn = RENDERERS.get(kind)
    return fn(df, label) if fn else None
