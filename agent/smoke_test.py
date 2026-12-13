# -*- coding: utf-8 -*-
"""冒烟测试：不启动 Streamlit，直接验证核心链路（画像 -> 计划 -> 出图）。"""

import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

import pandas as pd

from core import llm, plots, profile as prof

OUT = ROOT / "_smoke"
OUT.mkdir(exist_ok=True)

df = pd.read_excel(ROOT.parent / "aki.xlsx", sheet_name="Sheet1")
print("shape:", df.shape)

label = prof.detect_label(df)
print("label:", label)

p = prof.build_profile(df, label)
print("overview:", p["overview"])
print("label_info:", p["label_info"])
print("findings:", len(p["findings"]))
for f in p["findings"][:12]:
    print(f"  [{f['level']}] {f['column']}: {f['issue']} — {f['detail'][:48]}")
print("corr_pairs:", p["corr_pairs"][:3])

txt = prof.profile_to_text(p)
print("profile_text chars:", len(txt))

plan = llm.fallback_plan(p)
print("fallback plan:", plan["plots"], plan["focus_columns"][:3])

ok = 0
for kind in plots.PLOT_KINDS:
    got = plots.render(kind, df, label)
    if got:
        title, fig = got
        fig.savefig(OUT / f"{kind}.png", bbox_inches="tight")
        ok += 1
        print(f"  plot ok: {kind} -> {title}")
    else:
        print(f"  plot skip: {kind}")
print(f"plots rendered: {ok}/{len(plots.PLOT_KINDS)}")

# ---- 回归测试：混合类型表（文本列 + 缺失 + ID 列）----
# aki.xlsx 全是数值列，覆盖不到"文本列没有 top_share"这类分支，这里显式造一份。
import numpy as np  # noqa: E402

rng = np.random.default_rng(0)
mixed = pd.DataFrame({
    "MSZoning": ["RL"] * 90 + ["RM"] * 8 + ["FV"] * 2,
    "Street": ["Pave"] * 98 + ["Grvl"] * 2,
    "Alley": [None] * 95 + ["Grvl"] * 5,
    "LotArea": rng.integers(1000, 20000, 100),
    "YearBuilt": rng.integers(1900, 2020, 100),
    "SalePrice": rng.integers(50000, 500000, 100),
    "Id": range(100),
})
print("mixed shape:", mixed.shape)
mlabel = prof.detect_label(mixed)
pm = prof.build_profile(mixed, mlabel)
print("mixed label:", mlabel, "| findings:", len(pm["findings"]))
for f in pm["findings"][:6]:
    print(f"  [{f['level']}] {f['column']}: {f['issue']} — {f['detail'][:40]}")
mk = 0
for kind in plots.PLOT_KINDS:
    got = plots.render(kind, mixed, mlabel)
    if got:
        got[1].savefig(OUT / f"mixed_{kind}.png", bbox_inches="tight")
        mk += 1
    print(f"  mixed plot {'ok  ' if got else 'skip'}: {kind}")
print(f"mixed plots: {mk}/{len(plots.PLOT_KINDS)}")

print("smoke PASS")
