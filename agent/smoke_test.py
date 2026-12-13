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
print("smoke PASS")
