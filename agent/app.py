# -*- coding: utf-8 -*-
"""数据准备与探索智能体 —— 预处理 + EDA。

链路：上传表格 → 数据体检（预处理智能体）→ LLM 决定分析计划 → 执行出图
      → LLM 写解读 → 支持追问。

设计原则：
  - LLM 只负责"决定看什么"和"写结论"，所有数值计算与绘图都在本地完成
  - 没有 API Key 或调用失败时自动降级为规则模式，页面始终可用
"""

import io
import os
import sys
import traceback
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))
from core import llm, plots, profile as prof  # noqa: E402

st.set_page_config(page_title="数据准备与探索智能体", page_icon="◆", layout="wide")

DATA_HINT = "数据已脱敏，仅用于《数据科学与工程》课程学术研究。"


def read_table(upload, path):
    if upload is not None:
        name = upload.name.lower()
        return (pd.read_csv(upload) if name.endswith(".csv")
                else pd.read_excel(upload, sheet_name=0)), upload.name
    if path and Path(path).exists():
        return pd.read_excel(path, sheet_name="Sheet1"), Path(path).name
    return None, None


def exec_summary(df, profile):
    o = profile["overview"]
    parts = [f"实际行数 {o['n_rows']}，列数 {o['n_cols']}。"]
    if profile["label_info"]:
        li = profile["label_info"]
        parts.append(f"标签 {li['column']} 分布 {li['counts']}。")
    if profile["corr_pairs"]:
        cp = profile["corr_pairs"][0]
        parts.append(f"最高共线：{cp['a']} 与 {cp['b']}，r={cp['r']}。")
    warn = [f for f in profile["findings"] if f["level"] == "warn"]
    parts.append(f"共标记 {len(profile['findings'])} 个问题，其中 {len(warn)} 个需要处理。")
    return " ".join(parts)


def main():
    # Streamlit Cloud 的 Secrets 只进 st.secrets，不会进环境变量，这里做一次桥接
    try:
        for _k, _v in st.secrets.items():
            if isinstance(_v, str):
                os.environ.setdefault(_k, _v)
    except Exception:
        pass

    st.title("数据准备与探索智能体")
    st.caption("预处理 → EDA ｜ 由大模型决定分析路径，计算与绘图全部在本地执行 ｜ " + DATA_HINT)

    with st.sidebar:
        st.subheader("模型配置")
        key_in = st.text_input("大模型 API Key", type="password",
                               value=os.getenv("LLM_API_KEY", "") or os.getenv("DEEPSEEK_API_KEY", ""),
                               help="留空则使用规则模式；也可写在 .env 文件里")
        model_in = st.text_input("模型名", value=os.getenv("LLM_MODEL", "deepseek-chat"))
        st.caption("换平台：在 .env 里改 LLM_BASE_URL 与 LLM_MODEL 即可")
        if model_in:
            os.environ["LLM_MODEL"] = model_in
        ready = llm.is_ready(key_in)
        st.caption("当前模式：" + ("大模型驱动" if ready else "规则模式（未配置 Key）"))

        st.divider()
        st.subheader("数据来源")
        up = st.file_uploader("上传 Excel / CSV", type=["xlsx", "xls", "csv"])
        default_path = Path(__file__).parent.parent / "aki.xlsx"
        use_default = st.checkbox(f"使用本地数据集（{default_path.name}）",
                                  value=default_path.exists())
        st.divider()
        run = st.button("开始分析", type="primary", width="stretch")

    if run:
        st.session_state.pop("result", None)
        st.session_state.pop("chat", None)
        df, fname = read_table(up, default_path if use_default else None)
        if df is None:
            st.error("没有数据：请上传文件，或勾选使用本地数据集。")
            return

        try:
            with st.status("正在分析…", expanded=True) as stt:
                st.write("① 读取表格")
                if df.shape[0] == 0:
                    st.error("表格为空。")
                    return

                st.write("② 数据体检（预处理智能体）")
                label = prof.detect_label(df)
                profile = prof.build_profile(df, label)
                ptext = prof.profile_to_text(profile)

                st.write("③ 制定 EDA 计划")
                plan = None
                if ready:
                    plan = llm.plan_eda(profile, ptext, api_key=key_in)
                    if plan is None:
                        st.write("　模型未返回可用的计划，降级为规则模式")
                if plan is None:
                    plan = llm.fallback_plan(profile)

                st.write(f"④ 执行：{len(plan['plots'])} 类图")
                figures = []
                for kind in plan["plots"]:
                    got = plots.render(kind, df, label)
                    if got:
                        figures.append((kind, got[0], got[1]))

                st.write("⑤ 生成解读")
                narration = None
                if ready:
                    narration = llm.narrate(ptext, plan, exec_summary(df, profile),
                                            api_key=key_in)

                stt.update(label="分析完成", state="complete", expanded=False)
        except Exception:
            st.error("分析过程中出错：\n\n```\n" + traceback.format_exc()[-1200:] + "\n```")
            return

        st.session_state["result"] = {
            "df": df, "name": fname, "label": label, "profile": profile,
            "ptext": ptext, "plan": plan, "figures": figures,
            "narration": narration,
        }

    res = st.session_state.get("result")
    if not res:
        st.info("在左侧选择数据源，然后点击「开始分析」。")
        return

    profile, plan = res["profile"], res["plan"]
    o = profile["overview"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("样本数", f"{o['n_rows']}")
    c2.metric("列数", f"{o['n_cols']}")
    if profile["label_info"]:
        li = profile["label_info"]
        c3.metric("阳性率", f"{(li['positive_rate'] or 0):.1%}")
        c4.metric("不平衡比", f"{li['imbalance']}:1")
    else:
        c3.metric("数值列", f"{o['n_numeric']}")
        c4.metric("二值列", f"{o['n_binary']}")

    t1, t2, t3 = st.tabs(["数据体检", "图表", "文字解读"])

    with t1:
        st.markdown(f"**分析计划来源**：{'大模型决策' if plan.get('source') == 'llm' else '规则模式'}")
        if plan.get("note"):
            st.caption(plan["note"])
        if plan.get("risks"):
            st.markdown("**模型预判的风险**")
            for r in plan["risks"]:
                st.markdown(f"- {r}")

        st.markdown("**发现的问题**")
        fd = pd.DataFrame(profile["findings"])
        if fd.empty:
            st.success("没有发现明显的数据质量问题。")
        else:
            fd = fd.rename(columns={"level": "级别", "column": "列", "issue": "问题",
                                    "detail": "详情", "suggestion": "建议"})
            st.dataframe(fd, width="stretch", hide_index=True)

        st.markdown("**列概况**")
        cols = pd.DataFrame(profile["columns"])
        keep = [c for c in ["column", "dtype", "missing", "n_unique", "min",
                            "median", "max", "skew"] if c in cols.columns]
        st.dataframe(cols[keep].rename(columns={
            "column": "列名", "dtype": "类型", "missing": "缺失",
            "n_unique": "唯一值", "min": "最小", "median": "中位",
            "max": "最大", "skew": "偏度"}), width="stretch",
            height=320, hide_index=True)

    with t2:
        if not res["figures"]:
            st.warning("本次没有生成图表。")
        for i, (kind, title, fig) in enumerate(res["figures"]):
            st.markdown(f"**{title}**  \n`{kind}`")
            st.pyplot(fig, width="stretch")

    with t3:
        if res["narration"]:
            st.markdown(res["narration"])
        else:
            st.warning("未生成解读：当前为规则模式，或模型调用失败。")
            st.markdown("规则模式下的固定结论：")
            st.markdown(f"- 共 {len(profile['findings'])} 个问题，"
                        f"其中 {sum(1 for f in profile['findings'] if f['level'] == 'warn')} 个需要处理")
            for f in profile["findings"][:8]:
                st.markdown(f"- **{f['column']}**：{f['issue']} —— {f['suggestion']}")

    st.divider()
    st.subheader("追问")
    if "chat" not in st.session_state:
        st.session_state["chat"] = []
    for role, msg in st.session_state["chat"]:
        with st.chat_message(role):
            st.markdown(msg)
    q = st.chat_input("就这份数据提问，例如：哪几列共线最严重？")
    if q:
        st.session_state["chat"].append(("user", q))
        ctx = res["ptext"][:6000]
        if res["narration"]:
            ctx += "\n\n已有解读：\n" + res["narration"][:1500]
        if not ready:
            a = "当前为规则模式，未配置 API Key，无法回答自由提问。"
        else:
            a = llm.answer(q, ctx, api_key=key_in)
        st.session_state["chat"].append(("assistant", a))
        st.rerun()


if __name__ == "__main__":
    main()
