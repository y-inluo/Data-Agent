"""数据准备与探索智能体。AI 辅助实现；各逻辑段落待使用者审阅。"""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import zipfile
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from core.profile import build_profile, detect_label, profile_to_text
from core.plots import render_many, PLOT_LOCK, PLOT_VERSION
from core import llm

DATA_HINT = "仅用于《数据科学与工程》课程学术研究。请仅上传有权使用、且已完成必要脱敏的数据。"
st.set_page_config(page_title="数据准备与探索智能体", page_icon="📊", layout="wide")


# AI 辅助：输入读取与大小限制；Excel 只读取首个工作表，不保存上传文件。
def read_table(data, suffix):
    if len(data) > 20 * 1024 * 1024:
        raise ValueError("文件超过20MB，请先缩小数据范围。")
    if suffix.lower() == ".csv":
        for enc in ("utf-8-sig", "gb18030"):
            try:
                df = pd.read_csv(io.BytesIO(data), encoding=enc, nrows=20001)
                break
            except UnicodeDecodeError:
                continue
        else:
            raise ValueError("CSV编码无法识别，请另存为UTF-8。")
    elif suffix.lower() == ".xlsx":
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            if sum(f.file_size for f in archive.infolist()) > 100 * 1024 * 1024:
                raise ValueError("Excel解压后过大，请转为CSV或缩小表格。")
        df = pd.read_excel(io.BytesIO(data), engine="openpyxl", nrows=20001)
    else:
        raise ValueError("仅支持 .csv 和 .xlsx 文件。")
    if df.empty:
        raise ValueError("表格没有数据行。")
    if len(df) > 20000 or len(df.columns) > 150:
        raise ValueError("当前支持最多20000行、150列，请缩小表格后重试。")
    df.columns = [str(c) for c in df.columns]
    return df


# AI 辅助：兼容 .env、进程环境变量和 Streamlit Cloud Secrets。
def get_config():
    config = {}
    for name, default in (("LLM_API_KEY", ""), ("LLM_BASE_URL", "https://open.bigmodel.cn/api/paas/v4/"), ("LLM_MODEL", "glm-4-flash")):
        try:
            value = st.secrets.get(name, os.getenv(name, default))
        except (FileNotFoundError, st.errors.StreamlitSecretNotFoundError):
            value = os.getenv(name, default)
        config[{"LLM_API_KEY": "api_key", "LLM_BASE_URL": "base_url", "LLM_MODEL": "model"}[name]] = str(value)
    return config


st.title("数据准备与探索智能体")
st.caption("上传表格，让工具计算事实，让大模型规划与解读。")
st.caption(DATA_HINT)
config = get_config()
with st.sidebar:
    st.header("数据与运行设置")
    uploaded = st.file_uploader("上传 CSV / Excel", type=["csv", "xlsx"])
    if llm.is_ready(config["api_key"]):
        st.success("当前模式：大模型驱动（已配置 Key，连接待验证）")
    else:
        st.info("当前模式：规则模式（未配置 Key）")
    consent = st.checkbox("允许将统计摘要发送给大模型", value=False,
                          help="只发送列名、汇总统计、问题和有限对话，不发送原始表格行。字段名也可能敏感，请先核查。")
    if llm.is_ready(config["api_key"]) and not consent:
        st.caption("未允许发送摘要，本次采用规则模式。")
    st.caption("Excel读取首个工作表；上限20MB、20000行、150列。")


# AI 辅助：按文件摘要保存会话内数据，切换输入时清除旧结论和对话。
data, source = None, ""
if uploaded is not None:
    data, source = uploaded.getvalue(), uploaded.name
fingerprint = hashlib.sha256(data).hexdigest() if data is not None else None
if st.session_state.get("input_id") != fingerprint:
    for key in ("df", "result", "messages", "analysis_id"):
        st.session_state.pop(key, None)
    st.session_state.input_id = fingerprint
if data is not None and "df" not in st.session_state:
    try:
        st.session_state.df = read_table(data, Path(source).suffix)
    except Exception as exc:
        message = str(exc) if isinstance(exc, ValueError) else "文件读取失败，请检查格式、编码或文件是否损坏。"
        st.error(message)
df = st.session_state.get("df")
label = None
if df is not None:
    st.write(f"数据来源：{source} · {len(df)} 行 × {len(df.columns)} 列")
    guess = detect_label(df)
    options = [None] + list(df.columns)
    selected = st.selectbox("标签列（可选，可手动修正自动识别结果）", list(range(len(options))),
                            index=options.index(guess),
                            format_func=lambda i: "无标签" if i == 0 else options[i])
    label = options[selected]
    with st.expander("数据预览（仅在当前会话展示）"):
        st.dataframe(df.head(10), width="stretch")
analysis_id = (fingerprint, label, PLOT_VERSION)
if st.session_state.get("analysis_id") != analysis_id:
    st.session_state.pop("result", None)
    st.session_state.messages = []


# AI 辅助：五步分析链路；模型服务失败时保留本地统计结果。
if st.button("开始分析", type="primary"):
    if df is None:
        st.warning("没有数据，请先上传表格。")
    else:
        with st.status("正在分析…", expanded=True) as status:
            try:
                st.write("① 读取表格：完成")
                st.write("② 数据体检")
                profile = build_profile(df, label)
                effective = dict(config)
                if not consent:
                    effective["api_key"] = ""
                st.write("③ 制定 EDA 计划")
                plan = llm.plan_eda(profile, **effective) if llm.is_ready(effective["api_key"]) else None
                plan_source = "大模型" if plan else "规则"
                notes = []
                if not plan and llm.is_ready(effective["api_key"]):
                    notes.append("大模型计划不可用或格式不合格，已切换规则计划。")
                plan = llm.complete_plan(plan or llm.fallback_plan(profile))
                st.write("④ 执行计算与绘图")
                pictures = []
                for item in plan["plots"]:
                    with PLOT_LOCK:
                        try:
                            count = 0
                            for title, fig in render_many(item["kind"], df, label, item["columns"]):
                                buffer = io.BytesIO()
                                fig.savefig(buffer, format="png", bbox_inches="tight")
                                plt.close(fig)
                                pictures.append({"kind": item["kind"], "title": title, "png": buffer.getvalue()})
                                count += 1
                            if not count:
                                notes.append(f"{item['kind']}：数据不适用，已跳过。")
                        except Exception:
                            plt.close("all")
                            notes.append(f"{item['kind']}：绘图失败，其余分析继续。")
                st.write("⑤ 生成解读")
                narrative = llm.narrate(profile, [p["title"] for p in pictures], **effective) if llm.is_ready(effective["api_key"]) else None
                narrative_source = "大模型" if narrative else "规则"
                if not narrative and llm.is_ready(effective["api_key"]):
                    notes.append("大模型解读暂不可用，已显示规则结论。")
                st.session_state.result = {"profile": profile, "plan": plan, "pictures": pictures,
                                           "narrative": narrative or llm.fallback_narrative(profile),
                                           "plan_source": plan_source, "narrative_source": narrative_source, "notes": notes}
                st.session_state.analysis_id = analysis_id
                st.session_state.messages = []
                status.update(label="分析完成", state="complete", expanded=False)
            except Exception:
                st.session_state.pop("result", None)
                status.update(label="分析未完成", state="error")
                st.error("分析失败，请检查表格字段和内容，必要时缩小数据范围后重试。")


# AI 辅助：持久化分析视图、报告下载与标签适配，避免每次追问重复调用分析。
result = st.session_state.get("result")
if result:
    profile = result["profile"]
    o, info = profile["overview"], profile["label_info"]
    metrics = st.columns(4)
    metrics[0].metric("样本数", o["n_rows"])
    metrics[1].metric("列数", o["n_cols"])
    metrics[2].metric("标签=1占比", f"{info['positive_rate']:.1%}" if "positive_rate" in info else "不适用")
    metrics[3].metric("不平衡比", f"{info['imbalance']}:1" if "imbalance" in info else "不适用")
    st.caption(f"计划来源：{result['plan_source']} · 解读来源：{result['narrative_source']} · 仅提供体检与处理建议，未修改原表格。")
    for note in result["notes"]:
        st.warning(note)
    tabs = st.tabs(["数据体检", "图表与计划", "文字解读"])
    with tabs[0]:
        st.subheader(f"发现的问题：{len(profile['findings'])} 条")
        st.dataframe(pd.DataFrame(profile["findings"]), width="stretch")
        with st.expander("字段概况"):
            st.dataframe(pd.DataFrame(profile["columns"]), width="stretch")
        st.caption("疑似伪缺失、ID、有序分级均为启发式提示，需要字段字典确认。")
    with tabs[1]:
        st.write(result["plan"]["reason"])
        st.caption("逐变量箱线图覆盖全部数值列（含数值标签和常量列），显示离群点；分类变量用频数图。基础EDA图自动补齐，多列时分页展示。")
        st.json(result["plan"], expanded=False)
        for picture in result["pictures"]:
            st.image(picture["png"], caption=picture["title"], width="stretch")
    with tabs[2]:
        st.markdown(result["narrative"])
        report = {k: v for k, v in result.items() if k != "pictures"}
        st.download_button("下载分析报告（JSON）", json.dumps(report, ensure_ascii=False, indent=2, default=str),
                           "analysis_report.json", "application/json")
    st.subheader("继续追问")
    for message in st.session_state.get("messages", []):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    question = st.chat_input("例如：哪几列共线最严重？", max_chars=1500)
    if question:
        history = st.session_state.get("messages", [])
        with st.chat_message("user"):
            st.markdown(question)
        effective = dict(config)
        if not consent:
            effective["api_key"] = ""
        with st.chat_message("assistant"):
            with st.spinner("正在回答…"):
                reply = llm.answer(question, profile_to_text(profile) + "\n当前解读：" + result["narrative"][:2500], history=history, **effective)
            st.markdown(reply)
        st.session_state.messages = (history + [{"role": "user", "content": question}, {"role": "assistant", "content": reply}])[-20:]
else:
    st.info("选择数据后点击“开始分析”。支持无标签表格；没有 API Key 也可以完成规则体检和绘图。")
