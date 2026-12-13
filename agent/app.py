# -*- coding: utf-8 -*-
"""占位入口：本目录的正式实现正在重写，旧版本完整代码保留在仓库 legacy/ 目录。

之所以留这个文件，是为了让已部署的 Streamlit 应用在重写期间仍能正常响应，
避免访问者看到构建失败的报错页。新版本写好后直接覆盖本文件即可。
"""

import streamlit as st

st.set_page_config(page_title="数据准备与探索智能体", layout="wide")

st.title("数据准备与探索智能体")
st.caption("预处理 → EDA ｜ 由大模型决定分析路径")

st.info(
    "该应用正在重写，页面暂时不可用。\n\n"
    "旧版本的完整实现保留在仓库的 `legacy/` 目录，可在本地直接运行。"
)
