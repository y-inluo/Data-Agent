"""只用合成数据验收，不读取工作区中其他任务的数据。AI 辅助编写。"""
from __future__ import annotations

import argparse
import io
import json
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from core.profile import build_profile, detect_label, profile_to_text
from core.plots import PLOT_KINDS, FONT_PATH, render, render_many
from core import llm


# AI 辅助：独立构造已知统计性质的数据，验证结论来源及多种输入边界。
def synthetic_data():
    rng = np.random.default_rng(42)
    n = 120
    x = rng.normal(size=n)
    df = pd.DataFrame({"measurement": x, "related": x * 2 + rng.normal(0, 0.001, n),
                       "amount": rng.lognormal(0, 2, n), "near_constant": [0] * 118 + [1] * 2,
                       "grade": np.tile([0, 1, 2], 40), "group": np.tile(["A", "B", "C"], 40),
                       "target": np.tile([0, 0, 1], 40)})
    df.loc[:5, "amount"] = np.nan
    return df


def test_core():
    df = synthetic_data()
    original = df.copy(deep=True)
    label = detect_label(df)
    profile = build_profile(df, label)
    assert label == "target"
    assert profile["overview"]["total_missing"] == 6
    assert profile["label_info"]["counts"] == {"0": 80, "1": 40}
    assert profile["label_info"]["positive_rate"] == 0.3333
    assert profile["label_info"]["imbalance"] == 2
    assert any({p["a"], p["b"]} == {"measurement", "related"} for p in profile["corr_pairs"])
    assert any(f["kind"] == "near_constant" and f["columns"] == ["near_constant"] for f in profile["findings"])
    output = Path(__file__).resolve().parent / "_smoke"
    output.mkdir(exist_ok=True)
    df.to_csv(output / "synthetic.csv", index=False, encoding="utf-8-sig")
    for kind in PLOT_KINDS:
        result = render(kind, df, label)
        assert result is not None, kind
        _, fig = result
        fig.savefig(output / f"{kind}.png", bbox_inches="tight")
        plt.close(fig)
    pd.testing.assert_frame_equal(df, original)
    # 没有标签、没有数值、全缺失、常量、单行、无穷值、字符串标签。
    cases = [df.drop(columns="target"), pd.DataFrame({"text": ["one", "two"]}),
             pd.DataFrame({"a": [np.nan, np.nan], "b": [1, 1]}), pd.DataFrame({"a": [1]}),
             pd.DataFrame({"a": [np.inf, 1, 2], "b": [1, 2, 3]}),
             pd.DataFrame({"value": [1, 2, 3, 4], "label": ["cat", "dog", "cat", "dog"]})]
    for frame in cases:
        y = detect_label(frame)
        p = build_profile(frame, y)
        assert len(profile_to_text(p)) <= 6500
        for kind in PLOT_KINDS:
            result = render(kind, frame, y)
            if result:
                plt.close(result[1])
    try:
        build_profile(pd.DataFrame())
        raise AssertionError("空表应该被拒绝")
    except ValueError:
        pass
    print("synthetic shape:", df.shape)
    print("label:", label)
    print("overview:", profile["overview"])
    print("label_info:", profile["label_info"])
    print("findings:", len(profile["findings"]))
    print(f"plot kinds rendered: {len(PLOT_KINDS)}/{len(PLOT_KINDS)}")
    print("generic edge cases: 6 PASS; source unchanged PASS")
    return df, profile


def test_all_variable_plots():
    wide = pd.DataFrame({f"value_{i}": np.arange(20) + i for i in range(22)})
    wide["constant"] = 7
    wide["empty"] = np.nan
    wide["target"] = np.tile([0, 1], 10)
    wide["category"] = [f"name_{i}" for i in range(20)]
    original = wide.copy(deep=True)
    expected = set(wide.select_dtypes(include="number").columns)
    seen = []
    pages = list(render_many("box_all", wide, "target", columns=["value_0"]))
    assert len(pages) == 3
    for index, (title, fig) in enumerate(pages):
        fig.savefig(Path(__file__).resolve().parent / "_smoke" / f"box_page_{index + 1}.png", bbox_inches="tight")
        for ax in fig.axes:
            if ax.get_visible():
                seen.append(ax.get_title().split(" · ")[0])
        plt.close(fig)
    assert set(seen) == expected and len(seen) == len(expected)
    # 缺失和被聚合的高基数类别也计入频数，不能悄悄丢掉记录。
    for _, fig in render_many("category_dist", wide, "target"):
        for ax in fig.axes:
            if ax.get_visible():
                assert sum(bar.get_width() for bar in ax.patches) == len(wide)
        plt.close(fig)
    outlier_data = pd.DataFrame({"value": [0] * 19 + [1000]})
    _, fig = next(render_many("box_all", outlier_data))
    assert any(1000 in np.asarray(line.get_ydata()) for line in fig.axes[0].lines)
    plt.close(fig)
    pd.testing.assert_frame_equal(wide, original)
    completed = llm.complete_plan({"plots": [{"kind": "hist", "columns": []}], "reason": "模型只选了直方图"})
    assert {"box_all", "category_dist", "scatter"}.issubset({p["kind"] for p in completed["plots"]})
    assert len(llm.complete_plan(completed)["plots"]) == len(completed["plots"])
    print("all 25 numeric columns / 3 pages / label & constants / outliers / category totals / required plots: PASS")


def test_bundled_font():
    from matplotlib import ft2font
    from matplotlib.text import Text
    assert FONT_PATH.is_file()
    coverage = ft2font.FT2Font(str(FONT_PATH)).get_charmap()
    assert all(ord(c) in coverage for c in "特征关系散点图原始尺度有效样本数量分布缺失相关性最强离群变量")
    # 模拟默认字体没有中文的环境，验证每个图中的文字绑定到实际字体文件。
    with plt.rc_context({"font.family": "DejaVu Sans", "font.sans-serif": ["DejaVu Sans"]}):
        for kind in PLOT_KINDS:
            for _, fig in render_many(kind, synthetic_data(), "target"):
                for text in fig.findobj(match=Text):
                    if text.get_text():
                        assert Path(text.get_fontproperties().get_file()) == FONT_PATH
                with warnings.catch_warnings():
                    warnings.filterwarnings("error", message="Glyph .* missing from font")
                    image = io.BytesIO()
                    fig.savefig(image, format="png", bbox_inches="tight")
                    if kind == "scatter":
                        (Path(__file__).resolve().parent / "_smoke" / "font_scatter.png").write_bytes(image.getvalue())
                plt.close(fig)
    print("bundled CJK font / no-system-CJK simulation / all 9 plot kinds without missing glyphs: PASS")


# AI 辅助：模拟服务响应和断网，验证规划白名单及真实的 API 消息结构，不产生外部请求。
def test_llm(profile):
    bad = {"plots": [{"kind": "execute_python", "columns": ["unknown"]}, {"kind": []}]}
    assert llm.validate_plan(bad, profile) is None
    partial = {"plots": [{"kind": "hist", "columns": ["unknown", "measurement"]}, {"kind": "hist"}]}
    assert llm.validate_plan(partial, profile)["plots"] == [{"kind": "hist", "columns": ["measurement"]}]
    assert llm.plan_eda(profile, api_key="") is None
    assert "规则模式" in llm.answer("问题", "", api_key="")
    fake = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(partial)))])
    with patch("core.llm.OpenAI") as client:
        create = client.return_value.__enter__.return_value.chat.completions.create
        create.return_value = fake
        assert llm.plan_eda(profile, api_key="test-only") is not None
        request = create.call_args.kwargs
        assert request["response_format"] == {"type": "json_object"}
        assert request["messages"][0]["role"] == "system"
        create.return_value = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="合成数据解读"))])
        assert llm.narrate(profile, [], api_key="test-only") == "合成数据解读"
        assert llm.answer("哪些列相关", "摘要", api_key="test-only") == "合成数据解读"
        create.side_effect = RuntimeError("simulated unavailable")
        assert llm.plan_eda(profile, api_key="test-only") is None
        assert llm.narrate(profile, [], api_key="test-only") is None
        assert "暂不可用" in llm.answer("问题", "摘要", api_key="test-only")
    print("LLM plan validation / mocked requests / fallback: PASS")


# AI 辅助：Streamlit 官方 AppTest 验证页面与状态；模拟上传纯合成 CSV/Excel。
def test_ui(df):
    from streamlit.testing.v1 import AppTest
    path = str(Path(__file__).resolve().parent / "app.py")
    # 禁用真实 API：即使用户已在环境里配置密钥，也不发送测试内容。
    secrets = {"LLM_API_KEY": "", "LLM_BASE_URL": "https://example.invalid/", "LLM_MODEL": "test-only"}
    with patch("streamlit.file_uploader", return_value=None):
        at = AppTest.from_file(path, default_timeout=30)
        at.secrets.update(secrets)
        at.run()
        assert not at.exception
        at.button[0].click().run()
        assert not at.exception and any("没有数据" in w.value for w in at.warning)
    excel = io.BytesIO()
    df.to_excel(excel, index=False)
    for name, data in (("synthetic.csv", df.to_csv(index=False).encode("utf-8")), ("synthetic.xlsx", excel.getvalue()),
                       ("generic.csv", b"text,value\nA,1\nB,2\nC,3\n"),
                       ("encoded.csv", "分类,数值\n甲,1\n乙,2\n丙,3\n".encode("gb18030"))):
        upload = SimpleNamespace(name=name, getvalue=lambda d=data: d)
        with patch("streamlit.file_uploader", return_value=upload):
            at = AppTest.from_file(path, default_timeout=45)
            at.secrets.update(secrets)
            at.run()
            assert not at.exception
            at.button[0].click().run()
            assert not at.exception
            result = at.session_state["result"]
            assert result["plan_source"] == "规则"
            if name.startswith("synthetic"):
                assert len(result["pictures"]) == len(PLOT_KINDS)
                assert {"box_all", "category_dist", "scatter"}.issubset({p["kind"] for p in result["pictures"]})
                assert at.metric[0].value == "120"
            else:
                assert result["profile"]["overview"]["label"] is None
            at.chat_input[0].set_value("哪些列相关？").run()
            assert not at.exception
            assert "规则模式" in at.session_state["messages"][-1]["content"]
            if name == "synthetic.csv":
                at.selectbox[0].select(0).run()
                assert not at.exception and "result" not in at.session_state
    with patch("streamlit.file_uploader", return_value=SimpleNamespace(name="empty.csv", getvalue=lambda: b"a,b\n")):
        at = AppTest.from_file(path)
        at.secrets.update(secrets)
        at.run()
        assert not at.exception and len(at.error) > 0
    print("UI no input / UTF-8 & GB18030 CSV / XLSX / no label / rule chat / label change / empty upload: PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ui", action="store_true", help="同时运行页面交互测试")
    args = parser.parse_args()
    frame, profile = test_core()
    test_all_variable_plots()
    test_bundled_font()
    test_llm(profile)
    if args.ui:
        test_ui(frame)
    print("smoke PASS")
