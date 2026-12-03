# -*- coding: utf-8 -*-
"""Streamlit 主页面（表现层）。

运行：  streamlit run app/main.py
布局：顶部简介 + 左侧常驻参数面板 + 右侧内容区
右侧内容区分两个标签页：
  - 生成工作台：上传 → 生成 → 对比 → 指标 → 状态
  - 历史记录：统计 + 筛选 + 表格 + 选中回看 + 删除 + 导出
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st
from PIL import Image

# 保证从任意工作目录启动都能 import app.*
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import METHOD_REGISTRY, InferRequest
from app.components.ui import (
    inject_css, render_hero, render_upload, render_target, render_params,
    render_compare, render_metrics, render_status, render_empty_state, render_history,
)
from app.core.engine import ENGINE
from app.data.store import load_index

st.set_page_config(page_title="热红外→可见光人脸生成与评测系统", page_icon="🔥", layout="wide")
inject_css()

# ---- 顶部简介 ----
render_hero()

# ---- 左：常驻参数面板  |  右：内容标签页 ----
param_col, content_col = st.columns([1, 3.2], gap="large")

with param_col:
    with st.container(border=True):
        params = render_params(param_col)
    method_info = METHOD_REGISTRY[params["method"]]
    if method_info["needs_weight"]:
        st.caption("该真实方法需要导师提供权重；未就绪时会明确提示，可先用 demo 体验流程。")

with content_col:
    tab_work, tab_history = st.tabs(["生成工作台", "历史记录"])

    with tab_work:
        # 上传区
        left, right = st.columns([1, 1], gap="large")
        with left:
            input_path = render_upload()
        with right:
            target_path = render_target()

        # 生成按钮 + 配置摘要
        st.markdown('<div class="sep"></div>', unsafe_allow_html=True)
        run_col, info_col = st.columns([1, 4], gap="large")
        with run_col:
            generate = st.button("开始生成", type="primary", disabled=(input_path is None),
                                 use_container_width=True)
        with info_col:
            st.markdown(
                '<p class="hint" style="margin-top:8px">当前配置：方法 <b>' + params["method"]
                + '</b> · 退化 <b>' + params["degradation"] + '</b> · 强度 <b>'
                + str(params["degradation_level"]) + '</b> · 步数 <b>' + str(params["steps"])
                + '</b> · 种子 <b>' + str(params["seed"]) + '</b></p>',
                unsafe_allow_html=True,
            )

        # 推理
        result = st.session_state.get("last_result")
        if generate and input_path:
            req = InferRequest(image_path=input_path, **params)
            with st.spinner("推理中…（首次加载模型可能较慢）"):
                result = ENGINE.infer(req, target_path=target_path)
            st.session_state["last_result"] = result

        # 结果 / 空状态
        st.markdown('<div class="sep"></div>', unsafe_allow_html=True)
        if result is not None:
            inp = Image.open(result.input_path).convert("RGB") if result.input_path and Path(result.input_path).exists() else None
            deg = None
            if result.degraded_input_path and Path(result.degraded_input_path).exists():
                deg = Image.open(result.degraded_input_path).convert("RGB")
            tgt = Image.open(target_path).convert("RGB") if target_path and Path(target_path).exists() else None
            render_compare(inp, result, deg, tgt)
            st.markdown('<div class="sep"></div>', unsafe_allow_html=True)
            render_metrics(result)
            st.markdown('<div class="sep"></div>', unsafe_allow_html=True)
            render_status(result)
        else:
            render_empty_state()

    with tab_history:
        render_history(load_index())
