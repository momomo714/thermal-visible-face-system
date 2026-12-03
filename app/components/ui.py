# -*- coding: utf-8 -*-
"""表现层公共组件：上传与校验、参数控件、结果并排展示、数据导出。

设计原则：干净整齐、直观表述、简约大气。
组件集中在 ui.py，供不同方法与退化类型的结果在同一界面并排查看，
减少因界面差异引入的人为判断偏差。
"""
from __future__ import annotations

from pathlib import Path

import streamlit as st
from PIL import Image

from app.config import METHOD_REGISTRY, Degradation


# ---------------------------------------------------------------------------
# 全局样式：自包含浅色配色，不依赖 Streamlit 主题变量，保证各版本一致。
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
  .block-container { padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1400px; }
  /* 顶部标题区 */
  .hero h1 { font-size: 23px; font-weight: 700; color: #16233a;
             margin: 0 0 6px; letter-spacing: -0.4px; }
  .hero p  { font-size: 13px; color: #5b6b82; margin: 0; line-height: 1.7; }
  /* 区块标题 */
  .sec { font-size: 15px; font-weight: 650; color: #1e293b;
         margin: 2px 0 14px; padding-left: 11px; border-left: 3px solid #3b82f6; }
  .hint { font-size: 12px; color: #94a3b8; line-height: 1.6; margin: 8px 0 0 0; }
  /* 指标卡片 */
  .mc { background: #f8fafc; border: 1px solid #eef2f7; border-radius: 12px;
        padding: 16px 10px; text-align: center; }
  .mc .lbl { font-size: 12px; color: #64748b; }
  .mc .val { font-size: 23px; font-weight: 700; color: #1e293b; margin-top: 6px;
             letter-spacing: -0.3px; }
  /* 状态徽章 */
  .badge { display: inline-block; font-size: 13px; font-weight: 600;
           padding: 3px 12px; border-radius: 999px; }
  .badge-ok   { background: #e7f7ee; color: #16803f; }
  .badge-warn { background: #fdf0e3; color: #b45309; }
  /* 空状态引导 */
  .empty {
    background: #fbfcfe; border: 1px dashed #d8e2ee; border-radius: 14px;
    padding: 46px 24px; text-align: center;
  }
  .empty .t { font-size: 17px; font-weight: 600; color: #334155; margin-bottom: 8px; }
  .empty .d { font-size: 13px; color: #7c8ba1; line-height: 1.9; }
  .empty .step { display:inline-block; font-size:12px; color:#3b6fd4; background:#eef4fe;
                 border-radius:8px; padding:4px 12px; margin:10px 4px 0 4px; }
  /* 细分隔 */
  .sep { height: 1px; background: #edf1f6; margin: 20px 0; }
  div[data-testid="stMetricValue"] { font-size: 22px; }
  [data-testid="stSidebar"] .stSlider { margin-bottom: 0.15rem; }
</style>
"""


def inject_css():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_hero():
    """顶部一句话说明，保持精简。"""
    st.markdown(
        """
        <div class="hero">
          <h1>热红外 → 可见光人脸生成与评测系统</h1>
          <p>上传热红外人脸，生成对应的可见光图像，并对生成质量与身份一致性进行量化评测。</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state():
    """未生成时的空状态引导，避免大面积留白。"""
    st.markdown(
        """
        <div class="empty">
          <div class="t">还没有生成结果</div>
          <div class="d">
            在上方上传热红外人脸（或使用示例图），点击「开始生成」即可看到结果。<br>
            评测指标在提供真实可见光对照图后自动计算。
          </div>
          <div>
            <span class="step">1 · 上传图片</span>
            <span class="step">2 · 配置参数</span>
            <span class="step">3 · 开始生成</span>
            <span class="step">4 · 查看对比与指标</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# 参数预设：一键切换典型实验配置
# ---------------------------------------------------------------------------
PRESETS = {
    "自定义": {},
    "干净输入 · 默认": dict(degradation="none", degradation_level=0.0, route_beta=0.5,
                            steps=28, guidance=1.0, seed=42),
    "低分辨率 · 中度": dict(degradation="lowres", degradation_level=0.6, route_beta=0.6,
                            steps=36, guidance=1.2, seed=42),
    "高斯噪声 · 重度": dict(degradation="noise", degradation_level=0.8, route_beta=0.7,
                            steps=50, guidance=1.5, seed=42),
    "组合退化 · 极端": dict(degradation="combined", degradation_level=0.9, route_beta=0.8,
                            steps=64, guidance=2.0, seed=42),
}


def apply_preset(preset_name: str) -> None:
    """把预设值写入 session_state 对应的控件 key。"""
    p = PRESETS.get(preset_name, {})
    key_map = {
        "degradation": "deg", "degradation_level": "level", "route_beta": "beta",
        "steps": "steps", "guidance": "guidance", "seed": "seed",
    }
    for src, dst in key_map.items():
        if src in p:
            st.session_state[dst] = p[src]


def render_params(container=None) -> dict:
    """参数控件，返回参数字典。可渲染到任意容器（左侧面板 / 侧边栏）。

    常用参数在上，进阶参数收纳到折叠区；所有控件 key 与容器无关，
    因此在同一页面只调用一次的前提下不会冲突。
    """
    ui = container if container is not None else st.sidebar
    ui.markdown("### 实验配置")

    preset = ui.selectbox("参数预设", list(PRESETS.keys()), key="preset",
                          help="选择典型配置后点「应用预设」")
    if ui.button("应用预设", use_container_width=True, key="apply_preset"):
        apply_preset(preset)
        st.session_state["preset_applied"] = preset
        st.rerun()   # 用新的 session_state 值重新渲染控件，使预设真正生效
    if st.session_state.get("preset_applied"):
        ui.caption(f"已应用：{st.session_state['preset_applied']}")

    ui.divider()
    ui.markdown("**① 生成方法**")
    method_labels = {k: v["label"] for k, v in METHOD_REGISTRY.items()}
    method = ui.selectbox("生成方法", list(method_labels.keys()),
                          format_func=lambda k: method_labels[k], key="method",
                          label_visibility="collapsed")
    ui.caption(METHOD_REGISTRY[method]["description"])

    ui.markdown("**② 退化条件**")
    deg = ui.selectbox("退化类型", [d.value for d in Degradation],
                       format_func=lambda x: {
                           "none": "无（干净输入）", "lowres": "低分辨率",
                           "noise": "高斯噪声", "blur": "高斯模糊",
                           "combined": "组合退化"}.get(x, x), key="deg")
    level = ui.slider("退化强度", 0.0, 1.0, 0.5, 0.05, key="level",
                      disabled=(deg == "none"))
    steps = ui.slider("采样步数", 1, 200, 28, 1, key="steps",
                      help="步数越多越精细，耗时近似线性增长")
    seed = ui.number_input("随机种子", 0, 999999, 42, 1, key="seed")

    # 进阶参数折叠收纳，保持面板简洁
    with ui.expander("进阶参数（FreqID-Control）", expanded=False):
        beta = ui.slider("路由强度 β", 0.0, 1.0, 0.5, 0.01, key="beta",
                         help="β 越大越偏高频专家，细节更强但可能放大噪声")
        tau = ui.slider("路由温度 τ", 0.1, 3.0, 1.0, 0.1, key="tau")
        m = ui.slider("身份 token 数 M", 1, 16, 4, 1, key="m")
        guidance = ui.slider("引导/条件强度", 0.0, 5.0, 1.0, 0.1, key="guidance")

    return dict(method=method, degradation=deg, degradation_level=float(level),
                route_beta=float(beta), route_tau=float(tau), identity_tokens=int(m),
                steps=int(steps), guidance=float(guidance), seed=int(seed))


def render_upload(key="uploader"):
    """图像上传与本地保存，返回路径或 None。示例图用 session_state 保持选中状态。"""
    from app.config import INPUTS_DIR
    st.markdown('<p class="sec">① 上传热红外人脸</p>', unsafe_allow_html=True)

    sample = INPUTS_DIR / "示例_热红外.png"
    if sample.exists() and st.button("使用示例图快速体验", key="use_example",
                                     use_container_width=True):
        st.session_state["input_source"] = "example"
        st.rerun()

    up = st.file_uploader("或上传本地图片", type=["png", "jpg", "jpeg", "bmp", "tif"],
                          key=key, help="支持 png/jpg/bmp/tif，≤20MB")
    if up is not None:
        st.session_state["input_source"] = "upload"
        save_path = INPUTS_DIR / up.name
        with open(save_path, "wb") as f:
            f.write(up.getbuffer())
        st.image(str(save_path), caption="输入预览", use_container_width=True)
        return str(save_path)

    if st.session_state.get("input_source") == "example" and sample.exists():
        st.image(str(sample), caption="示例热红外图", use_container_width=True)
        return str(sample)

    st.markdown('<p class="hint">上传图片，或点上方按钮用示例图体验完整流程。</p>',
                unsafe_allow_html=True)
    return None


def render_target() -> str | None:
    """可选的真实可见光对照上传；示例图用 session_state 保持选中状态。"""
    from app.config import INPUTS_DIR
    st.markdown('<p class="sec">② 真实可见光对照（可选）</p>', unsafe_allow_html=True)

    sample = INPUTS_DIR / "示例_真实可见光.png"
    if sample.exists() and st.button("使用示例对照图", key="use_target_example",
                                     use_container_width=True):
        st.session_state["target_source"] = "example"
        st.rerun()

    up = st.file_uploader("或上传真实可见光图", type=["png", "jpg", "jpeg", "tif"],
                          key="target")
    if up is not None:
        st.session_state["target_source"] = "upload"
        target_path = INPUTS_DIR / ("target_" + up.name)
        with open(target_path, "wb") as f:
            f.write(up.getbuffer())
        st.image(str(target_path), caption="真实对照图", use_container_width=True)
        return str(target_path)

    if st.session_state.get("target_source") == "example" and sample.exists():
        st.image(str(sample), caption="示例对照图", use_container_width=True)
        return str(sample)

    st.markdown('<p class="hint">提供对照图后可计算 PSNR / SSIM / 身份相似度。</p>',
                unsafe_allow_html=True)
    return None


def render_compare(input_img, result, degraded_img=None, target_img=None):
    """结果并排展示：输入 / 退化输入 / 生成结果 / 真实对照。"""
    st.markdown('<p class="sec">生成结果对比</p>', unsafe_allow_html=True)
    cols = st.columns(4)
    panels = [
        (cols[0], input_img, "热红外输入"),
        (cols[1], degraded_img, "退化后输入"),
        (cols[2], result.output_path, "生成可见光"),
        (cols[3], target_img, "真实可见光"),
    ]
    for col, img, caption in panels:
        with col:
            if isinstance(img, (str, Path)) and Path(img).exists():
                st.image(str(img), caption=caption, use_container_width=True)
            elif isinstance(img, Image.Image):
                st.image(img, caption=caption, use_container_width=True)
            else:
                st.info(f"无{caption}")
    st.markdown(
        '<p class="hint">退化后输入 = 对热红外图施加所选退化；生成可见光 = 当前方法与参数下的输出。</p>',
        unsafe_allow_html=True,
    )


def render_metrics(result):
    """指标展示（卡片化）。"""
    st.markdown('<p class="sec">评测指标</p>', unsafe_allow_html=True)
    if not result.metrics:
        st.info("未提供真实可见光对照，图像质量与身份指标未计算。")
        return
    m = result.metrics

    def card(label, value):
        txt = "—" if value is None else value
        st.markdown(
            f'<div class="mc"><div class="lbl">{label}</div>'
            f'<div class="val">{txt}</div></div>', unsafe_allow_html=True,
        )

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1: card("PSNR (dB)", m.get("PSNR"))
    with c2: card("SSIM", m.get("SSIM"))
    with c3: card("身份相似度", m.get("identity_sim"))
    with c4: card("LPIPS", m.get("LPIPS"))
    with c5: card("FID", m.get("FID"))
    st.markdown(
        '<p class="hint">口径：身份相似度为主指标（灰度直方图余弦，演示版）；'
        '热红外与可见光属跨模态，PSNR/SSIM 仅供参考；LPIPS/FID 需预训练网络，占位显示 —。</p>',
        unsafe_allow_html=True,
    )


def render_status(result):
    """底部状态区：耗时、显存、run_id、错误、元数据与结果图下载。"""
    st.markdown('<p class="sec">运行状态</p>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    ok = result.success
    badge = ('<span class="badge badge-ok">成功</span>' if ok
             else '<span class="badge badge-warn">失败</span>')
    with c1:
        st.markdown(f'<div class="mc"><div class="lbl">状态</div><div class="val">{badge}</div></div>',
                    unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="mc"><div class="lbl">耗时 (s)</div><div class="val">{round(result.elapsed_sec,2)}</div></div>',
                    unsafe_allow_html=True)
    with c3:
        vram = round(result.vram_peak_mb, 1) or "—"
        st.markdown(f'<div class="mc"><div class="lbl">显存峰值 (MB)</div><div class="val">{vram}</div></div>',
                    unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="mc"><div class="lbl">运行编号</div><div class="val" style="font-size:15px">{result.run_id[-8:]}</div></div>',
                    unsafe_allow_html=True)
    if not ok:
        st.error(f"[{result.error_type}] {result.error}")

    # 结果导出：生成图 + 元数据
    dl1, dl2, _ = st.columns([1, 1, 2])
    out_path = Path(result.output_path) if result.output_path else None
    if out_path and out_path.exists():
        with dl1:
            st.download_button("下载生成图", data=out_path.read_bytes(),
                               file_name=f"{result.run_id}.png", use_container_width=True)
    meta_path = Path("outputs") / result.run_id / "meta.json"
    if meta_path.exists():
        with dl2:
            st.download_button("下载元数据 meta.json", data=meta_path.read_bytes(),
                               file_name=f"{result.run_id}_meta.json", use_container_width=True)
        with st.expander("查看元数据详情"):
            st.code(meta_path.read_text(encoding="utf-8"), language="json")


# ---------------------------------------------------------------------------
# 历史记录（独立标签页）
# ---------------------------------------------------------------------------
HIST_COLS = [
    ("created_at", "时间"), ("run_id", "运行编号"), ("method", "方法"),
    ("degradation", "退化类型"), ("degradation_level", "强度"),
    ("steps", "步数"), ("identity_sim", "身份相似度"),
    ("psnr", "PSNR"), ("ssim", "SSIM"), ("elapsed_sec", "耗时(s)"),
]


DEGRADE_LABEL = {
    "none": "无", "lowres": "低分辨率", "noise": "高斯噪声",
    "blur": "高斯模糊", "combined": "组合退化",
}


def render_history(rows):
    """历史运行记录：统计概览 + 筛选 + 表格 + 选中回看 + 删除 + 导出。"""
    from app.config import OUTPUTS_DIR
    from app.data.store import load_meta, delete_run

    if not rows:
        st.info("暂无运行记录。在「生成工作台」生成一次后，记录会自动写入这里。")
        return

    total = len(rows)
    ok_cnt = sum(1 for r in rows if r.get("psnr") not in ("", None))
    methods = sorted({r.get("method", "") for r in rows if r.get("method")})
    s1, s2, s3 = st.columns(3)
    s1.metric("累计运行", total)
    s2.metric("成功出图（含指标）", ok_cnt)
    s3.metric("方法数", len(methods))

    st.markdown('<div class="sep"></div>', unsafe_allow_html=True)
    f1, f2 = st.columns([1, 3])
    with f1:
        method_filter = st.selectbox("按方法筛选", ["全部"] + methods, key="hist_method")
    with f2:
        st.markdown('<p class="hint" style="margin-top:8px">点击表格中某行的运行编号可选中回看。</p>',
                    unsafe_allow_html=True)

    # 倒序 + 按方法筛选
    filtered = rows[-20:][::-1]
    if method_filter != "全部":
        filtered = [r for r in filtered if r.get("method") == method_filter]

    view = []
    for r in filtered:
        row = {}
        for key, label in HIST_COLS:
            val = r.get(key, "")
            if key == "run_id":
                val = str(val)[-8:]
            elif key == "created_at":
                val = str(val)[:19].replace("T", " ")
            elif key == "degradation":
                val = DEGRADE_LABEL.get(str(val), val)
            elif isinstance(val, float):
                val = round(val, 4)
            row[label] = val
        view.append(row)
    st.dataframe(view, use_container_width=True, height=300, hide_index=True)

    # ---- 选中回看 ----
    if filtered:
        def _label(r):
            rid = str(r.get("run_id", ""))[-8:]
            t = str(r.get("created_at", ""))[:19].replace("T", " ")
            mdl = r.get("method", "")
            return f"{rid} · {mdl} · {t}"

        st.markdown('<div class="sep"></div>', unsafe_allow_html=True)
        st.markdown('<p class="sec">回看某次运行</p>', unsafe_allow_html=True)
        choices = {_label(r): r.get("run_id", "") for r in filtered}
        sel_label = st.selectbox("选择一条记录", ["— 不选择 —"] + list(choices.keys()),
                                 key="hist_select")
        if sel_label != "— 不选择 —":
            run_id = choices[sel_label]
            meta = load_meta(run_id)
            if meta is None:
                st.warning("该运行的详细数据（meta.json）缺失，可能已被清理。")
            else:
                _render_replay(run_id, meta, OUTPUTS_DIR, delete_run)

    # ---- 导出 ----
    st.markdown('<div class="sep"></div>', unsafe_allow_html=True)
    import csv, io
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
    w.writeheader()
    for r in rows:
        w.writerow(r)
    st.download_button("导出全部运行索引 runs.csv", data=buf.getvalue().encode("utf-8-sig"),
                       file_name="runs.csv")


def _render_replay(run_id, meta, outputs_dir, delete_run):
    """回看详情：三图对比 + 参数 + 指标 + 删除。"""
    import shutil
    d = outputs_dir / run_id

    # 三图对比
    g1, g2, g3 = st.columns(3)
    for col, name, cap in [(g1, "input.png", "热红外输入"),
                           (g2, "degraded.png", "退化后输入"),
                           (g3, "generated.png", "生成可见光")]:
        with col:
            p = d / name
            if p.exists():
                st.image(str(p), caption=cap, use_container_width=True)
            else:
                st.info(f"无{cap}")

    st.markdown('<div class="sep"></div>', unsafe_allow_html=True)
    # 参数 + 指标
    pcol, mcol = st.columns([3, 2])
    params = meta.get("params", {}) or {}
    with pcol:
        st.markdown("**当时参数**")
        show = {
            "方法": params.get("method", meta.get("method", "")),
            "退化类型": DEGRADE_LABEL.get(str(params.get("degradation", "")), params.get("degradation", "")),
            "退化强度": params.get("degradation_level", ""),
            "路由 β": params.get("route_beta", ""),
            "路由 τ": params.get("route_tau", ""),
            "身份 token M": params.get("identity_tokens", ""),
            "采样步数": params.get("steps", ""),
            "引导强度": params.get("guidance", ""),
            "随机种子": params.get("seed", ""),
        }
        st.dataframe([{"参数": k, "取值": str(v)} for k, v in show.items()],
                     use_container_width=True, height=260, hide_index=True)
    with mcol:
        st.markdown("**评测指标**")
        met = meta.get("metrics", {}) or {}
        mcols = st.columns(2)
        items = [("PSNR", met.get("PSNR")), ("SSIM", met.get("SSIM")),
                 ("身份相似度", met.get("identity_sim")), ("耗时(s)", meta.get("elapsed_sec"))]
        for i, (lbl, val) in enumerate(items):
            with mcols[i % 2]:
                txt = "—" if val in (None, "") else (round(val, 4) if isinstance(val, float) else val)
                st.markdown(
                    f'<div class="mc"><div class="lbl">{lbl}</div><div class="val">{txt}</div></div>',
                    unsafe_allow_html=True)

    # 删除（二次确认）
    st.markdown('<div class="sep"></div>', unsafe_allow_html=True)
    dc1, dc2 = st.columns([1, 3])
    with dc1:
        if st.button("删除这条记录", key=f"del_{run_id}", type="secondary"):
            st.session_state["confirm_del"] = run_id
    if st.session_state.get("confirm_del") == run_id:
        with dc2:
            st.warning(f"确认删除运行 {run_id[-8:]}？此操作会移除该次的图片与元数据，不可恢复。")
            c1, c2 = st.columns([1, 1])
            with c1:
                if st.button("确认删除", key=f"del_yes_{run_id}", type="primary"):
                    delete_run(run_id)
                    st.session_state.pop("confirm_del", None)
                    st.session_state.pop("hist_select", None)
                    st.success("已删除，列表已更新。")
                    st.rerun()
            with c2:
                if st.button("取消", key=f"del_no_{run_id}"):
                    st.session_state.pop("confirm_del", None)
                    st.rerun()
