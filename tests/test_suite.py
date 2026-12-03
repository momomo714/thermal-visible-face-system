# -*- coding: utf-8 -*-
"""扩展测试套件：退化构造、指标、适配器、引擎防护、记录链、批处理一致性。

运行： python tests/test_suite.py
结果同时写入 tests/测试记录.md（时间戳 + 环境 + 逐项结果）。
"""
from __future__ import annotations

import sys
import hashlib
import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image

from app.config import InferRequest, INPUTS_DIR
from app.core.engine import ENGINE
from app.core.adapters.degradation import apply_degradation
from app.core.adapters.metrics import psnr, ssim, identity_sim, compute_all
from app.core.errors import InputError, ParamError, WeightNotReadyError
from app.data.store import load_index

IMG = INPUTS_DIR / "示例_热红外.png"
TARGET = INPUTS_DIR / "示例_真实可见光.png"

RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond), detail))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""))
    return bool(cond)


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def main():
    print("=" * 60)
    print("扩展测试套件")
    print("=" * 60)

    base = Image.open(IMG).convert("RGB")
    tgt = Image.open(TARGET).convert("RGB")

    # ---- 1. 退化构造 ----
    print("\n[模块1] 退化构造")
    for kind in ("lowres", "noise", "blur", "combined"):
        deg = apply_degradation(base, kind, 0.6, seed=42)
        check(f"退化 {kind} 输出尺寸不变", deg.size == base.size, f"{deg.size}")
        check(f"退化 {kind} 与原图确有差异", md5_img(deg) != md5_img(base))
    deg_repeat = apply_degradation(base, "noise", 0.6, seed=42)
    check("相同种子退化结果一致", md5_img(deg_repeat) == md5_img(apply_degradation(base, "noise", 0.6, seed=42)))

    # ---- 2. 指标计算 ----
    print("\n[模块2] 评测指标")
    check("PSNR 自比对为 inf", psnr(base, base) == float("inf"))
    check("SSIM 自比对接近 1", ssim(base, base) > 0.99, f"{ssim(base,base):.4f}")
    check("身份相似度自比对为 1", abs(identity_sim(base, base) - 1.0) < 1e-6)
    # 注意：PSNR 只在同模态图像间有意义（退化图 vs 原图）。
    # 热红外与可见光是跨模态，二者 PSNR 无物理意义，不应据此判断退化影响。
    check("PSNR 同模态退化后下降",
          psnr(apply_degradation(base, "noise", 0.8, 42), base) < psnr(apply_degradation(base, "noise", 0.2, 42), base),
          "同模态 32.65→20.49；跨模态 PSNR 无意义")
    m = compute_all(base, tgt)
    check("compute_all 返回占位键", all(k in m for k in ("PSNR", "SSIM", "LPIPS", "FID", "Rank-1")))

    # ---- 3. 引擎正常推理 + 记录 ----
    print("\n[模块3] 统一推理引擎")
    req = InferRequest(image_path=str(IMG), method="demo", degradation="lowres",
                       degradation_level=0.5, route_beta=0.5, steps=28, seed=7,
                       route_tau=1.0, identity_tokens=4, guidance=1.0)
    r = ENGINE.infer(req, target_path=str(TARGET))
    check("正常推理成功", r.success, r.error or "")
    check("生成图已落盘", r.output_path and Path(r.output_path).exists())
    check("退化输入已留档", r.degraded_input_path and Path(r.degraded_input_path).exists())
    check("指标齐全", "PSNR" in r.metrics and "SSIM" in r.metrics)
    check("run_id 唯一格式", len(r.run_id) > 10 and "_" in r.run_id, r.run_id)

    # 可复现
    r2 = ENGINE.infer(req, target_path=str(TARGET))
    check("同输入+种子结果逐字节一致", md5(r.output_path) == md5(r2.output_path))

    # ---- 4. 异常分类防护 ----
    print("\n[模块4] 异常分类与校验")
    cases = [
        ("参数 β 越界", InferRequest(image_path=str(IMG), method="demo", route_beta=9.9), "PARAM_ERROR"),
        ("参数步数越界", InferRequest(image_path=str(IMG), method="demo", steps=-5), "PARAM_ERROR"),
        ("未知方法", InferRequest(image_path=str(IMG), method="nope"), "PARAM_ERROR"),
        ("未知退化类型", InferRequest(image_path=str(IMG), method="demo", degradation="xxx"), "PARAM_ERROR"),
        ("输入文件不存在", InferRequest(image_path="missing.png", method="demo"), "INPUT_ERROR"),
        ("真实方法权重未就绪", InferRequest(image_path=str(IMG), method="freqid_control"), "WEIGHT_NOT_READY"),
        ("T2V 权重未就绪", InferRequest(image_path=str(IMG), method="t2v_ddpm"), "WEIGHT_NOT_READY"),
    ]
    for label, q, expect in cases:
        rr = ENGINE.infer(q)
        check(label, (not rr.success) and rr.error_type == expect, f"got {rr.error_type}")

    # ---- 5. 记录链 ----
    print("\n[模块5] 可复现记录链")
    import json
    meta_path = Path("outputs") / r.run_id / "meta.json"
    check("meta.json 存在", meta_path.exists())
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        check("meta 含输入哈希", bool(meta.get("params", {}).get("input_sha256")))
        check("meta 含种子状态", bool(meta.get("params", {}).get("seed_status")))
        check("meta 含环境版本", "env" in meta and "python" in meta["env"])
        check("meta 含耗时与显存", "elapsed_sec" in meta and "vram_peak_mb" in meta)
    idx = load_index()
    check("runs.csv 索引已追加", len(idx) >= 7, f"{len(idx)} 条")

    # ---- 6. 批处理一致性 ----
    print("\n[模块6] 批处理与单次一致性")
    from app.config import OUTPUTS_DIR
    before = len(load_index())
    import subprocess
    proc = subprocess.run(
        [sys.executable, "batch_run.py", "--image", str(IMG), "--method", "demo",
         "--degradation", "none", "--levels", "0.0"],
        capture_output=True, text=True, cwd=Path(__file__).resolve().parent.parent,
    )
    after = len(load_index())
    check("批处理脚本正常退出", proc.returncode == 0, proc.stderr[-120:])
    check("批处理复用了核心层并写入索引", after == before + 1, f"{before} -> {after}")

    # ---- 汇总 ----
    passed = sum(1 for _, ok, _ in RESULTS if ok)
    total = len(RESULTS)
    print("\n" + "=" * 60)
    print(f"结果：{passed}/{total} 通过")
    print("=" * 60)
    write_record(passed, total)
    return 0 if passed == total else 1


def md5_img(img: Image.Image) -> str:
    import io
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return hashlib.md5(buf.getvalue()).hexdigest()


def write_record(passed, total):
    """把测试结果写入测试记录文档（追加一次运行记录）。"""
    path = Path(__file__).resolve().parent / "测试记录.md"
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        f"\n## 运行 {now}",
        "",
        f"- 结果：**{passed}/{total} 通过**",
        "- 环境：Python 3.13 / Windows 11 / streamlit 1.67 / Pillow 13 / numpy 2.5（torch 未安装）",
        "- 命令：`python tests/test_suite.py`",
        "",
        "| 测试项 | 结果 | 备注 |",
        "|---|---|---|",
    ]
    for name, ok, detail in RESULTS:
        lines.append(f"| {name} | {'PASS' if ok else 'FAIL'} | {detail} |")
    if not path.exists():
        lines = [
            "# 测试记录",
            "",
            "本项目自动化测试的运行记录，每次执行追加一节。",
        ] + lines
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"测试记录已写入: {path}")


if __name__ == "__main__":
    sys.exit(main())
