# -*- coding: utf-8 -*-
"""输入校验与参数校验。"""
from __future__ import annotations

from pathlib import Path

from PIL import Image

from app.config import METHOD_REGISTRY, Degradation
from app.core.errors import InputError, ParamError

MAX_IMAGE_BYTES = 20 * 1024 * 1024   # 20MB
MIN_SIDE, MAX_SIDE = 32, 4096


def validate_input_image(path: str) -> Image.Image:
    """校验输入图：存在、大小、可解码、尺寸与通道。"""
    p = Path(path)
    if not p.exists():
        raise InputError("输入文件不存在", str(path))
    if p.stat().st_size > MAX_IMAGE_BYTES:
        raise InputError("输入文件过大", f"{p.stat().st_size} > {MAX_IMAGE_BYTES}")
    try:
        img = Image.open(path)
        img.load()
    except Exception as e:
        raise InputError("图像解码失败", str(e))
    w, h = img.size
    if not (MIN_SIDE <= w <= MAX_SIDE and MIN_SIDE <= h <= MAX_SIDE):
        raise InputError("图像尺寸超出范围", f"尺寸 {w}x{h}，允许 {MIN_SIDE}~{MAX_SIDE}")
    # 统一转 RGB，通道合法性由此保证
    if img.mode not in ("RGB", "L", "I;16", "I", "F"):
        img = img.convert("RGB")
    return img.convert("RGB")


def validate_request(req) -> None:
    """校验推理参数的取值范围与合法性。"""
    method = getattr(req, "method", "")
    if method not in METHOD_REGISTRY:
        raise ParamError("未知的生成方法", f"{method}，可选 {list(METHOD_REGISTRY)}")
    try:
        deg = Degradation(req.degradation)
    except ValueError:
        raise ParamError("未知退化类型", f"{req.degradation}")
    if not (0.0 <= float(req.degradation_level) <= 1.0):
        raise ParamError("退化强度超出范围", "应在 0~1")
    if not (0.0 <= float(req.route_beta) <= 1.0):
        raise ParamError("路由强度 β 超出范围", "应在 0~1")
    if float(req.route_tau) <= 0:
        raise ParamError("路由温度 τ 必须为正", str(req.route_tau))
    if not (1 <= int(req.identity_tokens) <= 16):
        raise ParamError("身份 token 数 M 超出范围", "应在 1~16")
    if not (1 <= int(req.steps) <= 1000):
        raise ParamError("采样步数超出范围", "应在 1~1000")
    if float(req.guidance) < 0:
        raise ParamError("引导强度不能为负", str(req.guidance))
    if not isinstance(req.seed, int):
        raise ParamError("随机种子必须为整数", str(req.seed))
