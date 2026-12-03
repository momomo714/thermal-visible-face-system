# -*- coding: utf-8 -*-
"""评测指标：PSNR / SSIM / 身份相似度（余弦）/ LPIPS（可选）。

说明：真实项目的 FID/LPIPS/Rank-1 需要预训练网络（Inception/AlexNet/ArcFace）。
本模块提供可直接运行的 PSNR/SSIM/直方图身份相似度，并对需要外部权重的指标
给出明确占位与降级策略，避免伪造数值。
"""
from __future__ import annotations

import numpy as np
from PIL import Image


def _to_gray_array(img: Image.Image, size=(256, 256)) -> np.ndarray:
    return np.asarray(img.convert("L").resize(size), dtype=np.float64)


def psnr(a: Image.Image, b: Image.Image) -> float:
    x, y = _to_gray_array(a), _to_gray_array(b)
    mse = np.mean((x - y) ** 2)
    if mse < 1e-12:
        return float("inf")
    return float(10 * np.log10(255.0 ** 2 / mse))


def ssim(a: Image.Image, b: Image.Image, win: int = 7) -> float:
    """全局窗 SSIM 近似（简化实现，便于无 scipy 环境运行）。"""
    x, y = _to_gray_array(a), _to_gray_array(b)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mx, my = x.mean(), y.mean()
    vx, vy = x.var(), y.var()
    cov = ((x - mx) * (y - my)).mean()
    s = ((2 * mx * my + c1) * (2 * cov + c2)) / ((mx ** 2 + my ** 2 + c1) * (vx + vy + c2))
    return float(np.clip(s, -1, 1))


def identity_sim(a: Image.Image, b: Image.Image) -> float:
    """身份相似度（演示版）：灰度直方图余弦相似度。

    真实项目应替换为 IResNet-100 / ArcFace 特征余弦相似度。
    """
    x = _to_gray_array(a).ravel()
    y = _to_gray_array(b).ravel()
    hx, _ = np.histogram(x, bins=64, range=(0, 255))
    hy, _ = np.histogram(y, bins=64, range=(0, 255))
    denom = np.linalg.norm(hx) * np.linalg.norm(hy)
    if denom < 1e-12:
        return 0.0
    return float(hx @ hy / denom)


def compute_all(pred: Image.Image, target: Image.Image | None) -> dict:
    """计算可用指标；缺少真实可见光对照时不计算图像质量指标。"""
    out = {}
    if target is not None:
        out["PSNR"] = round(psnr(pred, target), 3)
        out["SSIM"] = round(ssim(pred, target), 4)
        out["identity_sim"] = round(identity_sim(pred, target), 4)
    out["LPIPS"] = None   # 需 torch + 预训练权重，占位
    out["FID"] = None     # 需 Inception 特征与统计，占位
    out["Rank-1"] = None  # 需 ArcFace + gallery/probe 协议，占位
    return out
