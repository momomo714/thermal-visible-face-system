# -*- coding: utf-8 -*-
"""退化条件构造：低分辨率、高斯噪声、高斯模糊及组合。

对应报告"以低分辨率、高斯噪声、高斯模糊及组合退化构造训练与适配条件"。
强度 level ∈ [0,1] 分三档映射，函数确定可复现（依赖调用前已 set_seed）。
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter


def apply_degradation(img: Image.Image, kind: str, level: float, seed: int = 0) -> Image.Image:
    """对 RGB 图施加退化，返回同尺寸 RGB 图。"""
    if kind == "none" or level <= 0:
        return img.copy()
    rng = np.random.RandomState(seed)
    w, h = img.size

    if kind == "lowres":
        # 下采样后再上采样：level 越大，保留分辨率越低
        scale = 1.0 - 0.85 * level
        small = img.resize((max(8, int(w * scale)), max(8, int(h * scale))), Image.BILINEAR)
        return small.resize((w, h), Image.BICUBIC)

    if kind == "noise":
        arr = np.asarray(img).astype(np.float64)
        sigma = 60.0 * level
        noise = rng.normal(0, sigma, arr.shape)
        return Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8))

    if kind == "blur":
        radius = 6.0 * level
        return img.filter(ImageFilter.GaussianBlur(radius=radius))

    if kind == "combined":
        # 组合：先降分辨率，再模糊，再叠噪声
        out = apply_degradation(img, "lowres", min(1.0, level * 1.0), seed)
        out = apply_degradation(out, "blur", level * 0.7, seed)
        out = apply_degradation(out, "noise", level * 0.6, seed)
        return out

    return img.copy()
