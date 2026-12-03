# -*- coding: utf-8 -*-
"""演示适配器：无需任何权重即可跑通"退化→(模拟)翻译→评测→记录"全流程。

它不是真实模型：用热红外灰度做伪彩色化 + 细节增强来模拟 T2V 生成，
目的是验证界面、接口、记录链与批处理一致性。真实方法请切换到
freqid_control / t2v_ddpm 并放置权重。
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageEnhance, ImageOps

from app.core.adapters.base import BaseAdapter
from app.core.adapters.degradation import apply_degradation


class DemoAdapter(BaseAdapter):
    name = "demo"
    needs_weight = False

    def load(self):
        self._loaded = True

    def infer(self, image: Image.Image, req) -> Image.Image:
        # 1) 按请求构造退化输入（演示：把退化视为模型要应对的输入）
        degraded = apply_degradation(image, req.degradation, req.degradation_level, seed=req.seed)

        # 2) 模拟"生成"：灰度 -> 类似可见光的伪彩色 + 路由/引导强度调制对比度
        gray = ImageOps.grayscale(degraded)
        arr = np.asarray(gray).astype(np.float64) / 255.0
        # 用路由强度 β 与引导 guidance 调制"细节恢复"程度（仅演示参数作用方向）
        strength = 0.4 + 0.6 * float(req.route_beta)
        arr = np.clip((arr - 0.5) * (0.8 + 0.6 * strength) + 0.5, 0, 1)
        steps_bonus = min(1.0, req.steps / 50.0)
        arr = np.clip(arr + steps_bonus * 0.03 * np.random.RandomState(req.seed).randn(*arr.shape), 0, 1)
        g = Image.fromarray((arr * 255).astype(np.uint8))

        # 伪彩色映射：暗部偏蓝紫，亮部偏暖，模拟可见光人脸观感
        color = np.zeros((*g.size[::-1], 3), dtype=np.uint8)
        ga = np.asarray(g).astype(np.float64) / 255.0
        color[..., 0] = np.clip(ga * 255 * 1.05, 0, 255)         # R
        color[..., 1] = np.clip((ga ** 1.3) * 235, 0, 255)       # G
        color[..., 2] = np.clip((0.15 + 0.85 * ga) * 210, 0, 255)  # B
        out = Image.fromarray(color)
        out = ImageEnhance.Sharpness(out).enhance(1.0 + float(req.guidance) * 0.3)
        return out.convert("RGB")

    # 退化图需要在结果里留档，这里暴露一个工具方法供引擎调用
    def build_degraded(self, image: Image.Image, req) -> Image.Image:
        return apply_degradation(image, req.degradation, req.degradation_level, seed=req.seed)
