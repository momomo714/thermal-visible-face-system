# -*- coding: utf-8 -*-
"""T2V-DDPM 适配器骨架（基线方法）。

依据本地仓库 项目相关资源/repos/T2V-DDPM：
  - 条件 DDPM，UNet + guided_diffusion；
  - 推理从高斯噪声出发按步去噪，采样步数直接影响质量与耗时；
  - 依赖 guided_diffusion、environment.yml 指定的 torch/CUDA 环境。

当前为工程骨架，权重与环境就绪后填入 load()/infer()。
"""
from __future__ import annotations

import os
from pathlib import Path

from PIL import Image

from app.core.adapters.base import BaseAdapter
from app.core.errors import WeightNotReadyError

WEIGHT_DIR = Path(os.environ.get("T2V_WEIGHTS", r"C:\models\t2v_ddpm"))
REQUIRED_FILES = ["model.pt"]


class T2VDDPMAdapter(BaseAdapter):
    name = "t2v_ddpm"
    needs_weight = True

    def is_ready(self) -> bool:
        return WEIGHT_DIR.exists() and all((WEIGHT_DIR / f).exists() for f in REQUIRED_FILES)

    def load(self):
        if not self.is_ready():
            raise WeightNotReadyError(
                "T2V-DDPM 权重未就绪",
                f"请将 model.pt 放到 {WEIGHT_DIR} 或设置 T2V_WEIGHTS；"
                "并确认 guided_diffusion 依赖与 CUDA 环境。",
            )
        # TODO: 加载 guided_diffusion UNet 与扩散调度，加载 checkpoint
        super().load()

    def infer(self, image: Image.Image, req) -> Image.Image:
        self.health_check()
        # TODO: 调用 scripts/T2V_test.py 的采样流程，steps 控制去噪步数
        raise WeightNotReadyError(
            "T2V-DDPM 推理尚未接入",
            "当前为工程骨架：请接入本地 T2V-DDPM 仓库的采样代码与权重。",
        )
