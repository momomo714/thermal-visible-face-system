# -*- coding: utf-8 -*-
"""全局配置：目录路径、统一数据结构、方法注册表、参数定义。

遵循四层架构，"固定目录结构"由这里统一定义，数据层与批处理层共用。
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Optional

# ---------------------------------------------------------------------------
# 目录：以本项目根目录为基准，全部相对定位，便于整体迁移
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
INPUTS_DIR = DATA_DIR / "inputs"
RESULTS_DIR = DATA_DIR / "results"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
CONFIGS_DIR = PROJECT_ROOT / "configs"

for _d in (DATA_DIR, INPUTS_DIR, RESULTS_DIR, OUTPUTS_DIR, CONFIGS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

RUNS_INDEX = OUTPUTS_DIR / "runs.csv"          # 运行索引表
DEGRADATION_TYPES = ("none", "lowres", "noise", "blur", "combined")


# ---------------------------------------------------------------------------
# 统一数据结构：前端与批处理共用同一请求/结果结构，保证结论可比
# ---------------------------------------------------------------------------
class Degradation(str, Enum):
    NONE = "none"
    LOWRES = "lowres"
    NOISE = "noise"
    BLUR = "blur"
    COMBINED = "combined"


@dataclass
class InferRequest:
    """统一推理请求。"""
    image_path: str                       # 输入热红外图路径
    method: str = "demo"                  # 方法注册名
    degradation: str = "none"            # 退化类型
    degradation_level: float = 0.0       # 退化强度 0~1
    # FreqID-Control 相关推理参数
    route_beta: float = 0.5              # 路由混合系数 β
    route_tau: float = 1.0               # 路由温度 τ
    identity_tokens: int = 4             # 身份 token 数 M
    steps: int = 28                      # 采样步数
    guidance: float = 1.0                # 引导/条件强度
    seed: int = 42                       # 随机种子
    extras: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class InferResult:
    """统一推理结果。"""
    success: bool
    output_path: Optional[str] = None    # 生成图路径
    input_path: Optional[str] = None
    metrics: Dict[str, float] = field(default_factory=dict)
    elapsed_sec: float = 0.0
    vram_peak_mb: float = 0.0
    run_id: str = ""
    method: str = ""
    params: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    error_type: Optional[str] = None
    degraded_input_path: Optional[str] = None   # 退化后的输入（便于对照）

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# 方法注册表：新增方法只需在此注册适配器，无需改动页面与批处理逻辑
# ---------------------------------------------------------------------------
METHOD_REGISTRY: Dict[str, Dict[str, Any]] = {
    "demo": {
        "label": "演示适配器（无需权重，可运行）",
        "adapter": "app.core.adapters.demo_adapter:DemoAdapter",
        "description": "用退化模拟 + 伪彩色映射打通全流程，用于界面与流水线演示。",
        "needs_weight": False,
    },
    "freqid_control": {
        "label": "FreqID-Control（频率路由 LoRA-MoE）",
        "adapter": "app.core.adapters.freqid_adapter:FreqIDAdapter",
        "description": "冻结 FLUX 主干 + 频率路由 LoRA-MoE + 独立身份条件。需导师提供权重。",
        "needs_weight": True,
    },
    "t2v_ddpm": {
        "label": "T2V-DDPM（条件扩散基线）",
        "adapter": "app.core.adapters.t2v_adapter:T2VDDPMAdapter",
        "description": "本地仓库 T2V-DDPM，条件 DDPM 基线。需权重与 guided_diffusion 环境。",
        "needs_weight": True,
    },
}
