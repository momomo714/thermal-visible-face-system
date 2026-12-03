# -*- coding: utf-8 -*-
"""适配器基类与工厂。

设计目标：不同生成方法在输入输出、可调参数、权重加载上存在差异，
通过统一接口吸收差异，新增方法只需完成一次适配。
"""
from __future__ import annotations

import importlib
from abc import ABC, abstractmethod

from PIL import Image

from app.config import METHOD_REGISTRY
from app.core.errors import WeightNotReadyError


class BaseAdapter(ABC):
    """所有生成方法的统一接口。"""

    name = "base"
    needs_weight = False

    def __init__(self, **kwargs):
        self._loaded = False

    def load(self) -> None:
        """加载模型/权重，默认空实现（轻量适配器可覆写）。"""
        self._loaded = True

    def is_ready(self) -> bool:
        """权重/依赖是否就绪。默认就绪；需权重的适配器应覆写。"""
        return True

    @abstractmethod
    def infer(self, image: Image.Image, req) -> Image.Image:
        """输入热红外 PIL 图，返回生成的可见光 PIL 图。"""
        raise NotImplementedError

    def health_check(self) -> None:
        """推理前健康检查：未就绪则抛出可分类异常。"""
        if not self.is_ready():
            raise WeightNotReadyError(
                f"{self.name} 权重或依赖未就绪",
                "请按 README 放置权重文件；当前可先用 demo 方法体验完整流程。",
            )
        if not self._loaded:
            self.load()


def get_adapter(method: str) -> BaseAdapter:
    """按注册表动态加载适配器实例（单次加载由引擎层负责缓存）。"""
    if method not in METHOD_REGISTRY:
        raise ValueError(f"未注册的方法: {method}")
    spec = METHOD_REGISTRY[method]["adapter"]
    module_path, cls_name = spec.split(":")
    module = importlib.import_module(module_path)
    cls = getattr(module, cls_name)
    return cls()
