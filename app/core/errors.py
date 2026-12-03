# -*- coding: utf-8 -*-
"""异常分类：把运行中不可控的报错转化为可记录、可恢复的状态。"""
from __future__ import annotations


class AppError(Exception):
    """所有业务异常基类。"""
    code = "APP_ERROR"

    def __init__(self, message: str, detail: str = ""):
        super().__init__(message)
        self.message = message
        self.detail = detail

    def as_dict(self):
        return {"type": self.code, "message": self.message, "detail": self.detail}


class InputError(AppError):
    code = "INPUT_ERROR"          # 输入校验失败：尺寸/通道/数值范围/文件损坏


class ParamError(AppError):
    code = "PARAM_ERROR"          # 参数校验失败：取值范围与合法性


class WeightNotReadyError(AppError):
    code = "WEIGHT_NOT_READY"     # 权重或依赖未就绪


class ResourceError(AppError):
    code = "RESOURCE_ERROR"       # 资源保护：显存不足、超时


class ModelError(AppError):
    code = "MODEL_ERROR"          # 推理执行期错误


ERROR_CLASSES = (InputError, ParamError, WeightNotReadyError, ResourceError, ModelError)


def classify_exception(exc: Exception) -> AppError:
    """把任意异常归类到已知类型，未知异常归为 ModelError。"""
    if isinstance(exc, AppError):
        return exc
    msg = str(exc)
    low = msg.lower()
    if "cuda out of memory" in low or "out of memory" in low:
        return ResourceError("显存不足", msg)
    if any(k in low for k in ("file", "image", "decode", "path")):
        return InputError("输入文件无法读取", msg)
    return ModelError("推理执行失败", msg)
