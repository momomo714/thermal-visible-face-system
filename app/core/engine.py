# -*- coding: utf-8 -*-
"""统一推理入口（核心层）。

所有生成方法均经此调用；前端与批处理共用，保证相同输入下结果一致。
流程对应报告图2：输入 -> ①校验 -> ②异常分类 -> ③资源保护 -> 推理执行 -> 输出。
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Optional

from PIL import Image

from app.config import METHOD_REGISTRY, InferRequest, InferResult, RESULTS_DIR
from app.core.adapters import get_adapter
from app.core.adapters.base import BaseAdapter
from app.core.adapters.metrics import compute_all
from app.core.errors import (
    AppError, ResourceError, classify_exception,
)
from app.core.validation import validate_input_image, validate_request
from app.utils.repro import new_run_id, set_seed, sha256_file


class InferenceEngine:
    """单例语义的统一推理引擎，缓存已加载适配器（单次加载，避免重复占显存）。"""

    def __init__(self):
        self._adapters: Dict[str, BaseAdapter] = {}

    def _get_loaded(self, method: str) -> BaseAdapter:
        if method not in self._adapters:
            adapter = get_adapter(method)
            adapter.load()
            self._adapters[method] = adapter
        return self._adapters[method]

    def vram_peak_mb(self) -> float:
        try:
            import torch
            if torch.cuda.is_available():
                return float(torch.cuda.max_memory_allocated() / 1024 ** 2)
        except Exception:
            pass
        return 0.0

    def infer(self, req: InferRequest, target_path: Optional[str] = None,
              persist: bool = True) -> InferResult:
        run_id = new_run_id()
        params = req.to_dict()
        params["input_sha256"] = sha256_file(req.image_path)
        result = InferResult(
            success=False, run_id=run_id, method=req.method,
            input_path=req.image_path, params=params,
        )
        try:
            # ① 校验
            validate_request(req)
            img = validate_input_image(req.image_path)
            # 设置随机种子（可复现）
            seed_status = set_seed(req.seed)
            params["seed_status"] = seed_status

            # ② 异常分类由 try/except 统一处理
            # ③ 资源保护：加载适配器（未就绪会抛 WEIGHT_NOT_READY）；记录显存
            adapter = self._get_loaded(req.method)
            adapter.health_check()
            if self.vram_peak_mb() > 0:
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.reset_peak_memory_stats()
                except Exception:
                    pass

            # 推理执行
            t0 = time.time()
            out = adapter.infer(img, req)
            result.elapsed_sec = time.time() - t0
            result.vram_peak_mb = self.vram_peak_mb()

            # 输出落盘（数据层固定目录）
            out_name = f"{run_id}_{req.method}.png"
            out_path = RESULTS_DIR / out_name
            out.save(out_path)
            result.output_path = str(out_path)

            # 退化输入留档（演示适配器提供）
            build_deg = getattr(adapter, "build_degraded", None)
            if build_deg:
                deg = build_deg(img, req)
                deg_path = RESULTS_DIR / f"{run_id}_degraded.png"
                deg.save(deg_path)
                result.degraded_input_path = str(deg_path)

            # 评测（若提供真实可见光对照）
            target = None
            if target_path and Path(target_path).exists():
                target = Image.open(target_path).convert("RGB")
            result.metrics = compute_all(out, target)
            result.success = True

        except Exception as e:
            err = classify_exception(e)
            result.error = err.message
            result.error_type = err.code
            result.success = False
        finally:
            # 数据层：无论成功失败都记录，便于追踪失败运行
            if persist:
                try:
                    from app.data.store import save_run
                    save_run(result)
                except Exception:
                    pass
        return result


# 全局单例：前端与批处理共享
ENGINE = InferenceEngine()
