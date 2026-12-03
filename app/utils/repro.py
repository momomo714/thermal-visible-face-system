# -*- coding: utf-8 -*-
"""可复现性工具：随机种子、SHA-256 文件摘要、依赖版本、运行标识。

对应报告"可复现记录链"三要素：
    1) 固定 random/numpy/torch 种子并记录确定性开关；
    2) 记录 Python/CUDA/PyTorch 版本、依赖锁文件、权重与输入 SHA-256；
    3) 为每次运行生成唯一标识。
"""
from __future__ import annotations

import hashlib
import importlib
import platform
import random
import sys
import time
import uuid
from typing import Dict, Optional


def new_run_id() -> str:
    """生成唯一运行标识：时间戳 + 短 UUID，按时间可排序。"""
    return time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]


def set_seed(seed: int, deterministic: bool = True) -> Dict[str, bool]:
    """统一设置随机种子，返回各库设置结果。"""
    status: Dict[str, bool] = {}
    random.seed(seed)
    status["random"] = True
    try:
        import numpy as np
        np.random.seed(seed % (2 ** 32))
        status["numpy"] = True
    except Exception:
        status["numpy"] = False
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            try:
                torch.use_deterministic_algorithms(True, warn_only=True)
            except Exception:
                pass
        status["torch"] = True
    except Exception:
        status["torch"] = False
    return status


def sha256_file(path: str) -> Optional[str]:
    """计算文件 SHA-256，文件不存在返回 None。"""
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()
    except Exception:
        return None


def env_versions() -> Dict[str, str]:
    """收集依赖版本信息。"""
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    for mod in ("numpy", "torch", "streamlit", "PIL", "cv2", "pandas"):
        try:
            m = importlib.import_module(mod)
            info[mod] = getattr(m, "__version__", "unknown")
        except Exception:
            info[mod] = "not_installed"
    if info.get("torch", "").startswith(("1", "2")) or info.get("torch") not in (None, "not_installed"):
        try:
            import torch
            info["cuda_available"] = str(torch.cuda.is_available())
            info["cuda_version"] = getattr(torch.version, "cuda", None) or "N/A"
            if torch.cuda.is_available():
                info["gpu_name"] = torch.cuda.get_device_name(0)
        except Exception:
            pass
    return info
