# -*- coding: utf-8 -*-
"""数据层：固定目录、meta.json、runs.csv 索引、结果落盘。

每次运行：
    outputs/{run_id}/meta.json       —— 完整元数据（模型配置、权重/输入哈希、参数、种子、版本、耗时、显存）
    outputs/{run_id}/generated.png   —— 生成图
    outputs/{run_id}/input.png       —— 输入图副本
    outputs/{run_id}/degraded.png    —— 退化输入（如有）
    outputs/runs.csv                 —— 追加一行索引
"""
from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path
from typing import Dict, Optional

from app.config import OUTPUTS_DIR, RUNS_INDEX
from app.utils.repro import env_versions


INDEX_FIELDS = [
    "run_id", "method", "degradation", "degradation_level", "seed",
    "steps", "route_beta", "psnr", "ssim", "identity_sim",
    "elapsed_sec", "vram_peak_mb", "input_sha256", "created_at",
]


def run_dir(run_id: str) -> Path:
    d = OUTPUTS_DIR / run_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_run(result) -> Path:
    """把一次推理结果落盘并追加索引，返回运行目录。"""
    d = run_dir(result.run_id)

    # 备份输入图
    if result.input_path and Path(result.input_path).exists():
        shutil.copy2(result.input_path, d / "input.png")
    if getattr(result, "degraded_input_path", None) and Path(result.degraded_input_path).exists():
        shutil.copy2(result.degraded_input_path, d / "degraded.png")
    if result.output_path and Path(result.output_path).exists():
        shutil.copy2(result.output_path, d / "generated.png")

    meta = result.to_dict()
    meta["env"] = env_versions()
    meta["created_at"] = _now()
    (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # 追加索引行
    params = result.params or {}
    row = {
        "run_id": result.run_id,
        "method": result.method,
        "degradation": params.get("degradation", ""),
        "degradation_level": params.get("degradation_level", ""),
        "seed": params.get("seed", ""),
        "steps": params.get("steps", ""),
        "route_beta": params.get("route_beta", ""),
        "psnr": result.metrics.get("PSNR", ""),
        "ssim": result.metrics.get("SSIM", ""),
        "identity_sim": result.metrics.get("identity_sim", ""),
        "elapsed_sec": round(result.elapsed_sec, 3),
        "vram_peak_mb": round(result.vram_peak_mb, 1),
        "input_sha256": params.get("input_sha256", ""),
        "created_at": meta["created_at"],
    }
    _append_index(row)
    return d


def load_index():
    """读取运行索引，返回 list[dict]。"""
    if not RUNS_INDEX.exists():
        return []
    with open(RUNS_INDEX, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_meta(run_id: str) -> Optional[dict]:
    """读取某次运行的完整 meta.json，不存在或损坏时返回 None。"""
    if not _valid_run_id(run_id):
        return None
    p = OUTPUTS_DIR / run_id / "meta.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def delete_run(run_id: str) -> bool:
    """删除单条运行记录（运行目录 + 索引行），成功返回 True。"""
    if not _valid_run_id(run_id):
        return False
    d = OUTPUTS_DIR / run_id
    if d.exists():
        shutil.rmtree(d)
    rows = [r for r in load_index() if r.get("run_id") != run_id]
    _rewrite_index(rows)
    return True


def _rewrite_index(rows) -> None:
    with open(RUNS_INDEX, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=INDEX_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _valid_run_id(run_id: str) -> bool:
    """防止路径穿越：仅允许字母数字、下划线、短横线。"""
    import re
    return bool(run_id) and re.fullmatch(r"[A-Za-z0-9_\-]+", run_id) is not None


def _append_index(row: Dict) -> None:
    write_header = not RUNS_INDEX.exists() or RUNS_INDEX.stat().st_size == 0
    with open(RUNS_INDEX, "a", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=INDEX_FIELDS, extrasaction="ignore")
        if write_header:
            w.writeheader()
        w.writerow(row)


def _now() -> str:
    import datetime
    return datetime.datetime.now().isoformat(timespec="seconds")
