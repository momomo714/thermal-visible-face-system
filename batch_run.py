# -*- coding: utf-8 -*-
"""批处理层：复用核心层接口，保证批量实验与单次交互在相同输入/种子下结果一致。

用法示例（网格扫描退化类型 × 强度 × 路由强度 × 步数）：
    python batch_run.py --image data/inputs/x.png --grid
    python batch_run.py --image data/inputs/x.png --method demo --degradation noise --levels 0.3 0.6
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

from app.config import InferRequest
from app.core.engine import ENGINE
from app.data.store import load_index


def run_one(image: str, method: str, degradation: str, level: float,
            beta: float, steps: int, seed: int, target: str | None = None):
    req = InferRequest(
        image_path=image, method=method, degradation=degradation,
        degradation_level=level, route_beta=beta, steps=steps, seed=seed,
    )
    r = ENGINE.infer(req, target_path=target)
    flag = "OK " if r.success else "ERR"
    print(f"[{flag}] {r.run_id} {method} {degradation}={level} beta={beta} steps={steps} "
          f"t={r.elapsed_sec:.2f}s psnr={r.metrics.get('PSNR')} ssim={r.metrics.get('SSIM')}")
    if not r.success:
        print(f"        {r.error_type}: {r.error}")
    return r


def main():
    ap = argparse.ArgumentParser(description="批量实验（复用统一推理入口）")
    ap.add_argument("--image", required=True, help="输入热红外图路径")
    ap.add_argument("--target", default=None, help="可选：真实可见光对照图")
    ap.add_argument("--method", default="demo")
    ap.add_argument("--grid", action="store_true", help="运行退化×强度×路由×步数网格")
    ap.add_argument("--degradation", default="none")
    ap.add_argument("--levels", nargs="+", type=float, default=[0.3, 0.6])
    ap.add_argument("--betas", nargs="+", type=float, default=[0.3, 0.5, 0.7])
    ap.add_argument("--steps-list", nargs="+", type=int, default=[10, 28, 50])
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if not Path(args.image).exists():
        print("输入图不存在:", args.image)
        return

    if args.grid:
        degs = ["none", "lowres", "noise", "blur", "combined"]
        for deg, lvl, beta, steps in itertools.product(degs, [0.5], [0.3, 0.5, 0.7], [10, 28, 50]):
            run_one(args.image, args.method, deg, lvl if deg != "none" else 0.0,
                    beta, steps, args.seed, args.target)
    else:
        for lvl in args.levels:
            run_one(args.image, args.method, args.degradation, lvl,
                    args.betas[0], args.steps_list[0], args.seed, args.target)

    print(f"\n完成。索引共 {len(load_index())} 条记录。")


if __name__ == "__main__":
    main()
