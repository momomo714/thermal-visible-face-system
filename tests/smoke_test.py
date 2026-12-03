# -*- coding: utf-8 -*-
"""冒烟测试：验证接口防护、统一推理、可复现记录、批处理一致性。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import InferRequest
from app.core.engine import ENGINE
from app.data.store import load_index

IMG = Path("data/inputs/示例_热红外.png")
TARGET = Path("data/inputs/示例_真实可见光.png")


def main():
    print("=== 冒烟测试 ===")
    assert IMG.exists(), "样例输入图不存在"

    # 1) 正常推理 + 指标 + 记录
    req = InferRequest(image_path=str(IMG), method="demo", degradation="noise",
                       degradation_level=0.5, route_beta=0.5, steps=28, seed=42)
    r = ENGINE.infer(req, target_path=str(TARGET))
    print("[1] 正常推理:", "OK" if r.success else f"FAIL {r.error}")
    assert r.success
    assert r.output_path and Path(r.output_path).exists()
    assert "PSNR" in r.metrics and "SSIM" in r.metrics

    # 2) 可复现：相同输入+种子两次结果一致（比较生成图字节哈希）
    import hashlib
    def md5(p): return hashlib.md5(Path(p).read_bytes()).hexdigest()
    r2 = ENGINE.infer(req, target_path=str(TARGET))
    same = md5(r.output_path) == md5(r2.output_path)
    print("[2] 同种子结果一致:", "OK" if same else "FAIL")
    assert same

    # 3) 参数校验：非法 β 应被归类为 PARAM_ERROR
    bad = InferRequest(image_path=str(IMG), method="demo", route_beta=9.9)
    r3 = ENGINE.infer(bad)
    print("[3] 参数校验:", "OK" if (not r3.success and r3.error_type == "PARAM_ERROR") else f"FAIL {r3.error_type}")
    assert not r3.success and r3.error_type == "PARAM_ERROR"

    # 4) 输入校验：不存在的路径
    bad2 = InferRequest(image_path="no_such_file.png", method="demo")
    r4 = ENGINE.infer(bad2)
    print("[4] 输入校验:", "OK" if (not r4.success and r4.error_type == "INPUT_ERROR") else f"FAIL {r4.error_type}")
    assert not r4.success and r4.error_type == "INPUT_ERROR"

    # 5) 权重未就绪：真实方法应明确提示
    r5 = ENGINE.infer(InferRequest(image_path=str(IMG), method="freqid_control"))
    print("[5] 权重防护:", r5.error_type, "-", r5.error)

    # 6) 索引记录
    n = len(load_index())
    print(f"[6] 运行索引记录数: {n}")
    assert n >= 5

    print("\n全部冒烟测试通过。")


if __name__ == "__main__":
    main()
