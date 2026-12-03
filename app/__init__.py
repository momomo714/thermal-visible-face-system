# -*- coding: utf-8 -*-
"""热红外到可见光人脸生成与评测系统 —— 应用包。

分层结构：
    表现层 app/main.py + app/components   （Streamlit 页面与组件）
    核心层 app/core                        （统一推理入口、校验、异常、资源保护）
    数据层 app/data                        （运行记录、哈希、CSV 索引、固定目录）
    工具层 app/utils                       （随机种子、哈希、依赖版本、指标）
"""
__version__ = "0.1.0"
