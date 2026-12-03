# 热红外到可见光人脸生成与评测系统

SRTP 项目前端与评测平台。按开题报告「表现层—核心层—数据层—批处理层」四层架构实现的 Python / Streamlit 系统：上传热红外人脸 → 配置退化与生成参数 → 生成可见光人脸 → 并排对比与指标评测 → 历史记录回看。

> 配套材料（论文清单、代码链接、文献笔记）见另一仓库：[thermal-visible-face-papers](https://github.com/momomo714/thermal-visible-face-papers)

## 快速开始

```bash
pip install -r requirements.txt
streamlit run app/main.py
```

浏览器打开终端显示的地址（默认 `http://localhost:8501`）。无需 GPU、无需模型权重即可跑通完整流程——默认使用内置 demo 适配器。

页面顶部两个标签页：**生成工作台**（上传/参数/生成/对比/指标/状态）与 **历史记录**（统计/筛选/回看/导出）。参数常驻左侧面板，切换标签不丢失。

## 四层架构

| 层 | 目录 | 职责 |
|---|---|---|
| 表现层 | `app/main.py`、`app/components/ui.py` | Streamlit 页面；上传、参数、并排对比、指标卡片、历史回看、CSV 导出 |
| 核心层 | `app/core/` | 统一推理入口 `engine.py`；校验 `validation.py`；异常分类 `errors.py`；适配器 `adapters/`；指标 `metrics.py`；退化构造 `degradation.py` |
| 数据层 | `app/data/store.py` | 固定目录、SHA-256、每次运行的 `meta.json`、`runs.csv` 索引、读取/删除（含路径穿越防护） |
| 批处理层 | `batch_run.py` | 复用同一推理入口做网格扫描，保证批量与单次结果一致 |

## 三种生成方法（适配器可插拔）

前端只调用统一接口 `infer(图, 参数) → 图`，新增方法 = 加一个适配器，界面零改动。

1. **`demo`（默认，无需权重）**：灰度化 → 对比度拉伸 → 伪彩色映射 → 锐化。CPU 毫秒级，**不是神经网络**，仅用于跑通界面、验证可复现记录链、指标计算和批处理一致性。
2. **`freqid_control`（论文主对象）**：`FreqIDAdapter` 为工程骨架。真实实现需 FLUX 12B 主干 + 频率路由 LoRA-MoE + 独立跨光谱身份条件；权重放 `C:\models\freqid_control` 或设环境变量 `FREQID_WEIGHTS`，所需文件名见 `freqid_adapter.py` 的 `REQUIRED_FILES`。
3. **`t2v_ddpm`（基线）**：`T2VDDPMAdapter` 骨架。接 T2V-DDPM 仓库的采样代码，权重放 `C:\models\t2v_ddpm`。

权重未就绪时返回 `WEIGHT_NOT_READY`，界面明确提示、不崩溃。**真实方法需导师提供权重；论文作者尚未公开官方权重。**

> ⚠️ 口径提醒：demo 生成结果**不能**写进论文的「方法效果对比」——它不是模型输出，指标无学术意义，只证明计算链路可用。答辩时应说明「这是系统流程演示，真实结果见云端训练部分」。

## 可复现记录

每次运行（成功或失败）落盘：

- `outputs/{run_id}/meta.json`：参数、种子、依赖版本、输入/权重 SHA-256、耗时、显存峰值；
- `outputs/{run_id}/input.png`、`degraded.png`、`generated.png`；
- `outputs/runs.csv`：索引一行，界面「历史记录」页可筛选、回看三图与当时参数、删除、导出。

`outputs/` 与 `data/results/` 为运行产物，已加入 `.gitignore`，不会提交到本仓库。

## 批处理

```bash
python batch_run.py --image data/inputs/示例_热红外.png --grid
```

## 测试

```bash
python tests/smoke_test.py     # 端到端冒烟（7 项）
python tests/test_suite.py     # 完整测试套件（35 项）
```

覆盖：退化构造、指标、推理引擎、参数/输入校验、权重防护、异常分类、同种子可复现、记录链、批处理一致性。结果见 `tests/测试记录.md`。

**指标口径**：`identity_sim` 为演示版（灰度直方图余弦），真实项目应替换 ArcFace 特征余弦；跨模态 PSNR/SSIM 只反映像素差异、无身份意义，仅供参考；LPIPS/FID/Rank-1 需预训练网络与识别协议，当前显示 `—`（占位，不伪造数值）。

## 环境

开发与验证环境：Python 3.11 / Streamlit 1.67 / Pillow / numpy。torch 为可选依赖，仅真实模型适配器需要；无 GPU 亦可运行 demo 与全部测试。
