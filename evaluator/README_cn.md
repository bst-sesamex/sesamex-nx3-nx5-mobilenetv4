[English](./README.md) | 简体中文

# MobileNetV4 评测说明

本文说明本仓库性能与精度数据的测试方法。

## 准备

- 板卡：NX-3000-D008-M 或 NX-5000-D016-M，已安装 libbsnnrt `0.13.0` 与 PyBSNN。
- `model/<芯片>/` 下的模型包已通过 `sh tools/verify.sh --chip <芯片>` 校验。

## NPU 推理基准

2026-12-18 · libbsnnrt 0.13.0 · 固件 master-v8.0.0 · 自动选核。

| 板卡 | 系统 | 内核 | bstnpu 驱动 |
|---|---|---|---|
| NX-3000-D008-M | 2.1.0_20261117-001338_371859 | 5.10.59+2.0.0-rt52 | 0.1.5 |
| NX-5000-D016-M | V2.1.1_20261210-224245_391612 | 6.1.64-rt17 | 0.2.3 |

每个模型包使用随机输入，batch 为 1。首次预热后，在板端用单调时钟仅测量 `bsnn_run` 和 `bsnn_wait`，不计输入复制、显式内存同步及 CPU 前后处理。每轮执行 N 次并计算平均时延，取 3 轮平均时延的中位数。折算 FPS 为 1000 除以时延（毫秒）。

先独立探测两次调用的平均时延。低于 15 ms、15 至不足 80 ms、80 至不足 300 ms、300 ms 及以上分别使用 50、20、8、3 次。单包折算速率由工具使用未舍入时延计算。多包使用各段报告中的毫秒值相加。稳定性测试另行连续运行至少 5 秒，按执行状态统计调用次数。数字链接指向逐包报告。本次测试不验证精度。

| 模型 | 包数 | NX-3000-D008-M (ms / FPS) | NX-5000-D016-M (ms / FPS) |
|---|---:|---:|---:|
| `mobilenetv4-small-cls` | 1 | 1.220 / 819.66 ([1](../benchmarks/a1000/mobilenetv4-small-cls-a1000/classify.md)) | 0.885 / 1129.51 ([1](../benchmarks/c1200/mobilenetv4-small-cls-c1200/classify.md)) |
| `mobilenetv4-medium-cls` | 1 | 2.777 / 360.05 ([1](../benchmarks/a1000/mobilenetv4-medium-cls-a1000/classify.md)) | 1.996 / 500.99 ([1](../benchmarks/c1200/mobilenetv4-medium-cls-c1200/classify.md)) |
| `mobilenetv4-large-cls` | 1 | 8.836 / 113.18 ([1](../benchmarks/a1000/mobilenetv4-large-cls-a1000/classify.md)) | 5.699 / 175.47 ([1](../benchmarks/c1200/mobilenetv4-large-cls-c1200/classify.md)) |

### 复测步骤

在目标板安装 g++（C++17）、libbsnnrt 和 libbsrpc 开发文件。从仓库根目录在 Bash 中执行，按板卡选择一个平台。

```bash
CHIP=c1200  # NX-5000-D016-M: c1200, NX-3000-D008-M: a1000
sh tools/bench/build.sh
sh tools/verify.sh --chip "$CHIP" mobilenetv4-small-cls
sh tools/benchmark.sh mobilenetv4-small-cls --chip "$CHIP"
```

## 精度

| 模型 | 评测集 | 指标 | FP32（ONNX Runtime） | NX-3000-D008-M (INT8) | NX-5000-D016-M (INT8) |
|-|-|-|-:|-:|-:|
| `mobilenetv4-small-cls` | Imagenette2-320 val (3925 images) | Top-1 / Top-5 (%) | 83.18 / 97.32 | - | 80.15 / 95.34 |
| `mobilenetv4-medium-cls` | Imagenette2-320 val (3925 images) | Top-1 / Top-5 (%) | 86.42 / 98.52 | - | 84.05 / 97.55 |
| `mobilenetv4-large-cls` | Imagenette2-320 val (3925 images) | Top-1 / Top-5 (%) | 88.08 / 99.46 | - | 89.58 / 99.44 |

本仓库未随附批量精度评测脚本。上述表格记录已有评测结果，测速工具仅测性能。
