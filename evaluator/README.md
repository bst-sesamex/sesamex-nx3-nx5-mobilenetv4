English | [简体中文](./README_cn.md)

# MobileNetV4 Evaluation

This document describes how the benchmark and accuracy figures in this repository are measured.

## Requirements

- Board: NX-3000-D008-M or NX-5000-D016-M with libbsnnrt `0.13.0` and PyBSNN.
- Model packages under `model/<chip>/` verified by `sh tools/verify.sh --chip <chip>`.

## NPU inference benchmark

2026-12-18 · libbsnnrt 0.13.0 · firmware master-v8.0.0 · automatic engine selection.

| Board | System | Kernel | bstnpu driver |
|---|---|---|---|
| NX-3000-D008-M | 2.1.0_20261117-001338_371859 | 5.10.59+2.0.0-rt52 | 0.1.5 |
| NX-5000-D016-M | V2.1.1_20261210-224245_391612 | 6.1.64-rt17 | 0.2.3 |

Each package runs with random inputs and batch size 1. After one warm-up, a monotonic clock on the board measures only `bsnn_run` and `bsnn_wait`. Input copies, explicit memory synchronization and CPU pre- and post-processing are excluded. Each of three rounds averages N calls. The reported latency is the median of the three round means. Equivalent FPS is 1000 divided by latency in milliseconds.

An independent two-call probe sets N to 50 below 15 ms, 20 from 15 to under 80 ms, 8 from 80 to under 300 ms, or 3 at 300 ms and above. Single-package rates use unrounded latency. Split estimates add the reported millisecond values. A separate stability test runs for at least five seconds and counts calls by completion status. Numbered links lead to the reports. Timing does not verify accuracy.

| Model | Packages | NX-3000-D008-M (ms / FPS) | NX-5000-D016-M (ms / FPS) |
|---|---:|---:|---:|
| `mobilenetv4-small-cls` | 1 | 1.220 / 819.66 ([1](../benchmarks/a1000/mobilenetv4-small-cls-a1000/classify.md)) | 0.885 / 1129.51 ([1](../benchmarks/c1200/mobilenetv4-small-cls-c1200/classify.md)) |
| `mobilenetv4-medium-cls` | 1 | 2.777 / 360.05 ([1](../benchmarks/a1000/mobilenetv4-medium-cls-a1000/classify.md)) | 1.996 / 500.99 ([1](../benchmarks/c1200/mobilenetv4-medium-cls-c1200/classify.md)) |
| `mobilenetv4-large-cls` | 1 | 8.836 / 113.18 ([1](../benchmarks/a1000/mobilenetv4-large-cls-a1000/classify.md)) | 5.699 / 175.47 ([1](../benchmarks/c1200/mobilenetv4-large-cls-c1200/classify.md)) |

### Reproduce on the board

Install g++ with C++17 support and the libbsnnrt and libbsrpc development files on the board. Start Bash at the repository root and select the target platform.

```bash
CHIP=c1200  # NX-5000-D016-M: c1200, NX-3000-D008-M: a1000
sh tools/bench/build.sh
sh tools/verify.sh --chip "$CHIP" mobilenetv4-small-cls
sh tools/benchmark.sh mobilenetv4-small-cls --chip "$CHIP"
```

## Accuracy

| Model | Dataset | Metric | FP32 (ONNX Runtime) | NX-3000-D008-M (INT8) | NX-5000-D016-M (INT8) |
|-|-|-|-:|-:|-:|
| `mobilenetv4-small-cls` | Imagenette2-320 val (3925 images) | Top-1 / Top-5 (%) | 83.18 / 97.32 | - | 80.15 / 95.34 |
| `mobilenetv4-medium-cls` | Imagenette2-320 val (3925 images) | Top-1 / Top-5 (%) | 86.42 / 98.52 | - | 84.05 / 97.55 |
| `mobilenetv4-large-cls` | Imagenette2-320 val (3925 images) | Top-1 / Top-5 (%) | 88.08 / 99.46 | - | 89.58 / 99.44 |

This repository does not include a batch accuracy script. The table records prior results. The benchmark measures performance only.
