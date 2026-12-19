[English](./README.md) | 简体中文

# MobileNetV4

适用平台为 **NX-3000-D008-M** 和 **NX-5000-D016-M**。

MobileNetV4 Conv 系列图像分类模型（`Small`、`Medium`、`Large`，ImageNet-1k 1000 类，timm 权重，含 bias 折叠与跨层均衡 CLE）。模型由 BSTNNX 8.3.1 为这两个平台编译。本仓库提供编译后的模型包、Python 与 C++ 示例、转换配置和测试报告。

## 概述

- **任务**：图像分类
- **论文 / 参考**：https://arxiv.org/abs/2404.10518
- **上游实现**：[huggingface/pytorch-image-models (timm)](https://github.com/huggingface/pytorch-image-models)
- **工具链**：BSTNNX 8.3.1 (`8.3.1-de1720ad`)
- **板端运行时**：libbsnnrt 0.13.0

训练代码不包含在本仓库中。

### 部署说明

- 输入：224x224（`small` / `medium`）或 384x384（`large`）RGB ImageNet 归一化张量，量化为 WHD INT8。
- 输出：1000 类 logits（C++ 运行时已自动兼容 NX-5000-D016-M INT16 与 NX-3000-D008-M INT8 输出张量）。

## 支持的模型

| 模型 | 任务 | 输入 | 段数 | NX-3000-D008-M (FPS) | NX-5000-D016-M (FPS) |
|-|-|-|-:|-:|-:|
| `mobilenetv4-small-cls` | 图像分类 | 1x3x224x224 | 1 | [819.66](benchmarks/a1000/mobilenetv4-small-cls-a1000/classify.md) | [1129.51](benchmarks/c1200/mobilenetv4-small-cls-c1200/classify.md) |
| `mobilenetv4-medium-cls` | 图像分类 | 1x3x224x224 | 1 | [360.05](benchmarks/a1000/mobilenetv4-medium-cls-a1000/classify.md) | [500.99](benchmarks/c1200/mobilenetv4-medium-cls-c1200/classify.md) |
| `mobilenetv4-large-cls` | 图像分类 | 1x3x384x384 | 1 | [113.18](benchmarks/a1000/mobilenetv4-large-cls-a1000/classify.md) | [175.47](benchmarks/c1200/mobilenetv4-large-cls-c1200/classify.md) |

每个模型包使用随机输入，batch 为 1。首次预热后，在板端用单调时钟仅测量 `bsnn_run` 和 `bsnn_wait`，不计输入复制、显式内存同步及 CPU 前后处理。每轮执行 N 次并计算平均时延，取 3 轮平均时延的中位数。折算 FPS 为 1000 除以时延（毫秒）。单包速率采用工具未舍入的时延换算，分段合计采用报告中各段的毫秒值。稳定性测试独立计数。 [测试方法](./evaluator/README_cn.md)

## 精度

| 模型 | 评测集 | 指标 | FP32（ONNX Runtime） | NX-3000-D008-M (INT8) | NX-5000-D016-M (INT8) |
|-|-|-|-:|-:|-:|
| `mobilenetv4-small-cls` | Imagenette2-320 val (3925 images) | Top-1 / Top-5 (%) | 83.18 / 97.32 | - | 80.15 / 95.34 |
| `mobilenetv4-medium-cls` | Imagenette2-320 val (3925 images) | Top-1 / Top-5 (%) | 86.42 / 98.52 | - | 84.05 / 97.55 |
| `mobilenetv4-large-cls` | Imagenette2-320 val (3925 images) | Top-1 / Top-5 (%) | 88.08 / 99.46 | - | 89.58 / 99.44 |

评测方法见 [evaluator/README_cn.md](./evaluator/README_cn.md)。

## 模型包

| 平台 | 模型 | 包目录（按执行顺序） | 大小 | 编译配置 | 测试报告 |
|-|-|-|-:|-|-|
| NX-3000-D008-M | `mobilenetv4-small-cls` | `mobilenetv4-small-cls-a1000` | 4.7 MiB | [1](conversion/configs/a1000/mobilenetv4-small-cls-a1000/classify.yaml) | [1](benchmarks/a1000/mobilenetv4-small-cls-a1000/classify.md) |
| NX-5000-D016-M | `mobilenetv4-small-cls` | `mobilenetv4-small-cls-c1200` | 4.7 MiB | [1](conversion/configs/c1200/mobilenetv4-small-cls-c1200/classify.yaml) | [1](benchmarks/c1200/mobilenetv4-small-cls-c1200/classify.md) |
| NX-3000-D008-M | `mobilenetv4-medium-cls` | `mobilenetv4-medium-cls-a1000` | 12.9 MiB | [1](conversion/configs/a1000/mobilenetv4-medium-cls-a1000/classify.yaml) | [1](benchmarks/a1000/mobilenetv4-medium-cls-a1000/classify.md) |
| NX-5000-D016-M | `mobilenetv4-medium-cls` | `mobilenetv4-medium-cls-c1200` | 12.9 MiB | [1](conversion/configs/c1200/mobilenetv4-medium-cls-c1200/classify.yaml) | [1](benchmarks/c1200/mobilenetv4-medium-cls-c1200/classify.md) |
| NX-3000-D008-M | `mobilenetv4-large-cls` | `mobilenetv4-large-cls-a1000` | 39.4 MiB | [1](conversion/configs/a1000/mobilenetv4-large-cls-a1000/classify.yaml) | [1](benchmarks/a1000/mobilenetv4-large-cls-a1000/classify.md) |
| NX-5000-D016-M | `mobilenetv4-large-cls` | `mobilenetv4-large-cls-c1200` | 39.4 MiB | [1](conversion/configs/c1200/mobilenetv4-large-cls-c1200/classify.yaml) | [1](benchmarks/c1200/mobilenetv4-large-cls-c1200/classify.md) |

模型包在本仓库 `model/<芯片>/<包目录>/` 下，克隆后可直接在板端使用。执行 `sh tools/verify.sh --chip <芯片> <模型>` 按 `manifest.yaml` 校验每个文件的 SHA256。

## 目录结构

```text
.
├── README.md / README_cn.md
├── LICENSE                                # MIT 许可
├── manifest.yaml                          # 模型索引与逐文件 SHA256
├── model/<chip>/<package>/                # 编译后的模型包
├── conversion/                            # 浮点资产与编译配置
├── benchmarks/<chip>/<package>/<task>.md  # 逐包测试报告
├── runtime/{common,cpp*,python}/          # Python 与 C++ 示例、公共头文件
├── evaluator/                             # 性能与精度评测说明
├── test_data/                             # 示例输入与参考输出
└── tools/                                 # zoo.py、校验 / 运行 / 测速脚本、bsnn_bench
```

## 快速开始

板端需要：libbsnnrt 0.13.0 与 PyBSNN，Python 3 及 numpy、opencv-python、PyYAML，C++ 示例需要 g++ / CMake。

在板端执行 `python3 -c "import pybsnn"` 检查依赖。若未安装，请从目标板系统镜像配套的 SDK 发布包获取匹配 Python ABI 和 libbsnnrt 的 wheel，复制到板端后执行以下命令。仓库不含 wheel。

```bash
read -r -p "PyBSNN wheel path: " PYBSNN_WHEEL
sh tools/install_pybsnn.sh "$PYBSNN_WHEEL"
```

在目标板从仓库根目录执行。C++ 示例需要 CMake、C++17 编译器及 OpenCV、libbsnnrt 和 libbsrpc 开发文件。构建目录与启动脚本使用相同的芯片后缀。NX-3000-D008-M 上设 `CHIP=a1000`，NX-5000-D016-M 上设 `CHIP=c1200`。

```bash
# 板端，在仓库根目录执行（在 NX-3000-D008-M 平台上使用 --chip a1000）
CHIP=c1200
python3 tools/zoo.py list
sh tools/verify.sh --chip "$CHIP" mobilenetv4-small-cls
sh tools/run.sh mobilenetv4-small-cls --chip "$CHIP"
sh tools/benchmark.sh mobilenetv4-small-cls --chip "$CHIP"

# Python 示例（PyBSNN）
(cd runtime/python && python3 pybsnn_demo.py)

# C++ 示例（板端原生编译）
cmake -S runtime/cpp -B "runtime/cpp/build-$CHIP" -DCMAKE_BUILD_TYPE=Release
cmake --build "runtime/cpp/build-$CHIP" -j2
(cd runtime/cpp && bash run_demo.sh "$CHIP" mobilenetv4-small-cls)
```

自行编译模型请参考 [conversion/README_cn.md](./conversion/README_cn.md)。

## 许可

本仓库中的代码与文档遵循 MIT 许可，见 [LICENSE](./LICENSE)。

模型衍生自以下第三方项目与数据集，使用和分发编译后的模型同样须遵守其对应许可：

| 组件 | 来源 | 许可 |
|-|-|-|
| Model code and weights | [huggingface/pytorch-image-models (timm)](https://github.com/huggingface/pytorch-image-models) | Apache-2.0 |
| Training data | [ImageNet-1k (non-commercial research use)](https://image-net.org/download) | Non-commercial research |
