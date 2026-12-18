# MobileNetV4 · `mobilenetv4-small-cls-a1000`

Image classification · NX-3 (A1000) · BSTNNX `8.3.1-de1720ad` · model `mobilenetv4-small-cls`

## Test environment

| Item | Value |
|---|---|
| Board | Kalos · NX-3 (A1000) |
| System | BST OS `2.1.0_20261117-001338_371859`, kernel `5.10.59+2.0.0-rt52` |
| Runtime | libbsnnrt `0.13.0`, bstnpu `0.1.5`, firmware `master-v8.0.0`, auto engine |
| Tool | `tools/bench/bsnn_bench` (native C++17 build) |
| Method | Random input, batch 1. One untimed warm-up. Each of three rounds averages N synchronous `bsnn_run` + `bsnn_wait` calls. Report the median of the round means. Exclude input copies, explicit memory synchronization, CPU preprocessing and postprocessing. |
| Round length | A separate probe selects 50, 20, 8 or 3 calls per round at thresholds of 15, 80 and 300 ms. |
| Stability | Separate back-to-back run for at least 5 seconds after timing. |
| Date | 2026-12-18 |

## Results

| Item | Value |
|---|---|
| Timing status | Completed |
| Latency (median) | **1.220 ms** (rounds: 1.223, 1.219, 1.220 ms, 50 inferences per round) |
| Equivalent rate | **819.66 FPS** |
| Probe latency | 1.226 ms |
| NPU memory | 5.2 MiB (weights 4.7 MiB, internal 0.4 MiB, I/O 0.1 MiB) |
| Stability | 3956 inferences in 5.00 s, 0 failures |
| Model UID | `0x300b9fb8` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `input` | 1x3x224x224 | INT8 | DEFAULT | WHD |
| outputs | 1 tensor | | | |

## Package

Directory `model/a1000/mobilenetv4-small-cls-a1000/`, compiled from [`conversion/configs/a1000/mobilenetv4-small-cls-a1000/classify.yaml`](../../../conversion/configs/a1000/mobilenetv4-small-cls-a1000/classify.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `mobilenetv4-small-cls.ModelGraph.bin` | 224 | `c66510f6fe052f234172d4e26fa48d78bc6a5fab88ebb8fc1dbcec799db2d6fb` |
| `mobilenetv4-small-cls.ModelGraph.bin.txt` | 3,735 | `a64685a33a93f3fa0a0f2ba8203f3b9c59685557739e4eb78be829a27137427f` |
| `mobilenetv4-small-cls.meta` | 1,559 | `d7006f175f4a80347698980770ece7105a20fac0474c66bd61f5384e246cc453` |
| `mobilenetv4-small-cls.sdag.bin` | 19,456 | `08a672657736cdf36b3b89092417c2f43fe4f0ca85a464237594d42331d727a6` |
| `weights.bin` | 4,946,816 | `c39fe7b7d0e15fbd936f84e67c7eabeda5842b2791fa71a2b9716a4e45d89695` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip a1000 mobilenetv4-small-cls
sh tools/benchmark.sh mobilenetv4-small-cls --chip a1000
```
