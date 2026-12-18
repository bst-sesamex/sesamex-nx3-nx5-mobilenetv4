# MobileNetV4 · `mobilenetv4-medium-cls-c1200`

Image classification · NX-5 (C1200) · BSTNNX `8.3.1-de1720ad` · model `mobilenetv4-medium-cls`

## Test environment

| Item | Value |
|---|---|
| Board | Aura · NX-5 (C1200) |
| System | BST OS `V2.1.1_20261210-224245_391612`, kernel `6.1.64-rt17` |
| Runtime | libbsnnrt `0.13.0`, bstnpu `0.2.3`, firmware `master-v8.0.0`, auto engine |
| Tool | `tools/bench/bsnn_bench` (native C++17 build) |
| Method | Random input, batch 1. One untimed warm-up. Each of three rounds averages N synchronous `bsnn_run` + `bsnn_wait` calls. Report the median of the round means. Exclude input copies, explicit memory synchronization, CPU preprocessing and postprocessing. |
| Round length | A separate probe selects 50, 20, 8 or 3 calls per round at thresholds of 15, 80 and 300 ms. |
| Stability | Separate back-to-back run for at least 5 seconds after timing. |
| Date | 2026-12-18 |

## Results

| Item | Value |
|---|---|
| Timing status | Completed |
| Latency (median) | **1.996 ms** (rounds: 1.996, 2.003, 1.991 ms, 50 inferences per round) |
| Equivalent rate | **500.99 FPS** |
| Probe latency | 2.002 ms |
| NPU memory | 14.2 MiB (weights 12.9 MiB, internal 1.1 MiB, I/O 0.1 MiB) |
| Stability | 2491 inferences in 5.00 s, 0 failures |
| Model UID | `0xa47e57af` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `input` | 1x3x224x224 | INT8 | DEFAULT | WHD |
| outputs | 1 tensor | | | |

## Package

Directory `model/c1200/mobilenetv4-medium-cls-c1200/`, compiled from [`conversion/configs/c1200/mobilenetv4-medium-cls-c1200/classify.yaml`](../../../conversion/configs/c1200/mobilenetv4-medium-cls-c1200/classify.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `mobilenetv4-medium-cls.ModelGraph.bin` | 352 | `2b6aee98ecc13f4a992cc4eed0bf543dfb32019c793316768f4b5e34aa486540` |
| `mobilenetv4-medium-cls.ModelGraph.bin.txt` | 6,007 | `a0802485d5aabd6f72596ba9f868e562150c6ac2d855bcb6b3ce5a12ffbc2632` |
| `mobilenetv4-medium-cls.meta` | 1,572 | `66cd64d54425a78f2191e5093d4be33cd7639bc5a613775031add5b06e23b0de` |
| `mobilenetv4-medium-cls.sdag.bin` | 30,976 | `fc2991d357fde5a3f10cbfd70257c88ab9c1adc93af5324bc03d027f38dd7aba` |
| `weights.bin` | 13,504,064 | `4beee45f113b66f962008248fdaa63d8e0e867abc78a502a09d95f2fd531bd15` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip c1200 mobilenetv4-medium-cls
sh tools/benchmark.sh mobilenetv4-medium-cls --chip c1200
```
