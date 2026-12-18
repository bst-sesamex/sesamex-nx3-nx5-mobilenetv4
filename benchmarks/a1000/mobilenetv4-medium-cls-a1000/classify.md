# MobileNetV4 · `mobilenetv4-medium-cls-a1000`

Image classification · NX-3 (A1000) · BSTNNX `8.3.1-de1720ad` · model `mobilenetv4-medium-cls`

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
| Latency (median) | **2.777 ms** (rounds: 2.779, 2.777, 2.776 ms, 50 inferences per round) |
| Equivalent rate | **360.05 FPS** |
| Probe latency | 2.780 ms |
| NPU memory | 14.1 MiB (weights 12.9 MiB, internal 1.0 MiB, I/O 0.1 MiB) |
| Stability | 1775 inferences in 5.00 s, 0 failures |
| Model UID | `0xa7b5e07a` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `input` | 1x3x224x224 | INT8 | DEFAULT | WHD |
| outputs | 1 tensor | | | |

## Package

Directory `model/a1000/mobilenetv4-medium-cls-a1000/`, compiled from [`conversion/configs/a1000/mobilenetv4-medium-cls-a1000/classify.yaml`](../../../conversion/configs/a1000/mobilenetv4-medium-cls-a1000/classify.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `mobilenetv4-medium-cls.ModelGraph.bin` | 352 | `2b6aee98ecc13f4a992cc4eed0bf543dfb32019c793316768f4b5e34aa486540` |
| `mobilenetv4-medium-cls.ModelGraph.bin.txt` | 6,007 | `a0802485d5aabd6f72596ba9f868e562150c6ac2d855bcb6b3ce5a12ffbc2632` |
| `mobilenetv4-medium-cls.meta` | 1,565 | `29a8981f411a904eecf6cd6c69a5c5e04b49a576b2cd10ca813348aec0e813e2` |
| `mobilenetv4-medium-cls.sdag.bin` | 30,976 | `45cb7f283ffffd0b1528ddb843fa70ca99a7482bcac4232ebc093be47f65c0ee` |
| `weights.bin` | 13,503,872 | `acf42396e3da8d28f71986cff9e1ac6824ff87d269b6daddc0a98f14d9f24a39` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip a1000 mobilenetv4-medium-cls
sh tools/benchmark.sh mobilenetv4-medium-cls --chip a1000
```
