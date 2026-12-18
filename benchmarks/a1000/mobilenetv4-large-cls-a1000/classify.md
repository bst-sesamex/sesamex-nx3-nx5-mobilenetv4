# MobileNetV4 · `mobilenetv4-large-cls-a1000`

Image classification · NX-3 (A1000) · BSTNNX `8.3.1-de1720ad` · model `mobilenetv4-large-cls`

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
| Latency (median) | **8.836 ms** (rounds: 8.836, 8.834, 8.836 ms, 50 inferences per round) |
| Equivalent rate | **113.18 FPS** |
| Probe latency | 8.873 ms |
| NPU memory | 47.9 MiB (weights 39.4 MiB, internal 8.1 MiB, I/O 0.4 MiB) |
| Stability | 559 inferences in 5.00 s, 0 failures |
| Model UID | `0x9434c0aa` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `input` | 1x3x384x384 | INT8 | DEFAULT | WHD |
| outputs | 1 tensor | | | |

## Package

Directory `model/a1000/mobilenetv4-large-cls-a1000/`, compiled from [`conversion/configs/a1000/mobilenetv4-large-cls-a1000/classify.yaml`](../../../conversion/configs/a1000/mobilenetv4-large-cls-a1000/classify.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `mobilenetv4-large-cls.ModelGraph.bin` | 432 | `c1037e33bd48b7e859c44ae1a980688cc94b204daceedb9b58ee2e9a2d39d3b5` |
| `mobilenetv4-large-cls.ModelGraph.bin.txt` | 7,427 | `21654e467ecab1601c200f25b3c9a2d4a01a56a48ea0d0eb5256abf866d1ee57` |
| `mobilenetv4-large-cls.meta` | 1,564 | `406d0c8d44da2e8bb7e6e9382b100c4e05ec4fb6766900b645550a9e74b1b328` |
| `mobilenetv4-large-cls.sdag.bin` | 39,680 | `cc915dc2217ea0abab132f60fea08d24cf49c9bb94a0c1dd1b3de0e663bc6309` |
| `weights.bin` | 41,315,904 | `51412f514d62fa4223d7cb5900f880fbccdf9115969ad02cf601558853a723dd` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip a1000 mobilenetv4-large-cls
sh tools/benchmark.sh mobilenetv4-large-cls --chip a1000
```
