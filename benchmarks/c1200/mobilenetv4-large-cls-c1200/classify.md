# MobileNetV4 · `mobilenetv4-large-cls-c1200`

Image classification · NX-5 (C1200) · BSTNNX `8.3.1-de1720ad` · model `mobilenetv4-large-cls`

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
| Latency (median) | **5.699 ms** (rounds: 5.706, 5.694, 5.699 ms, 50 inferences per round) |
| Equivalent rate | **175.47 FPS** |
| Probe latency | 5.753 ms |
| NPU memory | 48.2 MiB (weights 39.4 MiB, internal 8.3 MiB, I/O 0.4 MiB) |
| Stability | 868 inferences in 5.00 s, 0 failures |
| Model UID | `0x9863893a` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `input` | 1x3x384x384 | INT8 | DEFAULT | WHD |
| outputs | 1 tensor | | | |

## Package

Directory `model/c1200/mobilenetv4-large-cls-c1200/`, compiled from [`conversion/configs/c1200/mobilenetv4-large-cls-c1200/classify.yaml`](../../../conversion/configs/c1200/mobilenetv4-large-cls-c1200/classify.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `mobilenetv4-large-cls.ModelGraph.bin` | 432 | `c1037e33bd48b7e859c44ae1a980688cc94b204daceedb9b58ee2e9a2d39d3b5` |
| `mobilenetv4-large-cls.ModelGraph.bin.txt` | 7,427 | `21654e467ecab1601c200f25b3c9a2d4a01a56a48ea0d0eb5256abf866d1ee57` |
| `mobilenetv4-large-cls.meta` | 1,571 | `8ebf1374a537eb8da6f2c99d45a620b4919c2c752312b16c92c2d089cac9c5f2` |
| `mobilenetv4-large-cls.sdag.bin` | 39,680 | `7a20889035b1e53e7ad891833956274151d9cd43bc60f1716e74a9aa18d84516` |
| `weights.bin` | 41,316,096 | `695de7049a759939e9ded231c88761bb085e5568286e599d5b88179c11b86819` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip c1200 mobilenetv4-large-cls
sh tools/benchmark.sh mobilenetv4-large-cls --chip c1200
```
