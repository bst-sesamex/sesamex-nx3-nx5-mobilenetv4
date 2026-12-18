# MobileNetV4 · `mobilenetv4-small-cls-c1200`

Image classification · NX-5 (C1200) · BSTNNX `8.3.1-de1720ad` · model `mobilenetv4-small-cls`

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
| Latency (median) | **0.885 ms** (rounds: 0.878, 0.889, 0.885 ms, 50 inferences per round) |
| Equivalent rate | **1129.51 FPS** |
| Probe latency | 0.946 ms |
| NPU memory | 5.3 MiB (weights 4.7 MiB, internal 0.4 MiB, I/O 0.1 MiB) |
| Stability | 5519 inferences in 5.00 s, 0 failures |
| Model UID | `0x2b3d3761` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `input` | 1x3x224x224 | INT8 | DEFAULT | WHD |
| outputs | 1 tensor | | | |

## Package

Directory `model/c1200/mobilenetv4-small-cls-c1200/`, compiled from [`conversion/configs/c1200/mobilenetv4-small-cls-c1200/classify.yaml`](../../../conversion/configs/c1200/mobilenetv4-small-cls-c1200/classify.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `mobilenetv4-small-cls.ModelGraph.bin` | 224 | `c66510f6fe052f234172d4e26fa48d78bc6a5fab88ebb8fc1dbcec799db2d6fb` |
| `mobilenetv4-small-cls.ModelGraph.bin.txt` | 3,735 | `a64685a33a93f3fa0a0f2ba8203f3b9c59685557739e4eb78be829a27137427f` |
| `mobilenetv4-small-cls.meta` | 1,566 | `15f08db464e895202412a5e19dfde206f7212a283f6d489f28235f860908e370` |
| `mobilenetv4-small-cls.sdag.bin` | 19,456 | `e0d235aa8e35232d174a656271a27dedfdce562aa02817caaaffdf2863ddf749` |
| `weights.bin` | 4,947,008 | `39a3761e9f9b2be2d498c46b645eec5923f1e3c1bed9c178bccae58cf59df362` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip c1200 mobilenetv4-small-cls
sh tools/benchmark.sh mobilenetv4-small-cls --chip c1200
```
