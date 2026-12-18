#!/usr/bin/env python3
"""Rewrite ONNX HardSwish(x) as Mul(x, HardSigmoid(x, alpha=1/6, beta=0.5)); mathematically identical.
BSTNNX 8.3.1 has no rounding scheme for the HardSwish op (Stage 250 error), while HardSigmoid + Mul are supported.
Usage: python3 hswish_rewrite.py in.onnx out.onnx
"""
import sys
import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper as h

src, dst = sys.argv[1:3]
m = onnx.load(src)
g = m.graph
new, cnt = [], 0
for n in g.node:
    if n.op_type == "HardSwish":
        t = n.output[0] + "_hsig"
        new.append(h.make_node("HardSigmoid", [n.input[0]], [t], name=n.name + "_hsig", alpha=1.0 / 6.0, beta=0.5))
        new.append(h.make_node("Mul", [n.input[0], t], [n.output[0]], name=n.name + "_mul"))
        cnt += 1
    else:
        new.append(n)
del g.node[:]
g.node.extend(new)
onnx.checker.check_model(m)
onnx.save(m, dst)
x = np.random.RandomState(0).randn(1, 3, 224, 224).astype(np.float32)
a = ort.InferenceSession(src, providers=["CPUExecutionProvider"]).run(None, {"input": x})[0]
b = ort.InferenceSession(dst, providers=["CPUExecutionProvider"]).run(None, {"input": x})[0]
print(f"{dst}: HardSwish rewritten {cnt}, max|diff| = {np.abs(a - b).max():.3g}")
