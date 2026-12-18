#!/usr/bin/env python3
"""Fix batch to 1 and simplify with onnxsim (static 1x3xSxS), then check ONNX Runtime output is unchanged.
Usage: python3 make_static.py in.onnx out.onnx [size=224]
Requires: onnx, onnxsim, onnxruntime, numpy
"""
import collections
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnxsim import simplify

src, dst = sys.argv[1:3]
size = int(sys.argv[3]) if len(sys.argv) > 3 else 224
m = onnx.load(src)
for t in list(m.graph.input) + list(m.graph.output):
    t.type.tensor_type.shape.dim[0].dim_value = 1
m, ok = simplify(m, overwrite_input_shapes={"input": [1, 3, size, size]})
assert ok, "onnxsim failed"
onnx.checker.check_model(m)
onnx.save(m, dst)
x = np.random.randn(1, 3, size, size).astype(np.float32)
a = ort.InferenceSession(src, providers=["CPUExecutionProvider"]).run(None, {"input": x})[0]
b = ort.InferenceSession(dst, providers=["CPUExecutionProvider"]).run(None, {"input": x})[0]
print(dst, dict(collections.Counter(n.op_type for n in m.graph.node)), "max|diff| %.3g" % np.abs(a - b).max())
