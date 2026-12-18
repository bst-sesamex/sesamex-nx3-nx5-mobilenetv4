#!/usr/bin/env python3
"""Exact rewrite for mobilenetv1: ReduceMean(axes=[2,3], keepdims=0) -> GlobalAveragePool + Flatten.
usage: python3 reducemean_to_gap.py in.onnx out.onnx
"""
import onnx, sys, numpy as np, onnxruntime as ort
from onnx import helper as h
src, dst = sys.argv[1:3]
m = onnx.load(src); g = m.graph
for i, n in enumerate(g.node):
    if n.op_type == "ReduceMean":
        gp, fl = n.output[0] + "_gap", n.name + "_flat"
        a = h.make_node("GlobalAveragePool", [n.input[0]], [gp], name=n.name + "_gap")
        f = h.make_node("Flatten", [gp], [n.output[0]], name=fl, axis=1)
        g.node.remove(n); g.node.insert(i, f); g.node.insert(i, a)
        break
onnx.checker.check_model(m); onnx.save(m, dst)
x = np.random.randn(1, 3, 224, 224).astype(np.float32)
a = ort.InferenceSession(src, providers=["CPUExecutionProvider"]).run(None, {"input": x})[0]
b = ort.InferenceSession(dst, providers=["CPUExecutionProvider"]).run(None, {"input": x})[0]
print("maxdiff", abs(a - b).max(), [n.op_type for n in m.graph.node][-4:])
