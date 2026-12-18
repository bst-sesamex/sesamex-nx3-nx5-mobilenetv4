#!/usr/bin/env python3
"""Exact rewrite: move the classifier Gemm bias into its weights through a constant feature channel.

timm BCE-trained heads (mobilenetv1 ra4, mobilenetv4) have large negative biases (about -10). On C1200 the
GEMM bias is int16 with scale = input_scale * weight_scale, so those biases saturate and the logits lose
their per-class offset. Here the last Conv before the head gets one extra output channel with zero
weights and bias K, which passes the element-wise activation (Relu / Clip(0,6)), GlobalAveragePool and
Flatten unchanged as the constant K. The Gemm gets one extra input column bias/K and zero bias.
    head(x) = W x + b = [W, b/K] [x; K]
usage: gemm_bias_fold.py in.onnx out.onnx [K=1.0]
"""
import sys
import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper as h, numpy_helper as nh

src, dst = sys.argv[1:3]
K = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
m = onnx.load(src); g = m.graph
init = {i.name: i for i in g.initializer}
arr = lambda n: nh.to_array(init[n])
prod = {o: n for n in g.node for o in n.output}


def setarr(n, a):
    init[n].CopyFrom(nh.from_array(a.astype(np.float32), n))


def attr(n, k, d=None):
    for a in n.attribute:
        if a.name == k:
            return h.get_attribute_value(a)
    return d


gemm = [n for n in g.node if n.op_type == "Gemm" and n.output[0] in {o.name for o in g.output}]
assert len(gemm) == 1, "expected one output Gemm"
gemm = gemm[0]
assert attr(gemm, "transB", 0) == 1 and len(gemm.input) == 3 and gemm.input[2] in init
t, chain = gemm.input[0], []
while prod[t].op_type in ("Flatten", "GlobalAveragePool", "Relu", "Clip", "Reshape"):
    n = prod[t]
    if n.op_type == "Clip":
        hi = float(arr(n.input[2])) if len(n.input) > 2 and n.input[2] else np.inf
        lo = float(arr(n.input[1])) if len(n.input) > 1 and n.input[1] else -np.inf
        assert lo <= K <= hi, "K outside the Clip range"
    if n.op_type == "Reshape":
        raise SystemExit("Reshape in head chain not supported")
    chain.append(n.op_type)
    t = n.input[0]
conv = prod[t]
assert conv.op_type == "Conv" and attr(conv, "group", 1) == 1 and len(conv.input) == 3 and conv.input[2] in init
for nm in (conv.input[1], conv.input[2], gemm.input[1], gemm.input[2]):
    assert sum(nm in n.input for n in g.node) == 1, f"shared initializer {nm}"
W, B = arr(conv.input[1]), arr(conv.input[2])
setarr(conv.input[1], np.concatenate([W, np.zeros((1,) + W.shape[1:], W.dtype)], 0))
setarr(conv.input[2], np.concatenate([B, [K]]).astype(np.float32))
GW, GB = arr(gemm.input[1]), arr(gemm.input[2])
setarr(gemm.input[1], np.concatenate([GW, (GB / K)[:, None]], 1))
setarr(gemm.input[2], np.zeros_like(GB))
del g.value_info[:]
onnx.checker.check_model(m)
m = onnx.shape_inference.infer_shapes(m)
onnx.save(m, dst)
shape = [d.dim_value for d in g.input[0].type.tensor_type.shape.dim]
x = np.random.RandomState(0).randn(*shape).astype(np.float32)
a = ort.InferenceSession(src, providers=["CPUExecutionProvider"]).run(None, {g.input[0].name: x})[0]
b = ort.InferenceSession(dst, providers=["CPUExecutionProvider"]).run(None, {g.input[0].name: x})[0]
print(dst, "head chain:", conv.name, chain, "bias range [%.2f, %.2f]" % (GB.min(), GB.max()),
      "max|diff| = %.3g" % np.abs(a - b).max())
