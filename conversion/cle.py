#!/usr/bin/env python3
"""Exact cross-layer channel equalization for int8 per-tensor activations (C1200 MACA convs are int8 only).

A "cluster" is a set of tensors whose channel c can be divided by s_c while the network function stays
the same:
  - the output of a Conv, optionally through one Relu (positive-homogeneous), or
  - a residual stream: tensors linked by Add, all written by Convs without activation.
Every writer Conv gets W[c] /= s_c, b[c] /= s_c; every reader undoes it:
  - Conv group=1:              W[:, c] *= s_c
  - depthwise Conv (group=C):  W[c]    *= s_c   (no weight-range cost: weights are per-channel)
  - SE pattern: GlobalAveragePool -> Conv(group 1) and Mul(x, gate) -> Conv(group 1)
s_c comes from calibration activation ranges a_c (max over the cluster) and reader weight ranges w_c:
  depthwise-only readers: s_c = a_c / max(a); otherwise s_c = sqrt((a_c / max a) / (w_c / max w));
  s_c is clipped to [min_scale, 1/min_scale]. HardSwish / ReLU6 / Concat outputs are left untouched.
ONNX Runtime check at the end: output max|diff| vs the source model.

usage: cle.py in.onnx out.onnx calib_dir [passes=2] [min_scale=1/16]
"""
import glob, sys
import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper as h, numpy_helper as nh

src, dst, cal = sys.argv[1:4]
passes = int(sys.argv[4]) if len(sys.argv) > 4 else 2
SMIN = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0 / 16
m = onnx.load(src)
g = m.graph
X = [np.load(p) for p in sorted(glob.glob(cal + "/*.npy"))[:32]]
inits = {i.name for i in g.initializer}
outs = {o.name for o in g.output}
IN = g.input[0].name


def W(name):
    return nh.to_array(next(i for i in g.initializer if i.name == name))


def setW(name, a):
    i = next(i for i in g.initializer if i.name == name)
    i.CopyFrom(nh.from_array(a.astype(np.float32), name))


def attr(n, k, d=None):
    for a in n.attribute:
        if a.name == k:
            return h.get_attribute_value(a)
    return d


def consumers(t):
    return [n for n in g.node if t in n.input]


def producer(t):
    return next((n for n in g.node if t in n.output), None)


def is_conv(n):
    return n is not None and n.op_type == "Conv" and n.input[1] in inits and len(n.input) > 2 and n.input[2] in inits


def readers(tensors, C):
    acts = []
    for t in tensors:
        for c in consumers(t):
            if c.op_type == "Add" and len(tensors) > 1:
                continue
            if is_conv(c) and c.input[0] == t:
                gr = attr(c, "group", 1)
                if gr == 1:
                    acts.append(("g1", c))
                elif gr == C and W(c.input[1]).shape[1] == 1:
                    acts.append(("dw", c))
                else:
                    return None
            elif c.op_type == "GlobalAveragePool":
                nx = consumers(c.output[0])
                if len(nx) != 1 or not is_conv(nx[0]) or attr(nx[0], "group", 1) != 1:
                    return None
                acts.append(("g1", nx[0]))
            elif c.op_type == "Mul":
                gate = [i for i in c.input if i != t]
                nx = consumers(c.output[0])
                if len(gate) != 1 or gate[0] in inits or len(nx) != 1 or not is_conv(nx[0]) \
                        or attr(nx[0], "group", 1) != 1:
                    return None
                acts.append(("g1", nx[0]))
            else:
                return None
    return acts


def cluster(p):
    """-> (tensors, writers, readers) or None"""
    t = p.output[0]
    cs = consumers(t)
    if t in outs or not cs:
        return None
    C = W(p.input[1]).shape[0]
    if len(cs) == 1 and cs[0].op_type == "Relu":
        r = cs[0].output[0]
        if r in outs:
            return None
        acts = readers([r], C)
        return None if acts is None else ([r], [p], acts)
    ts, todo = {t}, [t]
    while todo:
        x = todo.pop()
        for c in consumers(x):
            if c.op_type == "Add":
                for y in list(c.input) + list(c.output):
                    if y not in ts:
                        ts.add(y); todo.append(y)
        q = producer(x)
        if q is not None and q.op_type == "Add":
            for y in q.input:
                if y not in ts:
                    ts.add(y); todo.append(y)
    if ts & outs or IN in ts or ts & inits:
        return None
    writers = []
    for x in ts:
        q = producer(x)
        if q.op_type == "Add":
            continue
        if not is_conv(q):
            return None
        writers.append(q)
    acts = readers(sorted(ts), C)
    return None if acts is None or not acts else (sorted(ts), writers, acts)


def ranges(tensors):
    mm = onnx.ModelProto(); mm.CopyFrom(m)
    have = {o.name for o in mm.graph.output}
    for t in tensors:
        if t not in have:
            mm.graph.output.append(onnx.ValueInfoProto(name=t))
    s = ort.InferenceSession(mm.SerializeToString(), providers=["CPUExecutionProvider"])
    r = {t: 0 for t in tensors}
    for x in X:
        for t, y in zip(tensors, s.run(tensors, {IN: x})):
            r[t] = np.maximum(r[t], np.abs(y).max(axis=tuple(i for i in range(y.ndim) if i != 1)))
    return r


ref = onnx.ModelProto(); ref.CopyFrom(m)
for it in range(passes):
    seen, plans = set(), []
    for p in g.node:
        if not is_conv(p):
            continue
        cl = cluster(p)
        if cl is None or frozenset(cl[0]) in seen:
            continue
        seen.add(frozenset(cl[0])); plans.append(cl)
    rg = ranges(sorted({t for ts, _, _ in plans for t in ts}))
    n_done = 0
    for ts, writers, acts in plans:
        a = np.max([rg[t] for t in ts], axis=0) + 1e-12
        if all(k == "dw" for k, _ in acts):
            s = a / a.max()
        else:
            w = np.zeros_like(a)
            for k, c in acts:
                cw = np.abs(W(c.input[1]))
                w = np.maximum(w, cw.max(axis=(1, 2, 3)) if k == "dw" else cw.max(axis=(0, 2, 3)))
            s = np.sqrt((a / a.max()) / (w / w.max() + 1e-12))
        s = np.clip(s, SMIN, 1.0 / SMIN)
        if np.abs(np.log(s)).max() < 1e-3:
            continue
        for p in writers:
            setW(p.input[1], W(p.input[1]) / s[:, None, None, None])
            setW(p.input[2], W(p.input[2]) / s)
        for k, c in {(k, c.name): (k, c) for k, c in acts}.values():
            setW(c.input[1], W(c.input[1]) * (s[:, None, None, None] if k == "dw" else s[None, :, None, None]))
        n_done += 1
    print(f"pass {it}: equalized {n_done} clusters ({sum(len(p[0]) > 1 for p in plans)} residual streams)")

onnx.checker.check_model(m)
onnx.save(m, dst)
s0 = ort.InferenceSession(ref.SerializeToString(), providers=["CPUExecutionProvider"])
s1 = ort.InferenceSession(dst, providers=["CPUExecutionProvider"])
d = max(np.abs(s0.run(None, {IN: x})[0] - s1.run(None, {IN: x})[0]).max() for x in X[:4])
print(dst, "max|diff| vs source = %.3g" % d)
