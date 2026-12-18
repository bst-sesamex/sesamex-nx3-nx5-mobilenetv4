#!/usr/bin/env python3
"""Export MobileNet v1/v2/v3 (ImageNet-1k, 224x224) to static opset-17 ONNX.
v2 / v3-small / v3-large: torchvision (official weights from download.pytorch.org).
v1: timm `mobilenetv1_100.ra4_e3600_r224_in1k` weights (safetensors); the network is
re-declared here (timm 0.9 has no v1) and loaded with strict=True.
Usage: python3 export_mobilenet.py <weights_dir> <out_dir>
"""
import json, struct, sys
import numpy as np
import torch
import torch.nn as nn
import torchvision

wd, od = sys.argv[1:3]


def load_safetensors(p):
    f = open(p, "rb")
    n = struct.unpack("<Q", f.read(8))[0]
    h = json.loads(f.read(n))
    base = 8 + n
    out = {}
    dt = {"F32": np.float32, "I64": np.int64}
    for k, v in h.items():
        if k == "__metadata__":
            continue
        a, b = v["data_offsets"]
        f.seek(base + a)
        out[k] = torch.from_numpy(np.frombuffer(f.read(b - a), dtype=dt[v["dtype"]]).reshape(v["shape"]).copy())
    return out


class DS(nn.Module):
    def __init__(self, i, o, s):
        super().__init__()
        self.conv_dw = nn.Conv2d(i, i, 3, s, 1, groups=i, bias=False)
        self.bn1 = nn.BatchNorm2d(i)
        self.conv_pw = nn.Conv2d(i, o, 1, 1, 0, bias=False)
        self.bn2 = nn.BatchNorm2d(o)
        self.act = nn.ReLU6()

    def forward(self, x):
        return self.act(self.bn2(self.conv_pw(self.act(self.bn1(self.conv_dw(x))))))


class MobileNetV1(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_stem = nn.Conv2d(3, 32, 3, 2, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        cfg = [(32, 64, 1, 1), (64, 128, 2, 2), (128, 256, 2, 2), (256, 512, 6, 2), (512, 1024, 2, 2)]
        stages = []
        for i, o, n, s in cfg:
            blk = [DS(i, o, s)] + [DS(o, o, 1) for _ in range(n - 1)]
            stages.append(nn.Sequential(*blk))
        self.blocks = nn.Sequential(*stages)
        self.act = nn.ReLU6()
        self.classifier = nn.Linear(1024, 1000)

    def forward(self, x):
        x = self.act(self.bn1(self.conv_stem(x)))
        x = self.blocks(x)
        return self.classifier(x.mean((2, 3)))


def build(name):
    if name == "mobilenetv1":
        m = MobileNetV1()
        m.load_state_dict(load_safetensors(f"{wd}/v1.safetensors"), strict=True)
    else:
        tv, w = {"mobilenetv2": (torchvision.models.mobilenet_v2, "mobilenet_v2-b0353104.pth"),
                 "mobilenetv3_small": (torchvision.models.mobilenet_v3_small, "mobilenet_v3_small-047dcff4.pth"),
                 "mobilenetv3_large": (torchvision.models.mobilenet_v3_large, "mobilenet_v3_large-8738ca79.pth")}[name]
        m = tv()
        m.load_state_dict(torch.load(f"{wd}/{w}", map_location="cpu"))
    return m.eval()


for name in ["mobilenetv1", "mobilenetv2", "mobilenetv3_small", "mobilenetv3_large"]:
    m = build(name)
    x = torch.randn(1, 3, 224, 224)
    p = f"{od}/{name}.onnx"
    torch.onnx.export(m, x, p, opset_version=17, input_names=["input"], output_names=["output"], do_constant_folding=True)
    print(name, "exported", p)
