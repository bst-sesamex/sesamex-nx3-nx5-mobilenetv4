#!/usr/bin/env python3
"""Export timm MobileNetV4-Conv (ImageNet-1k) to static opset-17 ONNX (input `input`, output `output` logits).
Weights: timm safetensors (HF timm/<name>.<tag>, mirrored on ModelScope).
Usage: python3 export_mnv4.py <weights_dir> <out_dir>
"""
import sys
import torch
import timm
from safetensors.torch import load_file

wd, od = sys.argv[1:3]
MODELS = [("mobilenetv4_conv_small", "e2400_r224_in1k", 224),
          ("mobilenetv4_conv_medium", "e500_r224_in1k", 224),
          ("mobilenetv4_conv_large", "e600_r384_in1k", 384)]
for arch, tag, res in MODELS:
    m = timm.create_model(arch, pretrained=False, num_classes=1000)
    m.load_state_dict(load_file(f"{wd}/v4_{arch}.{tag}.safetensors"), strict=True)
    m.eval()
    x = torch.randn(1, 3, res, res)
    p = f"{od}/{arch.replace('_conv', '')}.onnx"
    torch.onnx.export(m, x, p, opset_version=17, input_names=["input"], output_names=["output"],
                      do_constant_folding=True, dynamo=False)
    print(arch, tag, res, "->", p)
