#!/usr/bin/env python3
"""Calibration .npy for MobileNet classification, identical to the on-board preprocessing
(runtime/python/pybsnn_demo.py PROFILES): resize shorter side, center crop, BGR->RGB,
(x/255 - mean)/std, NCHW float32.

| variant | crop | short side | resize | mean / std |
|---|---|---|---|---|
| mobilenetv1-cls | 224 | 256 | bicubic | 0.5 / 0.5 |
| mobilenetv2-cls, mobilenetv3-*-cls | 224 | 256 | bilinear | ImageNet |
| mobilenetv4-small-cls | 224 | 256 | bicubic | ImageNet |
| mobilenetv4-medium-cls | 224 | 236 | bicubic | ImageNet |
| mobilenetv4-large-cls | 384 | 404 | bicubic | ImageNet |

Usage: python3 export_calib_cls.py --variant mobilenetv2-cls --img-dir imagenette2-320/train \
           --out-dir calibration_npy/mobilenetv2-cls [--count 200]
"""
import argparse
import random
from pathlib import Path

import cv2
import numpy as np

IMNET = (np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32))
HALF = (np.full(3, 0.5, np.float32), np.full(3, 0.5, np.float32))
PROFILES = [
    ("mobilenetv1", (224, 256, cv2.INTER_CUBIC) + HALF),
    ("mobilenetv4-small", (224, 256, cv2.INTER_CUBIC) + IMNET),
    ("mobilenetv4-medium", (224, 236, cv2.INTER_CUBIC) + IMNET),
    ("mobilenetv4-large", (384, 404, cv2.INTER_CUBIC) + IMNET),
    ("", (224, 256, cv2.INTER_LINEAR) + IMNET),
]


def preprocess(img, variant):
    size, rs, interp, mean, std = next(p for k, p in PROFILES if k in variant)
    h, w = img.shape[:2]
    s = float(rs) / min(h, w)
    nw, nh = int(round(w * s)), int(round(h * s))
    img = cv2.resize(img, (nw, nh), interpolation=interp)
    x0, y0 = (nw - size) // 2, (nh - size) // 2
    img = img[y0:y0 + size, x0:x0 + size, ::-1].astype(np.float32) / 255.0
    return np.ascontiguousarray(((img - mean) / std).transpose(2, 0, 1)[None], np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--count", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261209)
    a = ap.parse_args()
    imgs = sorted(p for p in Path(a.img_dir).rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    random.Random(a.seed).shuffle(imgs)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*.npy"):
        f.unlink()
    for k, p in enumerate(imgs[:a.count]):
        np.save(out / f"{k:04d}.npy", preprocess(cv2.imread(str(p)), a.variant))
    print("saved", min(a.count, len(imgs)), out)


if __name__ == "__main__":
    main()
