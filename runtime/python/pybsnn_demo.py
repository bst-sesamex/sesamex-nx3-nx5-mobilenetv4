"""MobileNet classification demo with PyBSNN.

Usage (on board): python3 pybsnn_demo.py [model_dir] [image] [output.jpg]
Default model: ../../model/c1200/mobilenetv2-cls-c1200
Preprocess: resize shorter side, center crop, BGR->RGB, mean/std normalize, int8 quantize
with the input scale from the model .meta. Per-variant settings are in PROFILES (same as C++).
"""
import glob
import json
import os
import sys
import time

import cv2
import numpy as np
from pybsnn import BSNNLite

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
HALF = np.full(3, 0.5, dtype=np.float32)
# variant key -> (crop size, resize shorter side, interpolation, mean, std); first match wins
PROFILES = [
    ("mobilenetv1", (224, 256, cv2.INTER_CUBIC, HALF, HALF)),
    ("mobilenetv4-small", (224, 256, cv2.INTER_CUBIC, MEAN, STD)),
    ("mobilenetv4-medium", (224, 236, cv2.INTER_CUBIC, MEAN, STD)),
    ("mobilenetv4-large", (384, 404, cv2.INTER_CUBIC, MEAN, STD)),
    ("", (224, 256, cv2.INTER_LINEAR, MEAN, STD)),  # mobilenetv2 / mobilenetv3
]


def profile(name):
    return next(p for k, p in PROFILES if k in name)


def softmax(x):
    e = np.exp(x - np.max(x))
    return e / np.sum(e)


def read_input_scale(model_dir):
    meta = glob.glob(os.path.join(model_dir, "*.meta"))
    if not meta:
        raise FileNotFoundError(f"no .meta in {model_dir}")
    with open(meta[0], "r", encoding="utf-8") as f:
        info = json.load(f)
    t = info["in_tensors"]["tensor_0"]
    if t["dtype"] != "INT8" or t["dorder"] != "WHD":
        raise RuntimeError(f"unexpected input tensor: {t['dtype']} {t['dorder']}")
    return float(t["dequant_scale"][0])


def build_lut(scale, mean=MEAN, std=STD):
    """uint8 pixel -> int8 code per RGB channel, same rounding as C++ floor(x/s+0.5)."""
    v = np.arange(256, dtype=np.float32)[None, :] / 255.0
    x = (v - mean[:, None]) / std[:, None]
    q = np.clip(np.floor(x / scale + 0.5), -128, 127).astype(np.int8)
    return q.view(np.uint8)  # shape [3, 256]


class MobilenetClsDemo:
    def __init__(self, model_dir, labels_path=None):
        self.model = BSNNLite(model_dir)
        self.size, self.resize, self.interp, mean, std = profile(os.path.basename(os.path.normpath(model_dir)))
        self.lut = build_lut(read_input_scale(model_dir), mean, std)
        self.labels = []
        if labels_path and os.path.exists(labels_path):
            with open(labels_path, "r", encoding="utf-8") as f:
                self.labels = [line.strip() for line in f]

    def preprocess(self, img):
        h, w = img.shape[:2]
        scale = self.resize / float(min(h, w))
        nw, nh = int(round(w * scale)), int(round(h * scale))
        resized = cv2.resize(img, (nw, nh), interpolation=self.interp)
        x0, y0 = (nw - self.size) // 2, (nh - self.size) // 2
        crop = resized[y0:y0 + self.size, x0:x0 + self.size]
        rgb = crop[:, :, ::-1]
        planes = [self.lut[c][rgb[:, :, c]] for c in range(3)]  # planar WHD
        return np.ascontiguousarray(np.stack(planes, 0)).reshape(-1)

    def postprocess(self, outputs, topk=5):
        logits = np.asarray(outputs[0], dtype=np.float32).reshape(-1)[:1000]
        probs = softmax(logits)
        top_idx = np.argsort(-probs, kind="stable")[:topk]
        return [(int(i), self.labels[i] if i < len(self.labels) else f"class_{i}", float(probs[i]))
                for i in top_idx]

    def draw(self, img, results):
        vis = img.copy()
        for i, (_, name, prob) in enumerate(results[:3]):
            cv2.putText(vis, f"#{i + 1} {name} ({prob * 100:.1f}%)", (10, 26 + i * 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
        return vis

    def run(self, img_path, output_path):
        img = cv2.imread(img_path)
        if img is None:
            raise FileNotFoundError(f"Failed to read {img_path}")
        tensor = self.preprocess(img)
        self.model.inference([tensor])  # warm-up
        t0 = time.perf_counter()
        outputs = self.model.inference([tensor])
        infer_ms = (time.perf_counter() - t0) * 1000.0
        results = self.postprocess(outputs)
        cv2.imwrite(output_path, self.draw(img, results))
        for k, (idx, name, prob) in enumerate(results):
            print(f"top{k + 1}: class={idx} ({name}), prob={prob:.4f}")
        print(f"inference: {infer_ms:.2f} ms -> {output_path}")
        return results


def detect_chip():
    """自动检测板端芯片型号（a1000 或 c1200）。"""
    for path in ("/proc/device-tree/model", "/proc/device-tree/compatible", "/etc/os-release"):
        try:
            with open(path, "rb") as f:
                text = f.read().decode("utf-8", errors="ignore").lower()
            if "a1000" in text:
                return "a1000"
            if "c1200" in text:
                return "c1200"
        except OSError:
            pass
    return "c1200"


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    chip = detect_chip()
    model_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, f"../../model/{chip}/mobilenetv2-cls-{chip}")
    img_path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, "../../test_data/sample.jpg")
    out_path = sys.argv[3] if len(sys.argv) > 3 else os.path.join(here, "pybsnn_result.jpg")
    MobilenetClsDemo(model_dir, os.path.join(here, "../../test_data/imagenet_classes.txt")).run(img_path, out_path)
