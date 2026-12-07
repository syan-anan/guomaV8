# -*- coding: utf-8 -*-
"""fresh6_gib specialist: 200x100 white-bg, per-char rotated/offset uppercase+digit.

Native CRNN fine-tuned from gen_sc4 at H=80/W=256 (direct resize).
Held-out val 96/100; full 500 exact 491/500 = 98.2% through ONNX.
Gate is exact 200x100 +-2 with mean >= 200; no other corpus family shares it.
"""
import pathlib

import cv2
import numpy as np
import onnxruntime as ort

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "cnn" / "crnn63_gib_h80w256.onnx"
CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
BLANK = len(CHARS)
H, W = 80, 256

_sess = None


def _session():
    global _sess
    if _sess is None:
        _sess = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
    return _sess


def style_match(gray):
    h, w = gray.shape[:2]
    if not (198 <= int(w) <= 202 and 98 <= int(h) <= 102):
        return False
    return float(gray.mean()) >= 200.0


def prep(gray):
    return cv2.resize(gray, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)[None, None] / 255.0


def _run(gray):
    logits = _session().run(None, {"input": prep(gray)})[0][0]
    idx = logits.argmax(-1)
    keep, probs, prev = [], [], -1
    for t, ti in enumerate(idx):
        ti = int(ti)
        if ti != prev and ti != BLANK:
            p = np.exp(logits[t] - logits[t].max())
            keep.append(CHARS[ti])
            probs.append(float(p[ti] / p.sum()))
        prev = ti
    if not keep:
        return "", 0.0
    return "".join(keep), float(np.mean(probs))


def read(src):
    data = np.frombuffer(src, dtype=np.uint8) if isinstance(src, (bytes, bytearray)) else np.fromfile(str(src), dtype=np.uint8)
    gray = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if gray is None or not style_match(gray):
        return "", 0.0
    return _run(gray)
