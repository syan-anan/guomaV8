# -*- coding: utf-8 -*-
"""MianXu-style handwritten mixed-case specialist (external style branch)."""
import pathlib

import cv2
import numpy as np
import onnxruntime as ort

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "cnn" / "crnn63_mianxu.onnx"
CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
BLANK = len(CHARS)
H, W = 48, 160

_sess = None


def _session():
    global _sess
    if _sess is None:
        _sess = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
    return _sess


def _run(gray):
    img = cv2.resize(gray, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    logits = _session().run(None, {"input": img[None, None, :, :]})[0][0]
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


def style_match(gray):
    e = cv2.Canny(gray, 50, 150)
    lap = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    edge = float((e > 0).mean())
    return lap < 2500.0 and edge > 0.04 and float(gray.std()) < 55.0


def read(src):
    data = np.frombuffer(src, dtype=np.uint8) if isinstance(src, (bytes, bytearray)) else np.fromfile(str(src), dtype=np.uint8)
    g = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if g is None or not style_match(g):
        return "", 0.0
    return _run(g)
