# -*- coding: utf-8 -*-
"""fresh6_sloth specialist: 200x50, noise-dotted thin LOW-CONTRAST digit strokes."""
import pathlib

import cv2
import numpy as np
import onnxruntime as ort

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "cnn" / "crnn63_sloth_h80w256.onnx"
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
    if not (198 <= int(w) <= 202 and 48 <= int(h) <= 52):
        return False
    g = gray.astype(np.float32)
    if float(g.mean()) < 215.0:
        return False
    if float(np.percentile(g, 1)) < 160.0:
        return False
    if float(g.std()) > 30.0:
        return False
    t, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    frac = float((gray < t).mean())
    return 0.08 <= frac <= 0.40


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
