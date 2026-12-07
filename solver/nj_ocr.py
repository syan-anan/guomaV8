# -*- coding: utf-8 -*-
"""fresh6_nj specialist: 140x50 pink-background, dark-purple lowercase 6-char.

Native CRNN fine-tuned from gen_sc4 at H=80/W=256 (direct resize, no letterbox).
Offline exact on the full 500: 500/500 = 100%; held-out val split (100 unseen):
100/100 = 100%.  Geometry gate is deliberately exact because no other family in
the corpus is 140x50 (all others: 150x50 / 160x50 / 200x60 / 200x80 / 200x50).
"""
import pathlib

import cv2
import numpy as np
import onnxruntime as ort

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "cnn" / "crnn63_nj_h80w256.onnx"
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
    if not (138 <= int(w) <= 142 and 48 <= int(h) <= 52):
        return False
    m = float(gray.mean())
    if not (108.0 <= m <= 175.0):
        return False
    return True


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
