# -*- coding: utf-8 -*-
"""PIL-renderer specialist (C716/C717).

Trained with tools/onboard_source.py on 12k images from a deliberately plain
PIL renderer (6 bold fonts, per-glyph rotation +-18 deg, coloured arc noise,
point spray, light blur, lengths 3-8).  48x264 CRNN63, warm-started from the
shipped 63-class checkpoint, best val casefold 0.8102.

Model-only on the C711 unseen-seed 300: exact 258/300 = 86.0% (production route
was 56.3% exact / 62.0% casefold before this branch).

Gate is geometric + radiometric (no learned net): height exactly 56, width
40+32*len, bright background, 2-20% dark pixels.  Measured 300/300 on the
renderer and 0 hits on MianXu, outlined, kaptcha, easy, ormeshein, remiai,
captcha25k, knight, testset_200 and all 1500 bank1500_real rows (C717).
"""
import pathlib

import cv2
import numpy as np
import onnxruntime as ort

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "cnn" / "crnn63_pilref.onnx"
CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
BLANK = len(CHARS)
H, W = 48, 264

_sess = None


def _session():
    global _sess
    if _sess is None:
        _sess = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
    return _sess


def style_match(gray):
    try:
        h, w = gray.shape[:2]
        if h != 56 or not (136 <= w <= 300):
            return False
        if (w - 40) % 32 > 2:
            return False
        bright = gray >= 200
        if not bright.any():
            return False
        if float(gray[bright].mean()) <= 225.0:
            return False
        dark = float((gray < 100).mean())
        return 0.02 < dark < 0.20
    except Exception:
        return False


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


def read(src):
    data = np.frombuffer(src, dtype=np.uint8) if isinstance(src, (bytes, bytearray)) else np.fromfile(str(src), dtype=np.uint8)
    g = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if g is None or not style_match(g):
        return "", 0.0
    return _run(g)
