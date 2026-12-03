# -*- coding: utf-8 -*-
"""captcha25k-style specialist: 200x80 RGB captcha, coloured glyphs, 4-5 chars.

Native-aspect 64x160 CRNN (C727).  Geometry + coloured-ink gate keeps this
branch off every other source we hold (d68e 150x50 greyscale, outlined 200x50,
ormeshein 160x60, mianxu handwritten grey ink, captcha25k is the only 200x80
coloured-glyph family in the pool).
"""
import pathlib

import cv2
import numpy as np
import onnxruntime as ort

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "cnn" / "crnn63_captcha64_160.onnx"
CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
BLANK = len(CHARS)
H, W = 64, 160

_sess = None


def _session():
    global _sess
    if _sess is None:
        _sess = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
    return _sess


def style_match(gray):
    h, w = gray.shape[:2]
    return 190 <= int(w) <= 210 and 76 <= int(h) <= 84


def _ink_gate(bgr):
    """Coloured glyphs on a light canvas: ink is dark and saturated."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    ink = hsv[:, :, 2].astype(np.float32) < 128.0
    frac = float(ink.mean())
    if frac < 0.01 or frac > 0.45:
        return False
    sat = float(hsv[:, :, 1].astype(np.float32)[ink].mean()) / 255.0
    return sat >= 0.08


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


def _run_tta(gray):
    reads = [_run(gray if dx == 0 else np.roll(gray, dx, axis=1)) for dx in (-2, 0, 2)]
    texts = [t for t, _ in reads if t]
    if not texts:
        return "", 0.0
    if len(set(texts)) == 1:
        return texts[0], max(c for _, c in reads)
    if len({len(t) for t in texts}) == 1:
        from collections import Counter
        voted = "".join(Counter(col).most_common(1)[0][0] for col in zip(*texts))
        return voted, max(c for _, c in reads)
    return max(reads, key=lambda x: x[1])


def read(src):
    data = np.frombuffer(src, dtype=np.uint8) if isinstance(src, (bytes, bytearray)) else np.fromfile(str(src), dtype=np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        return "", 0.0
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if not style_match(gray) or not _ink_gate(bgr):
        return "", 0.0
    return _run_tta(gray)
