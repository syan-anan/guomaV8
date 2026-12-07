# -*- coding: utf-8 -*-
"""Outlined-text captcha specialist (muddokon/outlined-text-captcha, MIT).

Hollow/outlined glyphs with a heavy diagonal stroke.  The production styles are
solid thin glyphs whose ink-bbox fill ratio is <=0.34, while this style sits at
0.55-0.58, so the style gate is a fill-ratio threshold rather than a texture guess.
"""
import pathlib

import cv2
import numpy as np
import onnxruntime as ort

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "cnn" / "crnn63_outlined.onnx"
GATE_PATH = ROOT / "cnn" / "style_gate_outlined.onnx"
CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
BLANK = len(CHARS)
H, W = 48, 160

_sess = None


def _session():
    global _sess
    if _sess is None:
        _sess = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
    return _sess


_gate = None


def _gate_session():
    global _gate
    if _gate is None:
        _gate = ort.InferenceSession(str(GATE_PATH), providers=["CPUExecutionProvider"])
    return _gate


def style_match(gray):
    """Hollow-glyph prefilter + learned style gate."""
    small = cv2.resize(gray, (W, H), interpolation=cv2.INTER_AREA)
    bg = float(np.median(small))
    ink = np.abs(small.astype(np.float32) - bg) > 40
    if int(ink.sum()) < 20:
        return False
    ys, xs = np.where(ink)
    box = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    if float(box.mean()) <= 0.50:
        return False
    try:
        img = small.astype(np.float32) / 255.0
        logits = _gate_session().run(None, {"input": img[None, None, :, :]})[0][0]
        e = np.exp(logits - logits.max())
        prob = e / e.sum()
        return float(prob[1]) >= 0.9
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


def _run_tta(gray):
    """3-shift vote: +2 rows on the 299-image held-out set (C571)."""
    reads = [_run(gray if dx == 0 else np.roll(gray, dx, axis=1)) for dx in (-1, 0, 1)]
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
    g = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if g is None or not style_match(g):
        return "", 0.0
    return _run_tta(g)
