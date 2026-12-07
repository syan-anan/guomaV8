# -*- coding: utf-8 -*-
"""Ormeshein-style specialist (4 yellow glyphs on a coloured noisy 160x60 canvas)."""
import pathlib

import cv2
import numpy as np
import onnxruntime as ort

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "cnn" / "crnn63_ormeshein5.onnx"
GATE_PATH = ROOT / "cnn" / "style_gate_orm.onnx"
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
    """Size gate + learned style gate (ormeshein vs d68e/captcha25k/remiai)."""
    h, w = gray.shape[:2]
    if int(w) != 160 or int(h) != 60:
        return False
    try:
        img = cv2.resize(gray, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        logits = _gate_session().run(None, {"input": img[None, None, :, :]})[0][0]
        e = np.exp(logits - logits.max())
        prob = e / e.sum()
        return float(prob[1]) >= 0.7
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
    # Round 5 measured TTA 173/200 vs single 171/200 through the production path (C584).
    return _run_tta(g)
