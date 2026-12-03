# -*- coding: utf-8 -*-
"""CaptchaOCR-500K specialist: 80x200 wavy-serif greyscale, 5-6 chars.

Native-aspect CRNN (H=80, W=256, left-aligned letterbox) exported from
cnn/gen6/gen6_ocr500k.pt.  Offline exact on the held-out 500: 460/500 = 92.0%.

Geometry gate is deliberately narrow: the eval set and the training set are all
80x200.  Every production family we hold is 150x50 / 200x80 / 200x50 / 160x60,
so a +-4px box around 200x80 cannot hijack another source.
"""
import pathlib

import cv2
import numpy as np
import onnxruntime as ort

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "cnn" / "crnn63_ocr500k_h80w256.onnx"
GATE_PATH = ROOT / "cnn" / "style_gate_ocr500k.onnx"
CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
BLANK = len(CHARS)
H, W = 80, 256
GH, GW = 32, 96
GATE_THRESHOLD = 0.5

_sess = None
_gate = None


def _session():
    global _sess
    if _sess is None:
        _sess = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
    return _sess


def _gate_session():
    global _gate
    if _gate is None:
        _gate = ort.InferenceSession(str(GATE_PATH), providers=["CPUExecutionProvider"])
    return _gate


def gate_prob(gray):
    small = cv2.resize(gray, (GW, GH), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    logits = _gate_session().run(None, {"input": small[None, None, :, :]})[0][0]
    e = np.exp(logits - logits.max())
    return float((e / e.sum())[1])


def style_match(gray):
    h, w = gray.shape[:2]
    if not (196 <= int(w) <= 204 and 76 <= int(h) <= 84):
        return False
    if float(gray.mean()) < 180.0:
        return False
    edges = cv2.Canny(gray, 60, 160)
    if not (0.02 <= float(edges.mean()) / 255.0 <= 0.35):
        return False
    # Learned gate (C735): the geometric + confidence gate alone fired on ~5% of
    # captcha25k rows and cost ~10 exact per 400 rows.  This 32x96 CNN accepts
    # 99.6% of the ocr500k family and 10/25000 captcha25k (0.04%).
    try:
        return gate_prob(gray) >= GATE_THRESHOLD
    except Exception:
        return False


def prep(gray):
    h, w = gray.shape[:2]
    nw = min(W, max(1, int(round(w * H / h))))
    canvas = np.full((H, W), 255, np.uint8)
    canvas[:, :nw] = cv2.resize(gray, (nw, H), interpolation=cv2.INTER_AREA)
    return canvas.astype(np.float32)[None, None] / 255.0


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
