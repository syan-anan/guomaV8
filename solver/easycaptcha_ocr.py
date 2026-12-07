# -*- coding: utf-8 -*-
"""easy-captcha specialist (com.github.whvcse:easy-captcha 1.6.2, Apache-2.0).

SpecCaptcha renderer: rotated colourful outlined glyphs with crossing lines, 130-160x48.
Model v2 runs at 48x264 with lengths 3-8: base 4-6 199/200 (unchanged), 3-char 95->100, 8-char 45->93 (old v1 at 48x160 could not fit 8 chars in its 10 CTC frames).
The learned gate fires 600/600 on fresh easy-captcha and 0 on captcha-lib, kaptcha,
the in-repo generator, bank2000, d68e, captcha25k, remiai, MianXu and outlined (C654).
"""
import pathlib

import cv2
import numpy as np
import onnxruntime as ort

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "cnn" / "crnn63_easy.onnx"
GATE_PATH = ROOT / "cnn" / "style_gate_easy.onnx"
CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
BLANK = len(CHARS)
H, W = 48, 264
GH, GW = 48, 160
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
    try:
        return gate_prob(gray) >= GATE_THRESHOLD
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
