# -*- coding: utf-8 -*-
"""Captcha-library family specialist (Python captcha 0.7.1 renderer).

Coloured glyphs on a gradient background with colour noise dots and thin lines.
The lookalike in-repo generator (cnn/train_crnn3.py make_captcha) is deliberately
excluded by the learned style gate: on held-out samples the gate fires 500/500 on
this renderer and 0/500 on the repo generator, bank2000, d68e, captcha25k, remiai,
MianXu and outlined.

Model v2 is a multi-font fine-tune: default font casefold 82.0%, Arial 76.0%, Times 86.5%,
Verdana 81.0% (v1 read those three at 26.5 / 34.0 / 42.0). Swapped on 2026-10-31; the old
weights are kept at cnn/crnn63_family.onnx.bak_20261031_fontmix.
"""
import pathlib

import cv2
import numpy as np
import onnxruntime as ort

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "cnn" / "crnn63_family.onnx"
WIDE_PATH = ROOT / "cnn" / "crnn63_family_w288.onnx"
GATE_PATH = ROOT / "cnn" / "style_gate_family.onnx"
CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
BLANK = len(CHARS)
H, W = 48, 264
WIDE_W = 288
WIDE_MIN_LEN = 7
GH, GW = 48, 160
GATE_THRESHOLD = 0.5

_sess = None
_gate = None
_wide = None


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


def _wide_session():
    global _wide
    if _wide is None:
        _wide = ort.InferenceSession(str(WIDE_PATH), providers=["CPUExecutionProvider"])
    return _wide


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


def _decode(gray, width, session):
    img = cv2.resize(gray, (width, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    logits = session.run(None, {"input": img[None, None, :, :]})[0][0]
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


def _run(gray):
    return _decode(gray, W, _session())


def read(src):
    data = np.frombuffer(src, dtype=np.uint8) if isinstance(src, (bytes, bytearray)) else np.fromfile(str(src), dtype=np.uint8)
    g = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if g is None or not style_match(g):
        return "", 0.0
    text, conf = _run(g)
    # 7-8 char rows: the 48x288 model (C723) reads long strings better than the
    # 264-wide base (+7.8pp on len8 over three 400-image probes). Only applied when
    # the base already reads >=7 chars and the wide model also returns >=7, so
    # every shorter row keeps the exact old behaviour.
    if len(text) >= WIDE_MIN_LEN and WIDE_PATH.exists():
        try:
            # C752: the w288 file is now the long-string specialist trained on
            # len7/8 only with error-weighted font sampling (impact x4, cour and
            # segoeui x2). It reads 501/600 len8 and 512/600 len7 casefold on
            # fresh uniform-font probes, +5.3pp / +6.1pp over the C723 model.
            # With the stronger model the C751 shift vote is neutral, so the
            # single decode is kept (5ms instead of 15ms on long rows).
            text2, conf2 = _decode(g, WIDE_W, _wide_session())
            if len(text2) >= WIDE_MIN_LEN:
                text, conf = text2, conf2
        except Exception:
            pass
    return text, conf
