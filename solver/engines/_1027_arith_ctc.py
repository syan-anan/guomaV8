# -*- coding: utf-8 -*-
"""CTC arithmetic reader for type 1027.

One combined model trained on MathCaptcha10k (CC BY 4.0) plus 10k self-generated
weikawang-style samples. Reads `a op b =?`, evaluates it; legacy splitter is the fallback.
"""
from __future__ import annotations

import pathlib
import base64
import re

import cv2
import numpy as np
import onnxruntime as ort

ROOT = pathlib.Path(__file__).resolve().parents[2]
MODELS = [ROOT / "cnn" / "crnn_arith_live2.onnx", ROOT / "cnn" / "crnn_arith_combo2.onnx"]
CHARS = "0123456789+-*=?"
BLANK = len(CHARS)
H, W = 48, 160

_sessions = {}


def _session(path):
    key = str(path)
    if key not in _sessions:
        _sessions[key] = ort.InferenceSession(key, providers=["CPUExecutionProvider"])
    return _sessions[key]


def _gray(src):
    im = None
    if isinstance(src, (bytes, bytearray)):
        im = cv2.imdecode(np.frombuffer(src, np.uint8), cv2.IMREAD_UNCHANGED)
    elif isinstance(src, str):
        s = src.strip()
        if s.startswith("data:"):
            s = s.split(",", 1)[-1]
        try:
            raw = base64.b64decode(s, validate=False)
            im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
        except Exception:
            im = None
        if im is None:
            im = cv2.imdecode(np.fromfile(s, np.uint8), cv2.IMREAD_UNCHANGED)
    else:
        im = cv2.imdecode(np.fromfile(str(src), np.uint8), cv2.IMREAD_UNCHANGED)
    if im is None:
        return None
    if im.ndim == 3 and im.shape[2] == 4:
        a = im[:, :, 3:4].astype(np.float32) / 255.0
        rgb = im[:, :, :3].astype(np.float32)
        im = (rgb * a + 255.0 * (1.0 - a)).astype(np.uint8)
    if im.ndim == 3:
        im = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    return im


def read_expression(gray, model_path=None):
    path = model_path or MODELS[0]
    img = cv2.resize(gray, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    logits = _session(path).run(None, {"input": img[None, None, :, :]})[0][0]
    idx = logits.argmax(-1); out = []; prev = -1
    for t in idx:
        t = int(t)
        if t != prev and t != BLANK:
            out.append(CHARS[t])
        prev = t
    return "".join(out)


def evaluate(expr):
    s = (expr or "").replace(" ", "")
    s = s.replace("×", "*").replace("x", "*").replace("X", "*")
    s = s.split("=")[0]
    m = re.fullmatch(r"(\d{1,2})([+\-*])(\d{1,2})", s)
    if not m:
        return None
    a, op, b = int(m.group(1)), m.group(2), int(m.group(3))
    if op == "+":
        v = a + b
    elif op == "-":
        v = a - b
    else:
        v = a * b
    return v


def _colour_bins(src):
    """Rough style cue: number of saturated hue bins. MathCaptcha <=3, weikawang >=4."""
    if isinstance(src, (bytes, bytearray)):
        im = cv2.imdecode(np.frombuffer(src, np.uint8), cv2.IMREAD_UNCHANGED)
    else:
        im = cv2.imdecode(np.fromfile(str(src), np.uint8), cv2.IMREAD_UNCHANGED)
    if im is None or im.ndim != 3:
        return 0
    if im.shape[2] == 4:
        a = im[:, :, 3:4].astype(np.float32) / 255.0
        im = (im[:, :, :3].astype(np.float32) * a + 255.0 * (1.0 - a)).astype(np.uint8)
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    m = (hsv[:, :, 1] > 60) & (hsv[:, :, 2] < 230)
    if int(m.sum()) < 20:
        return 0
    h = np.bincount((hsv[:, :, 0][m] // 10).astype(int), minlength=18)
    return int((h > 0.08 * h.sum()).sum())


def _vote(expressions):
    """Majority vote over TTA reads; ties fall back to the first expression."""
    import collections
    valid = [e for e in expressions if evaluate(e) is not None]
    if not valid:
        return expressions[0]
    counts = collections.Counter(valid)
    top = counts.most_common()
    if len(top) > 1 and top[0][1] == top[1][1]:
        return expressions[0]
    return top[0][0]


def solve(img_src):
    g = _gray(img_src)
    if g is None:
        return None
    for idx, path in enumerate(MODELS):
        expr = read_expression(g, path)
        if idx == 0:
            # TTA on the primary model: a 1px horizontal shift often recovers
            # the digit that got swallowed (67-36 -> 67-6).
            reads = [expr,
                     read_expression(np.roll(g, -1, axis=1), path),
                     read_expression(np.roll(g, 1, axis=1), path)]
            expr = _vote(reads)
        val = evaluate(expr)
        if val is not None:
            return {"text": str(val), "expression": expr, "engine": "arith_ctc:" + path.stem}
    return None
