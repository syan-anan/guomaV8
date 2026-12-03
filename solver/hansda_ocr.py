# -*- coding: utf-8 -*-
"""fresh6_hansda specialist: wide 224-564 x 75-125 canvas, per-char fonts/
colours/rotations at scattered baselines, 4-7 mixed-case alnum, speckle noise.

Model: gen_sc4 warm start -> 9600 synthetic replica samples (2 epochs) -> fine
tune on 160 real images (30 epochs, best 52.5% on the 40-image holdout).
Full 200 real images through ONNX: 131/200 = 65.5% (baseline solve_ocr 6/200).
Gate covers 169/200 of the family and fires 0/3000 on d68e / captcha25k /
nj / gib / sloth / ocr500k.
"""
import pathlib

import cv2
import numpy as np
import onnxruntime as ort

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "cnn" / "crnn63_hansda_h80w512.onnx"
CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
BLANK = len(CHARS)
H, W = 80, 512

_sess = None


def _session():
    global _sess
    if _sess is None:
        _sess = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
    return _sess


def style_match(gray):
    h, w = gray.shape[:2]
    if not (75 <= h <= 125 and 220 <= w <= 570):
        return False
    if not (2.4 <= w / h <= 5.2):
        return False
    if float(gray.mean()) < 200.0:
        return False
    ink = float((gray < 150).mean())
    return 0.02 <= ink <= 0.12


def _run(gray):
    img = cv2.resize(gray, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    logits = _session().run(None, {"input": img[None, None]})[0][0]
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
