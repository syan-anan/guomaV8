# -*- coding: utf-8 -*-
"""V9 rotation engine (1009).

PCA of the foreground is the primary estimator (exact for a single rotated
glyph/shape), with minAreaRect and Hough-line medians as fallbacks.
Output angle = content rotation in degrees, counter-clockwise positive.
"""
import math
import cv2
import numpy as np


def _norm(a):
    while a <= -90:
        a += 180
    while a > 90:
        a -= 180
    return a


def _binary(gray):
    g = cv2.GaussianBlur(gray, (3, 3), 0)
    _, b = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if b.mean() > 127:  # inverted polarity
        b = cv2.bitwise_not(b)
    b[:2, :] = 0; b[-2:, :] = 0; b[:, :2] = 0; b[:, -2:] = 0
    return b


def _pca(b):
    ys, xs = np.nonzero(b)
    if len(xs) < 40:
        return None
    x = xs.astype(np.float64) - xs.mean()
    y = ys.astype(np.float64) - ys.mean()
    cov = np.array([[np.dot(x, x), np.dot(x, y)], [np.dot(x, y), np.dot(y, y)]])
    w, v = np.linalg.eigh(cov)
    vx, vy = v[:, int(np.argmax(w))]
    return _norm(-math.degrees(math.atan2(vy, vx)))


def _rect(b):
    cnts, _ = cv2.findContours(b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    (_, _), (w, h), ang = cv2.minAreaRect(c)
    if w < h:
        ang += 90
    return _norm(-ang)


def _hough(b):
    lines = cv2.HoughLinesP(b, 1, np.pi / 180, 40, minLineLength=40, maxLineGap=8)
    if lines is None:
        return None
    angs = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        a = _norm(-math.degrees(math.atan2(y2 - y1, x2 - x1)))
        if abs(a) <= 60:
            angs.append(a)
    return float(np.median(angs)) if angs else None


def _fuse(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return 0.0
    z = np.exp(1j * np.radians(np.array(vals) * 2))
    return _norm(math.degrees(np.angle(z.mean()) / 2))


class RotationSolver:
    def load_cv(self, src):
        from solver.utils import load_to_cv
        return load_to_cv(src)

    def solve(self, src):
        try:
            img = self.load_cv(src)
            if img is None:
                return {"code": -1, "error": "image load failed"}
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
            b = _binary(gray)
            p = _pca(b)
            angle = p if p is not None else _fuse([_rect(b), _hough(b)])
            return {"code": 0, "type": "rotation", "engine": "1009_v9",
                    "data": {"angle": round(float(angle), 1), "method": "pca" if p is not None else "fallback"}}
        except Exception as e:
            return {"code": -2, "error": str(e)[:80]}
