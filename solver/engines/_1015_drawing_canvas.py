# -*- coding: utf-8 -*-
"""Drawing canvas solver (1024) — extract the target stroke and emit a drawable path.

v10: the old version returned a single centre point, which cannot draw anything.
This version returns an ordered polyline plus a time-parameterised track that a
driver can replay directly (mouse_down at t=0, move along points, mouse_up at end).
"""
import cv2
import numpy as np


class DrawingCanvasSolver:
    def load_cv(self, src):
        from solver.utils import load_to_cv
        return load_to_cv(src)

    @staticmethod
    def _densify(poly, step=4.0):
        """Walk the closed polygon and resample every `step` px."""
        out = []
        n = len(poly)
        if n < 2:
            return out
        for i in range(n):
            x1, y1 = poly[i]
            x2, y2 = poly[(i + 1) % n]
            d = float(np.hypot(x2 - x1, y2 - y1))
            k = max(1, int(d / step))
            for j in range(k):
                t = j / k
                out.append((x1 + (x2 - x1) * t, y1 + (y2 - y1) * t))
        return out

    def solve(self, src, close=True, step=4.0):
        img = self.load_cv(src)
        if img is None:
            return {"code": -1, "error": "image load failed"}
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        _, th = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)

        # remove the light grid/border that canvas widgets usually draw
        h, w = th.shape[:2]
        th[:6, :] = 0
        th[-6:, :] = 0
        th[:, :6] = 0
        th[:, -6:] = 0

        kernel = np.ones((3, 3), np.uint8)
        closed = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel, iterations=1)
        cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnts = [c for c in cnts if cv2.contourArea(c) > 120 or cv2.arcLength(c, True) > 60]
        if not cnts:
            return {"code": -1, "error": "no_stroke_found"}

        c = max(cnts, key=cv2.contourArea)
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True).reshape(-1, 2)
        poly = [(int(x), int(y)) for x, y in approx]
        if len(poly) < 2:
            x, y, bw, bh = cv2.boundingRect(c)
            poly = [(x, y), (x + bw, y), (x + bw, y + bh), (x, y + bh)]

        path = self._densify(poly, step)
        total_len = 0.0
        for i in range(1, len(path)):
            total_len += float(np.hypot(path[i][0] - path[i-1][0], path[i][1] - path[i-1][1]))
        # 900ms baseline + 1.1ms per px, clamped (human-ish)
        duration = max(600, min(4000, int(900 + total_len * 1.1)))
        track = []
        n = max(1, len(path) - 1)
        for i, (x, y) in enumerate(path):
            track.append({"x": int(round(x)), "y": int(round(y)),
                          "t": int(round(duration * (i / n)))})

        return {"code": 0, "type": "draw", "engine": "1024_v10",
                "data": {"points": [[int(x), int(y)] for x, y in poly],
                         "path": [[int(round(x)), int(round(y))] for x, y in path],
                         "track": track,
                         "vertices": len(poly),
                         "length_px": round(total_len, 1),
                         "duration_ms": duration,
                         "area": round(float(cv2.contourArea(c)), 1)}}
