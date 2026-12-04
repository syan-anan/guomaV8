# -*- coding: utf-8 -*-
"""1024 描边画线 — skeleton tracing.

Original name in V8测评.md: "描边画线/骨架追踪". The task is to walk the stroke,
not to return a bounding-box centre. This version thins the stroke to a one-pixel
skeleton (Zhang-Suen), orders it into a path, and returns the path/track plus the
legacy (x, y) centre so old benches still pass.
"""
import cv2
import numpy as np


def _zhang_suen(binary, max_iter=60):
    I = (binary > 0).astype(np.uint8)
    for _ in range(max_iter):
        changed = False
        for step in (0, 1):
            P = np.pad(I, 1, mode="constant")
            p2 = P[:-2, 1:-1]
            p3 = P[:-2, 2:]
            p4 = P[1:-1, 2:]
            p5 = P[2:, 2:]
            p6 = P[2:, 1:-1]
            p7 = P[2:, :-2]
            p8 = P[1:-1, :-2]
            p9 = P[:-2, :-2]
            B = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            seq = [p2, p3, p4, p5, p6, p7, p8, p9, p2]
            A = np.zeros_like(B)
            for i in range(8):
                A += ((seq[i] == 0) & (seq[i + 1] == 1)).astype(np.uint8)
            if step == 0:
                cond = ((p2 * p4 * p6) == 0) & ((p4 * p6 * p8) == 0)
            else:
                cond = ((p2 * p4 * p8) == 0) & ((p2 * p6 * p8) == 0)
            remove = (I == 1) & (B >= 2) & (B <= 6) & (A == 1) & cond
            if remove.any():
                I[remove] = 0
                changed = True
        if not changed:
            break
    return (I * 255).astype(np.uint8)


def _trace(skel):
    ys, xs = np.nonzero(skel > 0)
    if len(xs) == 0:
        return []
    pts = np.stack([xs, ys], axis=1).astype(np.int32)
    order = np.lexsort((pts[:, 0], pts[:, 1]))
    pts = pts[order]
    start = int(np.argmin(pts[:, 0] + pts[:, 1]))
    path = [tuple(int(v) for v in pts[start])]
    remaining = np.delete(pts, start, axis=0)
    cur = np.array(path[0])
    while len(remaining):
        d = np.abs(remaining - cur).sum(axis=1)
        i = int(np.argmin(d))
        if d[i] > 6:
            break
        cur = remaining[i]
        path.append((int(cur[0]), int(cur[1])))
        remaining = np.delete(remaining, i, axis=0)
    return path


class DrawingCanvasSolver:
    def load_cv(self, src):
        from solver.utils import load_to_cv
        return load_to_cv(src)

    def solve(self, src, step=3.0):
        img = self.load_cv(src)
        if img is None:
            return {"code": -1, "error": "image load failed"}
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        _, th = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
        h, w = th.shape[:2]
        th[:6, :] = 0
        th[-6:, :] = 0
        th[:, :6] = 0
        th[:, -6:] = 0

        skel = _zhang_suen(th)
        path = _trace(skel)
        if len(path) < 4:
            return {"code": -1, "error": "no_stroke_found"}

        dense = []
        for i in range(1, len(path)):
            x1, y1 = path[i - 1]
            x2, y2 = path[i]
            d = float(np.hypot(x2 - x1, y2 - y1))
            k = max(1, int(d / step))
            for j in range(k):
                t = j / k
                dense.append((x1 + (x2 - x1) * t, y1 + (y2 - y1) * t))
        dense.append(path[-1])

        total = 0.0
        for i in range(1, len(dense)):
            total += float(np.hypot(dense[i][0] - dense[i-1][0], dense[i][1] - dense[i-1][1]))
        duration = max(600, min(4000, int(900 + total * 1.1)))
        n = max(1, len(dense) - 1)
        track = [{"x": int(round(x)), "y": int(round(y)), "t": int(round(duration * (i / n)))}
                 for i, (x, y) in enumerate(dense)]

        mid = dense[len(dense) // 2]
        return {"code": 0, "type": "draw", "engine": "1024_v11",
                "data": {"x": int(round(mid[0])), "y": int(round(mid[1])),
                         "points": [[int(x), int(y)] for x, y in path],
                         "track": track,
                         "endpoints": [list(path[0]), list(path[-1])],
                         "length_px": round(total, 1),
                         "duration_ms": duration,
                         "skeleton_px": int((skel > 0).sum())}}
