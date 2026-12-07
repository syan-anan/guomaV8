# -*- coding: utf-8 -*-
"""1024 双语义引擎。

mode="drag"  ：沿轨道拖动（tianai/curve、curve-bezier、curve-ellipse）
    轨道是一条细的、低饱和/高亮的曲线；用三联颜色掩膜提取骨架，再用
    「三次 Bezier + 两个控制点重合」做 chamfer 拟合，输出轨迹点与控制点 x。
mode="stroke"：描边画线（原有 Zhang-Suen 骨架 + 路径追踪），无轨道时回落。

判定口径：drag 看 control.x（display 300 宽）；stroke 看路径端点。
"""
from __future__ import annotations

import os
import io
import cv2
import numpy as np
from solver.curve_track import build as _curve_track_build


def rail_masks(rgb):
    """三种颜色先验的轨道掩膜（亮白 / 蓝灰 / 低饱和），逐个交给拟合去选。"""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    H, S, V = hsv[:, :, 0].astype(int), hsv[:, :, 1].astype(int), hsv[:, :, 2].astype(int)
    cands = [
        ((S < 85) & (V > 185)),                                  # 亮白轨道
        ((S < 80) & (V > 105) & (V < 232) & (H > 138) & (H < 179)),  # 蓝灰轨道
        ((S < 70) & (V > 90) & (V < 225)),                        # 低饱和轨道
    ]
    out = []
    for m in cands:
        mm = (m.astype(np.uint8)) * 255
        mm = cv2.morphologyEx(mm, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(mm, 8)
        keep = np.zeros_like(mm)
        for i in range(1, n):
            if st[i][4] >= 200:
                keep[lab == i] = 255
        if keep.any():
            out.append(keep)
    # 结构先验：细线 top-hat + Sobel，颜色随厂商变时靠形状兜底
    try:
        g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, k)
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)
        lm = (((th > 18) | (mag > 120)).astype(np.uint8)) * 255
        lm = cv2.morphologyEx(lm, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        if lm.any():
            out.append(lm)
    except Exception:
        pass
    return out


def _bezier(P0, C, P2, n=64):
    t = np.linspace(0, 1, n).reshape(-1, 1)
    return ((1 - t) ** 3) * P0 + 3 * t * (1 - t) * C + (t ** 3) * P2


def fit_rail(rgb, m=None):
    """拟合轨道；返回 (control(cx,cy), score, path) 或 (None, None, None)。"""
    h, w = rgb.shape[:2]
    if m is None:
        ms = rail_masks(rgb)
        m = ms[0] if ms else np.zeros((h, w), np.uint8)
    ys, xs = np.nonzero(m)
    if len(xs) < 150:
        return None, None, None, 0.0
    cols = np.unique(xs)
    x0, x2 = int(cols.min()), int(cols.max())
    if x2 - x0 < w * 0.55:
        return None, None, None, 0.0
    y0 = float(np.median(ys[xs == x0]))
    y2 = float(np.median(ys[xs == x2]))
    P0 = np.array([x0, y0], float)
    P2 = np.array([x2, y2], float)
    dt = cv2.distanceTransform((m == 0).astype(np.uint8), cv2.DIST_L2, 3)

    def score(cx, cy, n=48):
        c = _bezier(P0, np.array([cx, cy], float), P2, n)
        xi = np.clip(c[:, 0].astype(int), 0, w - 1)
        yi = np.clip(c[:, 1].astype(int), 0, h - 1)
        return float(dt[yi, xi].mean())

    best = (1e9, None)
    for cy in range(0, h + 1, 10):
        for cx in range(0, w + 1, 10):
            s = score(cx, cy)
            if s < best[0]:
                best = (s, (cx, cy))
    bx, by = best[1]
    for cy in range(max(0, by - 10), min(h, by + 10) + 1, 2):
        for cx in range(max(0, bx - 10), min(w, bx + 10) + 1, 2):
            s = score(cx, cy, 96)
            if s < best[0]:
                best = (s, (cx, cy))
    cx, cy = best[1]
    path = _bezier(P0, np.array([cx, cy], float), P2, 40)
    xspan = float(path[-1][0] - path[0][0])
    coverage = xspan / max(1.0, x2 - x0)
    return (cx, cy), best[0], path, coverage





def strip_bounds(rgb, thresh=0.6):
    """列向梯度峰 -> 竖条边界；不足 2 个峰就当成整条。"""
    import cv2, io, numpy as np
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    col = np.abs(np.diff(g, axis=1)).mean(axis=0)
    if col.max() <= 0:
        return [(0, rgb.shape[1])]
    col = (col - col.min()) / (col.max() - col.min() + 1e-6)
    peaks = [x + 1 for x in range(1, len(col) - 1)
             if col[x] > thresh and col[x] >= col[x - 1] and col[x] >= col[x + 1]]
    if len(peaks) < 2:
        return [(0, rgb.shape[1])]
    # 只留间距 >= 图宽 8% 的峰，避免重复
    keep = [peaks[0]]
    for p in peaks[1:]:
        if p - keep[-1] >= rgb.shape[1] * 0.04:
            keep.append(p)
    if len(keep) < 2:
        return [(0, rgb.shape[1])]
    cuts = [0] + keep + [rgb.shape[1]]
    return [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1) if cuts[i + 1] - cuts[i] > 20]


def fit_segments(rgb, max_segments=16):
    """逐条独立拟合：每条只用自己的掩膜，输出 N 段轨迹。"""
    import cv2, numpy as np
    out = []
    for (x0, x1) in strip_bounds(rgb)[:max_segments]:
        sub = rgb[:, x0:x1]
        cand = []
        for m in rail_masks(sub):
            ctrl, sc, path, cov = fit_rail(sub, m)
            if ctrl is None:
                continue
            area = float((m > 0).sum())
            plen = 0.0
            for i2 in range(1, len(path)):
                plen += float(((path[i2][0] - path[i2-1][0]) ** 2 + (path[i2][1] - path[i2-1][1]) ** 2) ** 0.5)
            thick = area / max(1.0, plen)
            cand.append((ctrl, sc, path, cov, thick))
        if not cand:
            continue
        thin = [c for c in cand if c[4] <= 25.0]
        pool = thin or cand
        ctrl, sc, path, cov, thick = min(pool, key=lambda c: c[1])
        w = x1 - x0
        out.append({
            "x0": int(x0), "x1": int(x1),
            "control": [int(ctrl[0]), int(ctrl[1])],
            "moveX": round(ctrl[0] * 300.0 / max(w, 1), 1),
            "fit": round(float(sc), 3),
            "xspan": round(float(path[-1][0] - path[0][0]), 1),
            "span_ratio": round(float((path[-1][0] - path[0][0]) / max(1, w)), 3),
            "edge_dist": round(float(np.median([min(pt[0], w - pt[0]) for pt in path])), 1),
            "thickness": round(float(thick), 1),
            "coverage": round(float(cov), 3),
            "path": [{"x": round(float(x), 1), "y": round(float(y), 1)} for x, y in path],
        })
    return out


def solve(img_src, mode="auto"):
    from PIL import Image
    from solver.engines._1015_drawing_canvas import DrawingCanvasSolver
    try:
        rgb = None
        if isinstance(img_src, str) and img_src.strip().startswith("data:"):
            from solver.preprocess import b64_to_bytes
            rgb = np.array(Image.open(io.BytesIO(b64_to_bytes(img_src))).convert("RGB"))
        elif isinstance(img_src, str) and not os.path.isfile(img_src):
            import base64 as _b64
            img_src2 = io.BytesIO(_b64.b64decode(img_src.strip().replace(" ", "+")))
            rgb = np.array(Image.open(img_src2).convert("RGB"))
        else:
            rgb = np.array(Image.open(img_src).convert("RGB")) if isinstance(img_src, str) else np.array(img_src)
    except Exception:
        rgb = None
    if rgb is not None and mode in ("auto", "drag"):
        best = None
        for m in rail_masks(rgb):
            ctrl, sc, path, cov = fit_rail(rgb, m)
            if ctrl is None:
                continue
            if best is None or sc < best[1]:
                best = (ctrl, sc, path, cov)
        if best is not None:
            ctrl, sc, path, cov = best
            w = rgb.shape[1]
            segs = fit_segments(rgb)
            usable = [s2 for s2 in segs if s2["fit"] <= 2.0 and s2["coverage"] >= 0.9
                      and s2.get("thickness", 99) <= 25.0
                      and s2.get("span_ratio", 0) >= 0.8
                      and s2.get("edge_dist", 0) >= 8.0]
            if usable:
                _u = min(usable, key=lambda s2: s2["fit"])
                ctrl = (_u["control"][0], _u["control"][1])
                sc, cov = _u["fit"], _u["coverage"]
                path = [(p["x"], p["y"]) for p in _u["path"]]
                w = max(1, int(_u["x1"]) - int(_u["x0"]))
            return {"code": 0, "mode": "drag", "engine": "1024_rail",
                    "segments": segs, "usable_segments": len(usable),
                    "control": [int(ctrl[0]), int(ctrl[1])],
                    "moveX": round(ctrl[0] * 300.0 / max(w, 1), 1),
                    "fit_score": round(float(sc), 3),
                    "coverage": round(float(cov), 3),
                    "path": [{"x": round(float(x), 1), "y": round(float(y), 1)} for x, y in path],
                    "count": len(path),
                    **_track_payload(path, w)}
        if mode == "drag":
            return {"code": -1, "error": "no_rail"}
    res = DrawingCanvasSolver().solve(img_src)
    data = res.get("data") if isinstance(res, dict) else None
    if isinstance(data, dict):
        data = dict(data)
        data["mode"] = "stroke"
        return {"code": res.get("code", 0), "mode": "stroke", "engine": "1024_stroke", **data}
    return {"code": -2, "error": "stroke_failed", "mode": "stroke"}


def _track_payload(path, bg_width):
    try:
        return _curve_track_build(path, bg_width=bg_width)
    except Exception:
        return {}
