# -*- coding: utf-8 -*-
"""滑块缺口检测 — alpha mask 模板匹配优先。"""
import numpy as np, cv2
from solver.preprocess import load as _load


def _load_bgr(src):
    return _load(src, "bgr")


def _load_rgba(src):
    return _load(src, "unchanged")


def _find_contours(bg):
    bg_gray = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(bg_gray, 50, 150)
    blurred = cv2.GaussianBlur(edges, (3, 3), 0)
    c, _ = cv2.findContours(blurred, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return c


def detect_gap(bg_img_src, gap_img_src=None, scale=1.0):
    bg = _load_bgr(bg_img_src)
    h, w = bg.shape[:2]
    if scale != 1.0:
        bg = cv2.resize(bg, None, fx=scale, fy=scale)
    contours = _find_contours(bg)
    results = []

    # 1. Alpha mask template matching
    if gap_img_src:
        gap = _load_rgba(gap_img_src)
        if gap is not None and min(gap.shape[:2]) > 15:
            bg_gray = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)
            if gap.shape[2] == 4:
                alpha = gap[:,:,3]
                gap_bgr = cv2.cvtColor(gap[:,:,:3], cv2.COLOR_RGB2BGR)
                gap_gray = cv2.cvtColor(gap_bgr, cv2.COLOR_BGR2GRAY)
                _, mask = cv2.threshold(alpha, 127, 255, cv2.THRESH_BINARY)
                res = cv2.matchTemplate(bg_gray, gap_gray, cv2.TM_CCORR_NORMED, mask=mask)
            else:
                gap_gray = cv2.cvtColor(gap, cv2.COLOR_BGR2GRAY)
                res = cv2.matchTemplate(bg_gray, gap_gray, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if max_val >= 0.3:
                results.append({"distance": round(max_loc[0]/scale), "y": max_loc[1],
                                "method": "tmpl", "confidence": round(max_val, 4)})

    # 2. Edge detection (fallback)
    candidates = []
    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        if cw < 10 or ch < 10 or cw > w * 0.6:
            continue
        if 0.5 < ch / max(cw, 1) < 2.5:
            candidates.append(x)
    if candidates:
        x = sorted(candidates)[0]
        results.append({"distance": round(x/scale), "y": 0, "method": "edge", "confidence": 0.7})

    if not results:
        return {"distance": 0, "y": 0, "method": "none", "confidence": 0.0}

    # 3. 优先返回模板匹配结果，排除边缘假阳性
    tmpl = [r for r in results if r["method"] == "tmpl"]
    if tmpl:
        best = tmpl[0]
        # 排除边缘假阳性（x<5或y<5）
        if best["distance"] < 5 or best["y"] < 5:
            edge = [r for r in results if r["method"] == "edge"]
            if edge:
                return edge[0]
            return {"distance": 0, "y": 0, "method": "none", "confidence": 0.0}
        # 边界校正：y<20时用边缘修正
        if best["y"] < 20:
            for cnt in contours:
                x, y, cw, ch = cv2.boundingRect(cnt)
                if cw < 15 or ch < 15 or cw > w * 0.6:
                    continue
                if abs(y - best["y"]) < 20 and abs(x - best["distance"]) < 30:
                    best = {"distance": round(x/scale), "y": y, "method": "tmpl+edge", "confidence": best["confidence"]}
        return best
    return max(results, key=lambda r: r["confidence"])


def _canny_rgb_match(bg_img_src, gap_img_src):
    """Canny edge + RGB template match (GeekedTest / glizzykingdreko algorithm).

    Real Geetest v4 / Yidun puzzles carry an alpha channel; flattening it onto
    white makes the silhouette edges comparable to the background edges.
    Returns (x_left, y_top, score) or None.
    """
    import base64 as _b64
    import binascii as _bin
    import numpy as _np
    import cv2 as _cv2

    def _decode(src):
        if isinstance(src, (bytes, bytearray)):
            return _cv2.imdecode(_np.frombuffer(src, _np.uint8), _cv2.IMREAD_UNCHANGED)
        if isinstance(src, str):
            s = src.strip()
            if s.startswith("data:") and "," in s:
                s = s.split(",", 1)[1]
            if len(s) > 200 or "/" in s or "+" in s:
                try:
                    return _cv2.imdecode(_np.frombuffer(_b64.b64decode(s, validate=False), _np.uint8), _cv2.IMREAD_UNCHANGED)
                except (_bin.Error, ValueError):
                    pass
            return _cv2.imread(s, _cv2.IMREAD_UNCHANGED)
        if hasattr(src, "read"):
            return _cv2.imdecode(_np.frombuffer(src.read(), _np.uint8), _cv2.IMREAD_UNCHANGED)
        return None

    def _flat(im):
        if im is None:
            return None
        if im.ndim == 3 and im.shape[2] == 4:
            a = im[:, :, 3:4].astype(_np.float32) / 255.0
            return (im[:, :, :3].astype(_np.float32) * a + 255 * (1 - a)).astype(_np.uint8)
        if im.ndim == 3 and im.shape[2] == 3:
            return im
        return _cv2.cvtColor(im, _cv2.COLOR_GRAY2BGR)

    bg = _flat(_decode(bg_img_src))
    gp = _flat(_decode(gap_img_src))
    if bg is None or gp is None:
        return None
    eb = _cv2.cvtColor(_cv2.Canny(bg, 100, 200), _cv2.COLOR_GRAY2RGB)
    hb, wb = eb.shape[:2]
    best = None
    # single-scale first: most vendors ship the puzzle at its true size
    _g0 = gp
    if _g0.shape[0] < hb and _g0.shape[1] < wb:
        _e0 = _cv2.cvtColor(_cv2.Canny(_g0, 100, 200), _cv2.COLOR_GRAY2RGB)
        _r0 = _cv2.matchTemplate(eb, _e0, _cv2.TM_CCOEFF_NORMED)
        _, _s0, _, _l0 = _cv2.minMaxLoc(_r0)
        if _s0 >= 0.45:
            return int(_l0[0]), int(_l0[1]), float(_s0)
    for s in (0.75, 0.85, 0.95, 1.0, 1.05, 1.15, 1.3):
        gw = int(gp.shape[1] * s)
        gh = int(gp.shape[0] * s)
        if gh < 8 or gw < 8 or gh >= hb or gw >= wb:
            continue
        g2 = _cv2.resize(gp, (gw, gh), interpolation=_cv2.INTER_AREA)
        ep = _cv2.cvtColor(_cv2.Canny(g2, 100, 200), _cv2.COLOR_GRAY2RGB)
        res = _cv2.matchTemplate(eb, ep, _cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = _cv2.minMaxLoc(res)
        if best is None or score > best[2]:
            best = (int(loc[0]), int(loc[1]), float(score))
    return best


def detect_gap_multiscale(bg_img_src, gap_img_src=None):
    if gap_img_src is not None:
        try:
            m = _canny_rgb_match(bg_img_src, gap_img_src)
            if m is not None:
                x, y, score = m
                return {"distance": int(x), "y": int(y), "method": "canny_rgb",
                        "confidence": float(score), "_src": "canny"}
        except Exception:
            pass
    best = None
    for scale in [1.0, 0.9]:
        r = detect_gap(bg_img_src, gap_img_src, scale=scale)
        if r["confidence"] > 0 and (best is None or r["confidence"] > best["confidence"]):
            best = r
    return best or {"distance": 0, "y": 0, "method": "none", "confidence": 0.0}
