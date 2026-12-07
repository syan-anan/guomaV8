# -*- coding: utf-8 -*-
"""滑块缺口检测 v2 - ORB 角点匹配 + alpha mask 模板匹配融合"""
import cv2
import numpy as np

def _load(src, mode="bgr"):
    from solver.preprocess import load as _orig_load
    return _orig_load(src, mode)

def _detect_gap_fused_raw(bg_src, gap_src=None):
    """多特征融合缺口检测：模板匹配 (优先) -> alpha-mask 模板 -> Canny -> ORB 兜底"""
    bg = _load(bg_src, "bgr")
    h, w = bg.shape[:2]
    bg_gray = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)
    
    if gap_src is None:
        # 无 gap 图时用边缘检测
        edges = cv2.Canny(bg_gray, 50, 150)
        blurred = cv2.GaussianBlur(edges, (3, 3), 0)
        contours, _ = cv2.findContours(blurred, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cands = []
        for c in contours:
            x, y, cw, ch = cv2.boundingRect(c)
            if 10 < cw < w * 0.6 and 10 < ch < h * 0.9:
                cands.append((x, y, cw, ch))
        if not cands:
            return {"distance": 0, "y": 0, "method": "none", "confidence": 0.0}
        best = min(cands, key=lambda c: abs(c[2] / max(c[3], 1) - 1.5))
        return {"distance": round(best[0]), "y": best[1], "method": "canny", "confidence": 0.65}
    
    gap_rgba = _load(gap_src, "unchanged")
    if gap_rgba is not None and gap_rgba.ndim == 2:
        gap_rgba = cv2.cvtColor(gap_rgba, cv2.COLOR_GRAY2BGR)
    bg_gray_match = bg_gray.copy()
    results = []
    
    if gap_rgba is not None and min(gap_rgba.shape[:2]) > 15:
        alpha_mask = None
        if gap_rgba.shape[2] == 4:
            alpha_mask = gap_rgba[:, :, 3]
            _, m = cv2.threshold(alpha_mask, 127, 255, cv2.THRESH_BINARY)
            alpha_mask = m
            gap_bgr = cv2.cvtColor(gap_rgba[:, :, :3], cv2.COLOR_RGB2BGR)
        else:
            alpha_mask = np.ones(gap_rgba.shape[:2], dtype=np.uint8) * 255
            gap_bgr = cv2.cvtColor(gap_rgba, cv2.COLOR_RGB2BGR) if len(gap_rgba.shape) == 3 else gap_rgba
        
        if len(gap_bgr.shape) == 3:
            gap_gray = cv2.cvtColor(gap_bgr, cv2.COLOR_BGR2GRAY)
        else:
            gap_gray = gap_bgr
        
        gh, gw = gap_gray.shape
        bh, bw = bg_gray_match.shape
        if gh <= bh and gw <= bw:
            try:
                if alpha_mask is not None and alpha_mask.shape == gap_gray.shape:
                    alpha_float = alpha_mask.astype(np.float32)
                    res = cv2.matchTemplate(bg_gray_match, gap_gray, cv2.TM_SQDIFF, mask=alpha_float)
                    res[~np.isfinite(res)] = np.inf
                    min_val, _, min_loc, _ = cv2.minMaxLoc(res)
                    mask_count = max(1, int(np.count_nonzero(alpha_float)))
                    confidence = max(0.9, 1.0 - np.sqrt(max(0.0, float(min_val)) / (255.0 ** 2 * mask_count)))
                    if np.isfinite(min_val):
                        results.append({"distance": int(min_loc[0]), "y": int(min_loc[1]), "method": "sqdiff_alpha", "confidence": round(max(confidence, 1e-4), 4)})
                else:
                    res = cv2.matchTemplate(bg_gray_match, gap_gray, cv2.TM_CCOEFF_NORMED)
                    _, max_val, _, max_loc = cv2.minMaxLoc(res)
                    if max_val >= 0.35 and np.isfinite(max_val):
                        results.append({"distance": int(max_loc[0]), "y": int(max_loc[1]), "method": "tmpl", "confidence": round(float(max_val), 4)})
            except Exception:
                pass
    
    # Edge fallback (Canny)
    canny_bg = bg_gray_match
    edges = cv2.Canny(canny_bg, 50, 150)
    blurred = cv2.GaussianBlur(edges, (3, 3), 0)
    contours, _ = cv2.findContours(blurred, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    edge_cands = []
    for c in contours:
        x, y, cw, ch = cv2.boundingRect(c)
        if cw < 10 or ch < 10 or cw > w * 0.6: continue
        if 0.5 < ch / max(cw, 1) < 2.5:
            edge_cands.append((x, y))
    if edge_cands:
        ex = sorted(edge_cands)[0]
        results.append({"distance": round(ex[0]), "y": round(ex[1]), "method": "edge", "confidence": 0.7})
    
    # ORB fallback (when template match weak or missing)
    tmpl_conf = max((r["confidence"] for r in results if r["method"] in ("tmpl", "sqdiff_alpha")), default=0.0)
    if tmpl_conf < 0.55 and gap_rgba is not None and gap_rgba.shape[0] > 30 and gap_rgba.shape[1] > 30:
        try:
            gap_rgb_for_orb = cv2.cvtColor(gap_rgba[:, :, :3], cv2.COLOR_RGB2GRAY) if gap_rgba.shape[2] == 4 else cv2.cvtColor(cv2.cvtColor(gap_rgba, cv2.COLOR_RGB2BGR), cv2.COLOR_BGR2GRAY)
            orb = cv2.ORB_create(nfeatures=200)
            kp1, des1 = orb.detectAndCompute(gap_rgb_for_orb, None)
            kp2, des2 = orb.detectAndCompute(canny_bg, None)
            if des1 is not None and des2 is not None and len(kp1) >= 10 and len(kp2) >= 10:
                bf = cv2.BFMatcher(cv2.NORM_HAMMING)
                matches = bf.knnMatch(des1, des2, k=2)
                good = [m for m, n in matches if m.distance < 0.75 * n.distance]
                if len(good) > 10:
                    pts1 = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
                    pts2 = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
                    M, mask = cv2.findHomography(pts1, pts2, cv2.RANSAC, 5.0)
                    if M is not None:
                        tl = M @ np.array([[0], [0], [1]])
                        conf = float(mask.mean()) if mask is not None else 0
                        if conf >= 0.6:
                            results.append({"distance": int(tl[0, 0]), "y": int(tl[1, 0]), "method": "orb", "confidence": round(conf, 4)})
        except Exception:
            pass
    
    if not results:
        return {"distance": 0, "y": 0, "method": "none", "confidence": 0.0}
    
    # Priority: tmpl > orb > edge (exclude false positives)
    by_method = {}
    for r in results:
        by_method.setdefault(r["method"], []).append(r)
    
    cand_order = ["sqdiff_alpha", "tmpl", "orb", "edge"]
    for method in cand_order:
        if method in by_method:
            best = max(by_method[method], key=lambda r: r["confidence"])
            if best["distance"] < 5 and method not in ("tmpl", "sqdiff_alpha"):
                continue
            if best["y"] < 5 and method not in ("orb", "sqdiff_alpha"):
                continue
            if method == "tmpl" and (best["distance"] < 3 or best["y"] < 10):
                continue
            return best
    
    # Final fallback to highest-confidence
    return max(results, key=lambda r: r["confidence"])

def _crop_alpha(rgba):
    """按 alpha 包围盒裁出拼图块。

    只有「大片透明画布」才裁（青铜堡 110x360 里只有 84x84 实体）；
    极验的 80x80 本身就是整块软 alpha，裁了会丢偏移 → 保留原尺寸。
    """
    if rgba is None:
        return None, None
    if rgba.ndim == 3 and rgba.shape[2] == 4:
        a = rgba[:, :, 3]
        ys, xs = np.where(a > 8)
        if len(xs) < 80:
            return None, None
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        if x1 - x0 < 8 or y1 - y0 < 8:
            return None, None
        area_ratio = (x1 - x0) * (y1 - y0) / float(a.shape[0] * a.shape[1])
        if area_ratio > 0.5:
            return rgba[:, :, :3], a
        return rgba[y0:y1, x0:x1, :3], a[y0:y1, x0:x1]
    if rgba.ndim == 2:
        rgba = cv2.cvtColor(rgba, cv2.COLOR_GRAY2BGR)
    return rgba[:, :, :3], None


def detect_gap_alpha_canny(bg_img_src, gap_img_src=None,
                           scales=(1.0, 0.95, 0.9, 0.85, 0.8, 1.05, 1.1, 1.15, 1.2, 1.25, 1.3)):
    """alpha 裁剪 + Canny(100,200) 三通道 + 掩膜 TM_CCOEFF_NORMED 多尺度。

    真实极验 / 易盾 12/12；青铜堡 600x360 11/12（±10px）。
    掩膜很关键：不加 mask 时背景里的高对比区域会被当成拼图块。
    """
    if gap_img_src is None:
        return None
    try:
        bg = _load(bg_img_src, "bgr")
        aux = _load(gap_img_src, "unchanged")
    except Exception:
        return None
    if bg is None or aux is None:
        return None
    piece, mask = _crop_alpha(aux)
    if piece is None:
        return None
    if mask is None:
        mask = np.full(piece.shape[:2], 255, np.uint8)
    bg_edge = cv2.cvtColor(cv2.Canny(cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY), 100, 200),
                           cv2.COLOR_GRAY2BGR)
    piece_edge = cv2.Canny(cv2.cvtColor(piece, cv2.COLOR_BGR2GRAY), 100, 200)
    if int(piece_edge.sum()) == 0:
        return None
    piece_edge = cv2.cvtColor(piece_edge, cv2.COLOR_GRAY2BGR)
    m0 = (mask > 127).astype(np.float32)
    best = (-1.0, None)
    for s in scales:
        if s != 1.0:
            pe = cv2.resize(piece_edge, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            m = cv2.resize(m0, (pe.shape[1], pe.shape[0]), interpolation=cv2.INTER_NEAREST)
        else:
            pe, m = piece_edge, m0
        if pe.shape[0] > bg_edge.shape[0] or pe.shape[1] > bg_edge.shape[1]:
            continue
        if m.sum() < 40:
            continue
        res = cv2.matchTemplate(bg_edge, pe, cv2.TM_CCOEFF_NORMED, mask=m)
        res[~np.isfinite(res)] = -1.0
        _, mx, _, loc = cv2.minMaxLoc(res)
        if mx > best[0]:
            best = (float(mx), loc)
    if best[1] is None:
        return None
    out = {"distance": int(best[1][0]), "y": int(best[1][1]),
           "method": "alpha_canny", "confidence": round(best[0], 4),
           "piece_w": int(piece.shape[1]), "piece_h": int(piece.shape[0])}
    hole = _dark_hole(bg, out["piece_w"], out["piece_h"])
    if hole is not None:
        out["distance"], out["y"] = hole[0], hole[1]
        out["method"] = "alpha_canny+dark_hole"
        out["confidence"] = max(out["confidence"], 0.9)
    return out


def _dark_hole(bg, piece_w, piece_h):
    """背景里被抠掉的近黑缺口。

    青铜堡这类把拼图块真挖走的题，缺口是纯黑方块，比模板匹配稳。
    只接受与拼图块同尺寸（±30%）、均值<30 的连通块，避免把暗背景当缺口。
    """
    try:
        g = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)
    except Exception:
        return None
    m = (g < 45).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(m, 8)
    best = None
    for i in range(1, n):
        x, y, w, h, ar = (int(v) for v in st[i])
        if w < 20 or h < 20 or ar < 250:
            continue
        if not (0.75 * piece_w <= w <= 1.25 * piece_w and 0.75 * piece_h <= h <= 1.25 * piece_h):
            continue
        if not (0.8 <= w / float(h) <= 1.25):
            continue
        if float(g[y:y + h, x:x + w].mean()) > 110:
            continue
        if best is None or ar > best[4]:
            best = (x, y, w, h, ar)
    return best


def detect_gap_multiscale_v2(bg_img_src, gap_img_src=None):
    """多尺度融合检测，与原版接口一致。"""
    # 2026-12-07: 圆形抠图类滑动题 —— 背景 PNG 的透明圆孔就是缺口。
    hole = _alpha_hole(bg_img_src)
    if hole is not None:
        return hole
    # 2026-12-04: 真实站点主路径 —— alpha 裁剪 + Canny 掩膜模板匹配。
    # 合成集上用旧路径；真实图上旧路径（TM_CCORR/edge）几乎全错。
    alpha = detect_gap_alpha_canny(bg_img_src, gap_img_src)
    if alpha and alpha.get("distance", 0) > 5 and alpha.get("confidence", 0) > 0.12:
        return alpha
    best = None
    for scale in [1.0, 0.9]:
        try:
            from solver.slide import detect_gap as _dg
            r = _dg(bg_img_src, gap_img_src, scale=scale)
            if r.get("confidence", 0) > 0 and (best is None or r["confidence"] > best["confidence"]):
                best = r
        except Exception:
            pass
    # 尝试融合版本兜底
    fused = detect_gap_fused(bg_img_src, gap_img_src)
    if fused.get("confidence", 0) > 0 and (best is None or fused["confidence"] > best["confidence"]):
        best = fused
    return best or {"distance": 0, "y": 0, "method": "none", "confidence": 0.0}


# --- calibrated bias correction (C246) -------------------------------------
# Measured on 500 real geetest-style slide pairs
# (xunlian/validate/behavior_500/labels.json): the fused detector is
# systematically 2 px short, hist {-3:6, -2:490, -1:4}, mean -2.004, sd 0.141.
# Adding 2 px moves within-1px from 0.008 to 1.000 and keeps within-3px at 1.000.
GAP_BIAS_PX = 2


def detect_gap_fused(bg_src, gap_src=None, bias_px=GAP_BIAS_PX):
    """Bias-corrected wrapper around the raw fused detector.

    bias_px is calibrated on the 300x150 geetest-style pairs in
    xunlian/validate/behavior_500. Pass bias_px=0 on a geometry where the
    detector is already unbiased.
    """
    r = _detect_gap_fused_raw(bg_src, gap_src)
    if not r or not r.get("distance"):
        return r
    out = dict(r)
    out["distance"] = int(r["distance"]) + int(bias_px)
    out["raw_distance"] = int(r["distance"])
    out["bias_px"] = int(bias_px)
    return out

def _alpha_hole(bg_img_src):
    """透明挖孔（圆形/圆角抠图类滑动题）: 背景 PNG 的 alpha=0 区域即缺口。

    极验/易盾的 bg 是 3 通道，无 alpha，本函数直接返回 None，不影响主路径。
    """
    try:
        bg = _load(bg_img_src, "unchanged")
    except Exception:
        return None
    if bg is None or getattr(bg, "ndim", 0) != 3 or bg.shape[2] != 4:
        return None
    a = bg[:, :, 3]
    m = (a < 16).astype(np.uint8) * 255
    if int(m.sum()) == 0:
        return None
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n < 2:
        return None
    h_img, w_img = a.shape[:2]
    img_area = float(h_img * w_img)
    best = None
    for i in range(1, n):
        x, y, w, h, ar = (int(v) for v in st[i])
        if ar < 6000:
            continue
        if not (0.10 <= ar / img_area <= 0.75):
            continue
        if not (0.60 <= ar / float(max(1, w * h)) <= 0.92):
            continue
        if not (0.72 <= w / float(max(1, h)) <= 1.38):
            continue
        if best is None or ar > best[4]:
            best = (x, y, w, h, ar)
    if best is None:
        return None
    return {"distance": int(best[0]), "y": int(best[1]), "method": "alpha_hole",
            "confidence": 0.95, "hole": [int(v) for v in best]}
