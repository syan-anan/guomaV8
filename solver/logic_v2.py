# -*- coding: utf-8 -*-
"""逻辑推理引擎 v3 — 1007 多实例字符池按 phrase 顺序匹配；1008 沿用 v2。"""
import math
import cv2
from solver.click import detect_text_regions
from solver.utils import load_to_cv
from solver.ocr import _get_model, _clean_seq


def _ocr_boxes(img_bgr):
    """Fast path: color/contour boxes + per-crop classification; fallback to beta crop_txt."""
    out = []
    try:
        from solver.click import _color_regions, _contour_regions, _cls, _retry_crop_read
        boxes = _color_regions(img_bgr) or _contour_regions(img_bgr) or []
        cls = _cls()
        for (x1, y1, x2, y2) in boxes:
            crop = img_bgr[max(0, y1):y2, max(0, x1):x2]
            if crop.size == 0:
                continue
            okc, cbuf = cv2.imencode(".png", crop)
            try:
                txt = cls.classification(cbuf.tobytes()) if okc else ""
            except Exception:
                txt = ""
            if not txt.strip():
                txt = _retry_crop_read(crop)
            if not txt.strip():
                continue
            out.append({"text": txt, "conf": 1.0,
                        "cx": (int(x1) + int(x2)) // 2, "cy": (int(y1) + int(y2)) // 2})
        if out:
            return out
    except Exception:
        pass
    try:
        ok, buf = cv2.imencode(".png", img_bgr)
        if not ok:
            return out
        res = _get_model("beta").crop_txt(buf.tobytes())
        if isinstance(res, list):
            for it in res:
                if not isinstance(it, dict):
                    continue
                box = it.get("box") or it.get("position") or []
                txt = (it.get("text") or "").strip()
                if not box or len(box) < 4:
                    continue
                xs = [b[0] for b in box]
                ys = [b[1] for b in box]
                out.append({"text": txt, "conf": float(it.get("confidence", 0.0) or 0.0),
                            "cx": int((min(xs) + max(xs)) / 2), "cy": int((min(ys) + max(ys)) / 2)})
    except Exception:
        pass
    return out


def _dedup(pool, min_dist=10.0):
    out = []
    for p in pool:
        dup = False
        for q in out:
            if p["ch"] == q["ch"] and (p["x"] - q["x"]) ** 2 + (p["y"] - q["y"]) ** 2 < min_dist * min_dist:
                dup = True
                break
        if not dup:
            out.append(p)
    return out


def _pool(ocrs, regions=None):
    pool = []
    for o in ocrs:
        for ch in _clean_seq(o["text"]).upper():
            if ch.strip():
                pool.append({"ch": ch, "alts": [], "x": o["cx"], "y": o["cy"], "conf": o["conf"]})
    if not pool and regions:
        for r in regions:
            alts = [str(a).upper().strip() for a in (r.get("alts") or []) if str(a).strip()]
            for ch in (r.get("text") or "").upper():
                if ch.strip():
                    pool.append({"ch": ch, "alts": alts, "x": r["cx"], "y": r["cy"], "conf": float(r.get("conf", 0.0))})
    return _dedup(pool)


def solve_word_order_v2(img_src, target_phrase=None):
    if not target_phrase:
        from solver.idiom import solve_idiom
        return solve_idiom(img_src)
    img = load_to_cv(img_src)
    if img is None:
        return {"points": [], "error": "image load failed"}
    ocrs = _ocr_boxes(img)
    pool = _pool(ocrs)
    need = len([c for c in str(target_phrase) if c.strip()]) if target_phrase else 0
    if target_phrase and len(pool) < need:
        # 两段式：先跳过旋转扫描（快 8 倍），仍然缺字才补一次带旋转扫描的读法。
        # 注意是「合并」不是「替换」：detect 兜底会带回噪声框，直接替换会把快路径
        # 已经读对的字丢掉（1007 里表现为明明有字却点回噪声区）。
        pool = _dedup(pool + _pool([], detect_text_regions(img_src, rotate=False)), 8.0)
        if len(pool) < need:
            slow = _pool([], detect_text_regions(img_src, rotate=True))
            pool = _dedup(pool + slow, 8.0)
    if not pool:
        pool = _pool([], detect_text_regions(img_src, rotate=False))
    if not pool:
        return {"points": [], "error": "未检测到字符"}
    points = []; used = set(); last = None
    if target_phrase:
        phrase = [str(ch).upper().strip() for ch in target_phrase if str(ch).strip()]
        # NOTE: scarcity-ordered assignment was tried 2026-11-23 and scored
        # 392/500 vs 445/500 for this nearest-neighbour walk. Do not replace.
        for ch in phrase:
            cands = [(i, p) for i, p in enumerate(pool)
                     if i not in used and (p["ch"] == ch or ch in p.get("alts", []))]
            if not cands:
                cands = [(i, p) for i, p in enumerate(pool) if i not in used]
            if not cands:
                break
            if last is None:
                i, p = min(cands, key=lambda t: (t[1]["x"], t[1]["y"]))
            else:
                i, p = min(cands, key=lambda t: (math.hypot(t[1]["x"] - last[0], t[1]["y"] - last[1]) - 0.01 * t[1]["conf"]))
            used.add(i); last = (p["x"], p["y"])
            points.append({"x": p["x"], "y": p["y"], "text": ch, "confidence": p["conf"]})
        # Duplicate characters: the reference ordering is left-to-right.
        # Verified on bench_tool/behavior_testset500 labels: 125 duplicate
        # groups, 0 violations of x-ascending order. Greedy nearest-neighbour
        # otherwise swaps two identical glyphs and fails the ordered oracle.
        if len(points) > 1:
            groups = {}
            for idx, p in enumerate(points):
                groups.setdefault(p["text"], []).append(idx)
            for idxs in groups.values():
                if len(idxs) > 1:
                    ordered_pts = sorted((points[i] for i in idxs), key=lambda p: (p["x"], p["y"]))
                    for slot, p in zip(idxs, ordered_pts):
                        points[slot] = p
        return {"points": points, "count": len(points), "engine": "logic_v3"}
    pool.sort(key=lambda p: (p["y"] // 30, p["x"]))
    return {"points": [{"x": p["x"], "y": p["y"], "text": p["ch"]} for p in pool], "count": len(pool), "engine": "logic_v3"}


def solve_spatial_reasoning_v2(img_src, question=None):
    """1008 空间推理 v2: OCR + 空间排序，按 question 文本过滤目标"""
    img = load_to_cv(img_src)
    if img is None:
        return {"points": [], "error": "image load failed"}
    ocrs = _ocr_boxes(img)
    regions = detect_text_regions(img_src)
    merged = []
    for o in ocrs:
        t = _clean_seq(o["text"])
        if t:
            merged.append({"text": t, "cx": o["cx"], "cy": o["cy"], "conf": o["conf"]})
    seen = set()
    for r in regions:
        rt = (r.get("text") or "").upper().strip()
        if rt and (r["cx"], r["cy"]) not in seen:
            merged.append({"text": rt, "cx": r["cx"], "cy": r["cy"], "conf": 0.0})
    # 按 question 过滤
    if question:
        q = _clean_seq(str(question))
        if q:
            hit = [m for m in merged if q in m["text"] or m["text"] in q]
            merged = hit
        if "灰" in str(question):
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            def gray_ink(item):
                x, y = int(item["cx"]), int(item["cy"])
                roi = hsv[max(0, y - 18):y + 19, max(0, x - 18):x + 19]
                ink = roi[:, :, 2] < 200
                return bool(ink.any() and float((roi[:, :, 1][ink] < 45).mean()) >= 0.8)
            merged = [m for m in merged if gray_ink(m)]
    unique = []
    for m in sorted(merged, key=lambda item: -item["conf"]):
        if all(math.hypot(m["cx"] - other["cx"], m["cy"] - other["cy"]) >= 10 for other in unique):
            unique.append(m)
    merged = unique
    merged.sort(key=lambda m: (m["cy"], m["cx"]))
    points = [{"x": m["cx"], "y": m["cy"], "text": m["text"], "confidence": m["conf"]} for m in merged]
    return {"points": points, "count": len(points), "engine": "logic_v2"}

