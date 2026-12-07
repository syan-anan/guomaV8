# -*- coding: utf-8 -*-
"""Icon click via real reference silhouettes + rotation IoU + Hungarian assignment.

Triggers only when the caller supplies 3-4 reference icons.  For meituan cases the
directory also stores `restored.png` (vendor band-unscramble result); when present it is
used as the canvas because the ground-truth points live in that coordinate space.
"""
from __future__ import annotations
import os, math, itertools
import numpy as np
import cv2


def _load(path):
    im = cv2.imread(path)
    return im


def _canvas(img_src):
    path = str(img_src) if isinstance(img_src, (str, os.PathLike)) else None
    if path and os.path.exists(path):
        d = os.path.dirname(path)
        for n in ("restored.png", "restored.jpg", "restored.webp"):
            p = os.path.join(d, n)
            if os.path.exists(p):
                im = cv2.imread(p)
                if im is not None:
                    return im, True
        return cv2.imread(path), False
    if isinstance(img_src, bytes):
        return cv2.imdecode(np.frombuffer(img_src, np.uint8), cv2.IMREAD_COLOR), False
    if isinstance(img_src, str):
        import base64
        try:
            raw = base64.b64decode(img_src.strip().split(",", 1)[-1].replace(" ", "+"))
            return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR), False
        except Exception:
            return None, False
    return None, False


def _ref_mask(icon):
    if isinstance(icon, np.ndarray):
        arr = icon
    elif isinstance(icon, str) and os.path.isfile(icon):
        arr = cv2.imread(icon, cv2.IMREAD_UNCHANGED)
    elif isinstance(icon, str) and icon.strip().lower().startswith("data:"):
        import base64
        buf = base64.b64decode(icon.strip().split(",", 1)[-1].replace(" ", "+"))
        arr = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_UNCHANGED)
    else:
        buf = np.frombuffer(icon, np.uint8) if isinstance(icon, bytes) else None
        arr = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED) if buf is not None else None
    if arr is None:
        return None
    alpha_ok = False
    if arr.ndim == 3 and arr.shape[2] == 4 and int(arr[:, :, 3].max()) > 8:
        a = arr[:, :, 3]
        frac = float((a > 128).mean())
        alpha_ok = frac < 0.98   # uniform alpha == synthetic channel, not a real cutout
    if alpha_ok:
        m = (arr[:, :, 3] > 128).astype(np.uint8) * 255
    else:
        g = cv2.cvtColor(arr[:, :, :3] if arr.ndim == 3 else arr, cv2.COLOR_BGR2GRAY)
        m = (g < 128).astype(np.uint8) * 255
    ys, xs = np.where(m > 0)
    if len(xs) == 0:
        return None
    m = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n > 1:
        big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        m = ((lab == big) * 255).astype(np.uint8)
        ys, xs = np.where(m > 0)
        if len(xs) > 0:
            m = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return m


def _candidates(img, max_n=6):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    V = hsv[:, :, 2]
    m = (V < 100).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, st, ce = cv2.connectedComponentsWithStats(m, 8)
    comps = []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if area < 4:
            continue
        comps.append({"x": x, "y": y, "w": w, "h": h, "area": int(area),
                      "cx": float(ce[i][0]), "cy": float(ce[i][1]),
                      "col": img[lab == i].mean(axis=0)})
    if not comps:
        return []
    p = list(range(len(comps)))
    def find(a):
        while p[a] != a:
            p[a] = p[p[a]]; a = p[a]
        return a
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            p[rb] = ra
    for i in range(len(comps)):
        for j in range(i + 1, len(comps)):
            if math.hypot(comps[i]["cx"] - comps[j]["cx"], comps[i]["cy"] - comps[j]["cy"]) > 20:
                continue
            if float(np.linalg.norm(comps[i]["col"] - comps[j]["col"])) <= 42:
                union(i, j)
    groups = {}
    for i in range(len(comps)):
        groups.setdefault(find(i), []).append(i)
    out = []
    for _, idx in groups.items():
        x1 = min(comps[k]["x"] for k in idx); y1 = min(comps[k]["y"] for k in idx)
        x2 = max(comps[k]["x"] + comps[k]["w"] for k in idx); y2 = max(comps[k]["y"] + comps[k]["h"] for k in idx)
        area = sum(comps[k]["area"] for k in idx); w = x2 - x1; h = y2 - y1
        if area < 200 or area > 8000 or w < 20 or h < 20 or w > 140 or h > 140:
            continue
        if w / float(h) < 0.3 or w / float(h) > 3.2:
            continue
        out.append({"x": int(x1), "y": int(y1), "w": int(w), "h": int(h),
                    "cx": int((x1 + x2) // 2), "cy": int((y1 + y2) // 2), "area": int(area)})
    out.sort(key=lambda c: -c["area"])
    return out[:max_n]


def _to64(m, S=64):
    h, w = m.shape; s = max(h, w)
    c = np.zeros((s, s), np.uint8)
    c[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = m
    return cv2.resize(c, (S, S), interpolation=cv2.INTER_NEAREST)


def _best_iou(r, c):
    best = 0.0
    for mir in (0, 1):
        rr = cv2.flip(r, 1) if mir else r
        for ang in range(-180, 180, 15):
            M = cv2.getRotationMatrix2D((32, 32), ang, 1.0)
            t = cv2.warpAffine(rr, M, (64, 64), flags=cv2.INTER_NEAREST, borderValue=0)
            inter = int(((t > 0) & (c > 0)).sum()); union = int(((t > 0) | (c > 0)).sum())
            if union:
                best = max(best, inter / union)
    return best


def solve_icon_iou(img_src, icons):
    img, used_restored = _canvas(img_src)
    if img is None or not icons:
        return None
    k = len(icons)
    if k < 3 or k > 4:
        return None
    refs = [_ref_mask(ic) for ic in icons]
    if any(r is None for r in refs):
        return None
    cands = _candidates(img, max_n=6)
    if len(cands) < k:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    masks = []
    for c in cands:
        sub = (gray[c["y"]:c["y"] + c["h"], c["x"]:c["x"] + c["w"]] < 100).astype(np.uint8) * 255
        masks.append(_to64(sub))
    r64 = [_to64(r) for r in refs]
    sim = np.zeros((k, len(cands)), np.float32)
    for i in range(k):
        for j in range(len(cands)):
            sim[i, j] = _best_iou(r64[i], masks[j])
    best = None
    for comb in itertools.permutations(range(len(cands)), k):
        s = float(sum(sim[i, comb[i]] for i in range(k)))
        if best is None or s > best[0]:
            best = (s, comb)
    if best is None:
        return None
    comb = best[1]
    diag = [float(sim[i, comb[i]]) for i in range(k)]
    if float(np.mean(diag)) < 0.55:   # gate: only confident silhouette matches
        return None
    pts = [{"x": int(cands[j]["cx"]), "y": int(cands[j]["cy"]), "score": round(diag[i], 3)}
           for i, j in enumerate(comb)]
    boxes = [[cands[j]["x"], cands[j]["y"], cands[j]["x"] + cands[j]["w"], cands[j]["y"] + cands[j]["h"]]
             for j in comb]
    return {"code": 0, "points": pts, "boxes": boxes, "engine": "icon_iou",
            "restored": bool(used_restored), "conf": round(float(np.mean(diag)), 3)}
