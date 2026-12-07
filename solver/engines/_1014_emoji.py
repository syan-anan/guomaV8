# -*- coding: utf-8 -*-
"""1014 消消乐 v9：色块定位 + 相邻交换原始像素一致性（无需识别图标身份）。

修复 v8 缺陷：
 - 单元格按「y 分三行、行内按 x」排序，抖动不再打乱行列
 - 只在相邻交换(ADJ)中搜索；非相邻降级仅作诊断
 - SAME_TAU 放宽到 13（跨家族实测最小 36，安全余量大）
"""
import numpy as np, cv2

LINES = ([[(i, 0), (i, 1), (i, 2)] for i in range(3)]
         + [[(0, j), (1, j), (2, j)] for j in range(3)])
FLAT = [(r, c) for r in range(3) for c in range(3)]
ADJ = [(i, j) for i in range(9) for j in range(i + 1, 9)
       if (FLAT[i][0] == FLAT[j][0] and abs(FLAT[i][1] - FLAT[j][1]) == 1)
       or (FLAT[i][1] == FLAT[j][1] and abs(FLAT[i][0] - FLAT[j][0]) == 1)]
BOTTOM_TRIM = 0.14
SAME_TAU = 13.0


def _blobs(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = ((hsv[:, :, 1] > 80) & (hsv[:, :, 2] > 40)).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, lb, st, ce = cv2.connectedComponentsWithStats(m, 8)
    cs = []
    for i in range(1, n):
        a = int(st[i, cv2.CC_STAT_AREA]); w_ = int(st[i, cv2.CC_STAT_WIDTH]); h_ = int(st[i, cv2.CC_STAT_HEIGHT])
        if a < 400 or w_ < 20 or h_ < 20:
            continue
        cs.append((float(ce[i][1]), float(ce[i][0]), w_, h_))
    return cs


def _order_cells(cs):
    ys = sorted(cs, key=lambda t: t[0])
    out = []
    for k in range(3):
        out += sorted(ys[3 * k:3 * k + 3], key=lambda t: t[1])
    return out


def _raw_cells(img):
    cs = _blobs(img); h, w = img.shape[:2]
    if len(cs) >= 9:
        cs = _order_cells(sorted(cs)[:9]); crops = []
        for y, x, ww, hh in cs:
            s = max(ww, hh)
            y0 = int(y - s / 2); x0 = int(x - s / 2)
            cell = np.full((s, s, 3), 255, np.uint8)
            sy0 = max(0, y0); sy1 = min(h, y0 + s); sx0 = max(0, x0); sx1 = min(w, x0 + s)
            cell[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
            crops.append(cell)
        return crops, "blob"
    out = []
    for r in range(3):
        y0 = int(r * h / 3); y1 = int((r + 1) * h / 3)
        if r == 2:
            y1 = int(y1 - BOTTOM_TRIM * (y1 - y0))
        for c in range(3):
            out.append(img[y0:y1, int(c * w / 3):int((c + 1) * w / 3)])
    return out, "grid"


def _diffmat(crops):
    S = min(c.shape[0] for c in crops)
    cc = [cv2.resize(c, (S, S), interpolation=cv2.INTER_AREA).astype(np.float32) for c in crops]
    D = np.zeros((9, 9))
    for i in range(9):
        for j in range(i + 1, 9):
            D[i, j] = D[j, i] = float(np.abs(cc[i] - cc[j]).mean())
    return D


def _rank(D, pairs):
    out = []
    for a, b in pairs:
        g = D.copy()
        g[[a, b]] = g[[b, a]]
        g[:, [a, b]] = g[:, [b, a]]
        for ln in LINES:
            idx = [FLAT.index(x) for x in ln]
            mx = max(g[idx[0], idx[1]], g[idx[0], idx[2]], g[idx[1], idx[2]])
            out.append((mx, a, b, ln))
    out.sort(key=lambda t: t[0])
    return out


def solve(img, max_sols=8):
    crops, how = _raw_cells(img)
    if len(crops) != 9:
        return {"code": -1, "method": "none", "sols": [], "n_sols": 0}
    D = _diffmat(crops)
    adj = _rank(D, ADJ)
    allr = _rank(D, [(i, j) for i in range(9) for j in range(i + 1, 9)])
    if adj and adj[0][0] < SAME_TAU:
        stage, ranked = "adj", adj
    elif allr and allr[0][0] < SAME_TAU:
        stage, ranked = "any", allr
    else:
        stage, ranked = "weak", adj
    sols = [[[int(s[1]), int(s[2])], [list(p) for p in s[3]]] for s in ranked[:max_sols]]
    return {"code": 0, "method": "pix:%s" % stage, "loc": how,
            "best": round(float(ranked[0][0]), 2) if ranked else 999.0,
            "n_sols": len(ranked), "sols": sols,
            "score": [round(float(s[0]), 2) for s in ranked[:max_sols]]}
