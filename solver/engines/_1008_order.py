# -*- coding: utf-8 -*-
"""1008 三代空间推理 — 连线顺序引擎。

画面构成：
- 若干高饱和彩色图形（三角/方形/圆/五边形），每个一个节点
- 一条细白折线按真实点击顺序串起所有节点
- 折线在每个「到达点」画一个半径 4 的白色圆点，**起点不画点**

解法：
1. HSV 高饱和 + 高亮 = 图形填充；白色高亮 = 折线
2. 填充连通域按 30px 聚类（折线会把图形切成两半），bbox 中心当节点
3. 节点两两沿直线采样白色覆盖率，构造完全图
4. 起点 = 圆心白像素最少的节点（没有圆点）
5. 起点固定后穷举剩余排列（n<=6），取边覆盖率之和最大的哈密顿路径

拿不到折线或节点<2 时返回 None，由 registry 回退到 row-major 排序。
"""
from __future__ import annotations

import itertools

import cv2
import numpy as np

from solver.utils import load_to_cv

WIN = 2.0  # 严格半窗
WIN_RETRY = 4.0  # 弱边重采样半窗


def _white_mask(bgr, scale=1.0):
    b, g, r = cv2.split(bgr)
    m = ((b >= 220) & (g >= 220) & (r >= 220)).astype(np.uint8)
    k = 3 if scale <= 1.6 else 5
    return cv2.dilate(m, np.ones((k, k), np.uint8))


def _shape_nodes(bgr, scale=1.0):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    S = hsv[:, :, 1].astype(np.int32)
    V = hsv[:, :, 2].astype(np.int32)
    m = ((S >= 80) & (V >= 195)).astype(np.uint8)
    n, _, stats, cent = cv2.connectedComponentsWithStats(m, 8)
    frags = []
    for i in range(1, n):
        a = int(stats[i, cv2.CC_STAT_AREA])
        if a < max(40, int(60 * scale * scale)):
            continue
        x, y = int(stats[i, 0]), int(stats[i, 1])
        w, h = int(stats[i, 2]), int(stats[i, 3])
        frags.append({"cx": float(cent[i][0]), "cy": float(cent[i][1]), "a": a,
                      "x0": x, "y0": y, "x1": x + w, "y1": y + h})
    frags.sort(key=lambda t: -t["a"])

    merge_r2 = (30.0 * scale) ** 2
    clusters = []
    for f in frags:
        hit = None
        for c in clusters:
            if (c["cx"] - f["cx"]) ** 2 + (c["cy"] - f["cy"]) ** 2 <= merge_r2:
                hit = c
                break
        if hit is None:
            clusters.append(dict(f))
            continue
        k = hit["a"] + f["a"]
        hit["cx"] = (hit["cx"] * hit["a"] + f["cx"] * f["a"]) / k
        hit["cy"] = (hit["cy"] * hit["a"] + f["cy"] * f["a"]) / k
        hit["a"] = k
        hit["x0"] = min(hit["x0"], f["x0"])
        hit["y0"] = min(hit["y0"], f["y0"])
        hit["x1"] = max(hit["x1"], f["x1"])
        hit["y1"] = max(hit["y1"], f["y1"])

    min_area = max(150, int(250 * scale * scale))
    return [{"x": (c["x0"] + c["x1"]) / 2.0, "y": (c["y0"] + c["y1"]) / 2.0}
            for c in clusters if c["a"] >= min_area]


def _coverage(wm, p, q, win=2.0, skip=8.0):
    x1, y1, x2, y2 = p["x"], p["y"], q["x"], q["y"]
    length = float(np.hypot(x2 - x1, y2 - y1))
    if length < 1.0:
        return 0.0
    steps = max(8, int(length))
    ok = tot = 0
    for k in range(steps + 1):
        t = k / steps
        if min(t, 1.0 - t) * length < skip:
            continue
        x = int(round(x1 + (x2 - x1) * t))
        y = int(round(y1 + (y2 - y1) * t))
        r = int(win) + 1
        tot += 1
        ok += int(wm[max(0, y - r + 1):y + r, max(0, x - r + 1):x + r].any())
    return ok / max(1, tot)


def _dot_ink(wm, p, r=4):
    x, y = int(p["x"]), int(p["y"])
    return int(wm[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1].sum())


def solve_order(img_src, max_nodes=6):
    """返回 {"points": [...按点击顺序...], "count": n, "engine": "1008_order"} 或 None。"""
    img = load_to_cv(img_src)
    if img is None:
        return None
    scale = max(0.6, min(2.5, min(img.shape[:2]) / 200.0))
    wm = _white_mask(img, scale)
    nodes = _shape_nodes(img, scale)
    n = len(nodes)
    if n < 2 or n > max_nodes:
        return None

    def build(win):
        c = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                c[i][j] = c[j][i] = _coverage(wm, nodes[i], nodes[j],
                                              win=win * scale, skip=8 * scale)
        return c

    def pick_path(cov, start, rest):
        bs, bp = -1.0, [start] + rest
        for perm in itertools.permutations(rest):
            path = (start,) + perm
            sc = sum(cov[path[k]][path[k + 1]] for k in range(n - 1))
            if sc > bs + 1e-9:
                bs, bp = sc, list(path)
        return bs, bp

    cov = build(WIN)
    if max(max(row) for row in cov) < 0.6:
        return None  # 没有折线，交给 row-major 回退

    dots = [_dot_ink(wm, p, r=max(3, int(round(4 * scale)))) for p in nodes]
    start = min(range(n), key=lambda i: dots[i])
    rest = [i for i in range(n) if i != start]

    best_score, best_path = pick_path(cov, start, rest)
    # 弱边重采样：bbox 中心与真实圆心有几像素偏差时，严格的 2px 半窗会漏采样，
    # 表现为最优路径里有一条边覆盖率明显偏低。只对这种行用更宽的窗口重算一次。
    min_edge = min(cov[best_path[k]][best_path[k + 1]] for k in range(n - 1))
    if min_edge < 0.9:
        cov2 = build(WIN_RETRY)
        s2, p2 = pick_path(cov2, start, rest)
        if s2 > best_score + 1e-9:
            best_score, best_path = s2, p2

    points = [{"x": round(nodes[i]["x"], 1), "y": round(nodes[i]["y"], 1)} for i in best_path]
    return {"points": points, "count": len(points), "engine": "1008_order",
            "score": round(best_score / max(1, n - 1), 3)}
