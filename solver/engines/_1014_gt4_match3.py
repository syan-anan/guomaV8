# -*- coding: utf-8 -*-
"""1014 极验四代「消消乐」。

规则（来自 GT4 match 题型逆向笔记）：3×3 矩阵里存在唯一一对相邻格子，
交换后某一行或某一列三个相同。特征是：某行/列里恰好两个相同、一个不同，
不同的那个的上下（列）/左右（行）邻居就是应交换的目标。

两种入口：
- solve_from_ques(ques)：直接吃 load 接口返回的 ques（3×3 类型编号），纯计算
- solve_from_image(img)：把整图切 3×3，按格子外观聚类出类型矩阵再套同一套规则
"""
from __future__ import annotations

import itertools
import json


def _norm_grid(ques):
    g = [list(r) for r in ques]
    if len(g) != 3 or any(len(r) != 3 for r in g):
        return None
    return g


def _line_at(g, r, c, dr, dc):
    return [g[r][c], g[r + dr][c + dc], g[r + 2 * dr][c + 2 * dc]]


def _winner(g):
    """返回 (kind, index) —— 有整行/整列相同时给出行/列号。"""
    for r in range(3):
        if g[r][0] == g[r][1] == g[r][2]:
            return ("row", r)
    for c in range(3):
        if g[0][c] == g[1][c] == g[2][c]:
            return ("col", c)
    return None


def solve_from_ques(ques):
    g = _norm_grid(ques)
    if g is None:
        return {"error": "ques must be 3x3"}
    if _winner(g):
        return {"error": "already solved", "grid": g}
    # 直接枚举所有相邻交换，选第一个能成线的（9 格只有 12 对）
    for (r1, c1), (r2, c2) in _pairs():
        g2 = [row[:] for row in g]
        g2[r1][c1], g2[r2][c2] = g2[r2][c2], g2[r1][c1]
        w = _winner(g2)
        if w:
            return {"points": [{"x": c1, "y": r1}, {"x": c2, "y": r2}],
                    "swap": [{"row": r1, "col": c1}, {"row": r2, "col": c2}],
                    "win": {"kind": w[0], "index": w[1]},
                    "grid": g, "after": g2, "count": 2, "engine": "1014_gt4_ques"}
    return {"error": "no swap found", "grid": g}


def _pairs():
    for r in range(3):
        for c in range(3):
            if c < 2:
                yield (r, c), (r, c + 1)
            if r < 2:
                yield (r, c), (r + 1, c)


def _cell_sig(cell):
    """格子外观签名：8x8 缩略图的三通道均值 + 方差，用于聚类。"""
    import cv2
    import numpy as np
    small = cv2.resize(cell, (8, 8), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    return small.reshape(-1)


def solve_from_image(img_src):
    import cv2
    import numpy as np
    from solver.utils import load_to_cv

    img = load_to_cv(img_src)
    if img is None:
        return {"error": "image load failed"}
    h, w = img.shape[:2]
    sigs, cells = [], []
    for r in range(3):
        for c in range(3):
            cell = img[r * h // 3:(r + 1) * h // 3, c * w // 3:(c + 1) * w // 3]
            cells.append(cell)
            sigs.append(_cell_sig(cell))
    # 贪心聚类：与已有质心距离 < 阈值就归为一类
    types, centers = [], []
    for s in sigs:
        best, bd = None, 1e9
        for i, ctr in enumerate(centers):
            d = float(np.linalg.norm(s - ctr))
            if d < bd:
                best, bd = i, d
        if best is not None and bd <= 0.75:
            types.append(best)
            centers[best] = (centers[best] * 2 + s) / 3.0
        else:
            types.append(len(centers))
            centers.append(s.copy())
    grid = [types[0:3], types[3:6], types[6:9]]
    res = solve_from_ques(grid)
    res["engine"] = "1014_gt4_image"
    res["points_px"] = [{"x": p["x"] * w // 3 + w // 6, "y": p["y"] * h // 3 + h // 6}
                        for p in res.get("points", [])]
    return res


def solve(img_src=None, ques=None):
    if ques:
        if isinstance(ques, str):
            try:
                ques = json.loads(ques)
            except Exception:
                return {"error": "ques json invalid"}
        return solve_from_ques(ques)
    if img_src is not None:
        return solve_from_image(img_src)
    return {"error": "need image or ques"}
