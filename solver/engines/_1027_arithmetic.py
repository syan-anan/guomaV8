# -*- coding: utf-8 -*-
"""1027 算术验证码（CMS 登录常见：「58 - 15 = ?」）。

现有 OCR 模型字符集只有数字/字母，运算符会被吞掉或误读成数字，
所以不能直接读整图，要按「逐字符切分 + 运算符形状判定」重建算式。

流程：
1. load_to_cv（透明底 PNG 已按白底合成）
2. 灰度 < 200 取墨迹，连通域当字符；宽块按列投影低谷再切（数字和运算符粘连时）
3. 每个字块分类；分类结果不是单字符时改用形状判定运算符
   - 细横条（高 ≤ 8、宽 ≥ 8）→ '-'
   - 同时有横条和竖条 → '+'
4. 遇到 '='（并排的两条细横）截断，左边就是算式
5. 归一化 x/×/* → '*'，解析 a op b 求值
"""
from __future__ import annotations

import re

import cv2
import numpy as np

from solver.utils import load_to_cv


def _gray_mask(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return gray, (gray < 200).astype(np.uint8)


def _split_valley(sub):
    """宽块按列投影最低点切成两半（数字和运算符贴在一起时）。"""
    w = sub.shape[1]
    h = sub.shape[0]
    if w < 22:
        return [sub]
    prof = sub.sum(axis=0)
    mx = float(prof.max()) or 1.0
    lo, hi = int(w * 0.25), int(w * 0.75)
    if hi <= lo:
        return [sub]
    idx = min(range(lo, hi), key=lambda i: prof[i])
    if prof[idx] > 0.2 * mx:
        return [sub]
    left, right = sub[:, :idx], sub[:, idx:]
    # 两侧都得像一个字：宽度和墨量都不能太小，否则会把「1」这种窄字切成两半
    if left.shape[1] < max(6, int(0.25 * h)) or right.shape[1] < max(6, int(0.25 * h)):
        return [sub]
    if left.sum() < 40 or right.sum() < 40:
        return [sub]
    return [left, right]


def _shape_op(sub, line_h):
    h, w = sub.shape[:2]
    if h < 2 or w < 2:
        return ""
    if h <= 8 and w >= 8:
        return "-"
    rows = int((sub.sum(axis=1) > 0.55 * w).sum())
    cols = int((sub.sum(axis=0) > 0.55 * h).sum())
    if h >= 0.45 * line_h and rows > 0 and cols > 0:
        return "+"
    return ""


def _classify(crop):
    from solver.click import _cls, _retry_crop_read
    try:
        ok, buf = cv2.imencode(".png", crop)
        t = _cls().classification(buf.tobytes()).strip() if ok else ""
    except Exception:
        t = ""
    if not t:
        t = _retry_crop_read(crop)
    return t


def _normalize(tok):
    t = tok.strip()
    if not t:
        return ""
    if t in ("x", "X", "×", "*"):
        return "*"
    if t in ("十", "＋", "﹢"):
        return "+"
    if t in ("÷", "/"):
        return "/"
    if t in ("+", "-"):
        return t
    if t.isdigit():
        return t
    return ""


def solve_arithmetic(img_src):
    try:
        from solver.engines._1027_arith_ctc import solve as _ctc_solve
        _fast = _ctc_solve(img_src)
        if _fast:
            return _fast
    except Exception:
        pass
    img = load_to_cv(img_src)
    if img is None:
        return {"error": "image load failed"}
    _, mask = _gray_mask(img)
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    boxes = []
    for i in range(1, n):
        x, y, w, h, a = [int(v) for v in stats[i]]
        if a < 25 or w < 3 or h < 3:
            continue
        boxes.append((x, y, w, h))
    if not boxes:
        return {"error": "no glyphs"}
    boxes.sort(key=lambda b: b[0])
    line_h = max(b[3] for b in boxes)

    tokens = []
    for (x, y, w, h) in boxes:
        sub = mask[y:y + h, x:x + w]
        for k, part in enumerate(_split_valley(sub)):
            pw = part.shape[1]
            px = x if k == 0 else x + w - pw
            crop = img[y:y + h, px:px + pw]
            t = _classify(crop)
            norm = _normalize(t)
            tokens.append({"x": px, "y": y, "w": pw, "h": h, "raw": t,
                           "tok": norm or "?", "part": part})

    tokens.sort(key=lambda t: t["x"])

    # '=' 是同一 x 上下两条细横：按几何找，不看分类结果
    bars = [t for t in tokens if t["h"] <= 8 and t["w"] >= 8]
    eq_x = None
    for i in range(len(bars)):
        for j in range(i + 1, len(bars)):
            if abs(bars[i]["x"] - bars[j]["x"]) <= 6 and abs(bars[i]["y"] - bars[j]["y"]) >= 4:
                eq_x = min(bars[i]["x"], bars[j]["x"])
                break
        if eq_x is not None:
            break
    expr_tokens = [t for t in tokens if eq_x is None or t["x"] < eq_x]

    # 语法驱动：先攒第一个数，遇到非数字 token 当运算符，再攒第二个数；
    # 第二个数后面第一个非数字 token 就收工（后面是 '=' 和 '?'，别去猜它们）
    left_digits, right_digits, op_tok = "", "", None
    digit_ws = [t["w"] for t in expr_tokens if t["tok"].isdigit()]
    med_w = sorted(digit_ws)[len(digit_ws) // 2] if digit_ws else 20
    for t in expr_tokens:
        if op_tok is not None and t["h"] <= 8 and t["w"] >= 8:
            break  # '=' 的横条：运算符已经拿到，后面不再是算式
        if right_digits and t["w"] >= 2.0 * med_w and t["h"] <= 0.8 * line_h:
            break  # '=' 和 '?' 粘成一块的宽矮块
        if t["tok"].isdigit() and op_tok is None:
            left_digits += t["tok"]
        elif op_tok is None:
            op_tok = t
        elif t["tok"].isdigit():
            right_digits += t["tok"]
        else:
            break
    if not (left_digits and right_digits and op_tok):
        return {"expression": "".join(t["tok"] for t in expr_tokens), "error": "parse failed",
                "tokens": [(t["tok"], t["raw"], t["x"], t["w"], t["h"]) for t in tokens]}
    op = _normalize(op_tok["raw"])
    if op not in ("+", "-", "*", "/"):
        op = _shape_op(op_tok["part"], line_h)
    if op not in ("+", "-", "*", "/"):
        low = (op_tok["raw"] or "").lower()
        op = "*" if low in ("x", "×") else ""
    if not op:
        return {"expression": f"{left_digits}?{right_digits}", "error": "op unknown",
                "tokens": [(t["tok"], t["raw"], t["x"], t["w"], t["h"]) for t in tokens]}
    a, b = int(left_digits), int(right_digits)
    if op == "+":
        value = a + b
    elif op == "-":
        value = a - b
    elif op == "*":
        value = a * b
    else:
        value = a // b if b and a % b == 0 else round(a / b, 4)
    return {"text": str(int(value)) if float(value).is_integer() else str(value),
            "expression": f"{a}{op}{b}", "confidence": 1.0, "engine": "1027_arith"}
