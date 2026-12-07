# -*- coding: utf-8 -*-
"""1015 图标题面 -> 汉字识别。

极验四代「选汉字」有两种题面形态：
  1) 直接给字符（words / chars）—— 走 _click_word 现有路径；
  2) 给 3 张汉字字形图（icon0/1/2.png）—— 本模块负责把字形图还原成字符。

做法：GB2312 一级 3755 字 x 4 套中文字体渲染成 64x64 二值掩膜库（离线缓存），
      对每个题面图标做 IoU 最近邻，取多字体最高分对应的字。
实测在 word_v4_60（60 例 / 66 个有真值图标）上 top1 = 59/66 = 89.4%。
"""
import os
import base64
from pathlib import Path

import numpy as np
import cv2

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_NPZ = os.path.join(_ROOT, "__cache", "glyphbank_multi.npz")

_BANKS = None


def _load_banks():
    global _BANKS
    if _BANKS is not None:
        return _BANKS
    banks = []
    if os.path.exists(_NPZ):
        z = np.load(_NPZ, allow_pickle=True)
        idx = sorted(int(k[1:]) for k in z.files if k.startswith("c") and k[1:].isdigit())
        for i in idx:
            try:
                banks.append((list(z["c%d" % i]), z["mask%d" % i]))
            except Exception:
                continue
    _BANKS = banks
    return banks


def _to_rgba(src):
    from pathlib import Path as _P
    if isinstance(src, np.ndarray):
        a = src
        if a.ndim == 2:
            a = cv2.cvtColor(a, cv2.COLOR_GRAY2BGRA)
        if a.shape[2] == 3:
            a = np.dstack([a, np.full(a.shape[:2], 255, np.uint8)])
        return cv2.cvtColor(a, cv2.COLOR_BGRA2RGBA)
    data = None
    if isinstance(src, (bytes, bytearray)):
        data = bytes(src)
    elif isinstance(src, (str, _P)):
        s0 = str(src)
        if s0.strip().lower().startswith("data:"):
            b64 = s0.split(",", 1)[1] if "," in s0 else s0
            data = base64.b64decode(b64)
        else:
            data = _P(s0).read_bytes()
    if data is None:
        raise TypeError("unsupported icon input")
    a = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if a is None:
        raise ValueError("icon decode fail")
    if a.ndim == 2:
        a = cv2.cvtColor(a, cv2.COLOR_GRAY2BGRA)
    if a.shape[2] == 3:
        a = np.dstack([a, np.full(a.shape[:2], 255, np.uint8)])
    return cv2.cvtColor(a, cv2.COLOR_BGRA2RGBA)


def _icon_bin(src, size=64):
    try:
        a = _to_rgba(src)
    except Exception:
        return None
    al = a[:, :, 3]
    m = (al > 8).astype(np.uint8)
    ys, xs = np.where(m > 0)
    if len(xs) < 20:
        return None
    m = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = m.shape
    s = size / float(max(h, w))
    m = cv2.resize(m, (max(1, int(round(w * s))), max(1, int(round(h * s)))),
                   interpolation=cv2.INTER_AREA)
    out = np.zeros((size, size), np.uint8)
    oy, ox = (size - m.shape[0]) // 2, (size - m.shape[1]) // 2
    out[oy:oy + m.shape[0], ox:ox + m.shape[1]] = m
    return out


def icon_chars(icons, topk=1):
    """把题面图标列表还原成字符列表（顺序保持）。

    返回 list[str]；某个图标识别失败时返回 None，调用方自行兜底。
    """
    banks = _load_banks()
    out = []
    for src in (icons or []):
        ib = _icon_bin(src)
        if ib is None or not banks:
            out.append(None)
            continue
        best = {}
        for keep, masks in banks:
            inter = np.logical_and(masks, ib[None]).sum(axis=(1, 2)).astype(np.float32)
            union = np.logical_or(masks, ib[None]).sum(axis=(1, 2)).astype(np.float32)
            iou = inter / np.maximum(1.0, union)
            for j, ch in enumerate(keep):
                v = float(iou[j])
                if v > best.get(ch, 0.0):
                    best[ch] = v
        if not best:
            out.append(None)
            continue
        ranked = sorted(best.items(), key=lambda z: -z[1])
        out.append(ranked[0][0])
    return out


def icon_char_scores(icons, topn=5):
    """调试用：返回每个图标的 topn 候选 [(char, score), ...]。"""
    banks = _load_banks()
    res = []
    for src in (icons or []):
        ib = _icon_bin(src)
        if ib is None or not banks:
            res.append([])
            continue
        best = {}
        for keep, masks in banks:
            inter = np.logical_and(masks, ib[None]).sum(axis=(1, 2)).astype(np.float32)
            union = np.logical_or(masks, ib[None]).sum(axis=(1, 2)).astype(np.float32)
            iou = inter / np.maximum(1.0, union)
            for j, ch in enumerate(keep):
                v = float(iou[j])
                if v > best.get(ch, 0.0):
                    best[ch] = v
        res.append(sorted(best.items(), key=lambda z: -z[1])[:topn])
    return res
