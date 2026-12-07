# -*- coding: utf-8 -*-
"""1015 增强点选（text-click-enhanced）碎片 cohort 求解器 —— 实验版 v12。

背景：本型在 320x160 画布上叠放「完整可读的诱饵字 + 被压碎的目标字」，
      任意旋转、字高约 30-45px。经典模板法在该尺度判别力接近随机，
      本模块是 2026-12-07 当日实验里表现最好的一支（box 级字符 top1 18/36，
      点位 12/36），仅作 cohort 专用路径，不接入 26 型主门禁。

做法：
  YOLO 检测框（实测 36/36 真值点都落在某个框中心 25px 内）
  -> 框内调色板分层（量化色 + 最近色指派 + 闭运算）
  -> 每层对 3 个题面字做多字体/多角度/多尺度 NCC
  -> 三字对三相异框的排列搜索，取总 NCC 最大
  -> 锚点取框心（实测优于层质心与距离变换峰值）

用法：
  from solver.engines._1015_enh_cohort import solve_enhanced
  pts = solve_enhanced(img, ["趋", "前", "比"])   # -> [(x,y),...] 或 None
"""
import itertools
import os

import cv2
import numpy as np

from . import _text_select_v8 as _T

_BANK_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "__cache", "glyphbank_multi.npz")

_ANGLES = tuple(range(-55, 61, 5))
_SCALES = (26, 29, 32, 35, 38, 41, 44, 47)
_MODELS = {}
_BANKS = None


def _banks():
    global _BANKS
    if _BANKS is None:
        z = np.load(_BANK_PATH, allow_pickle=True)
        _BANKS = [(list(z["c%d" % i]), z["mask%d" % i])
                  for i in range(4) if ("c%d" % i) in z.files]
    return _BANKS


def _models(ch):
    """题面字 -> [(font, scale, angle, zero-mean mask), ...]"""
    if ch in _MODELS:
        return _MODELS[ch]
    out = []
    for bi, (keep, masks) in enumerate(_banks()):
        if ch not in keep:
            continue
        m = masks[keep.index(ch)].astype(np.uint8)
        ys, xs = np.where(m > 0)
        if not len(xs):
            continue
        base = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        for s in _SCALES:
            h = max(6, int(round(base.shape[0] * s / 64.0)))
            w = max(6, int(round(base.shape[1] * s / 64.0)))
            sm = (cv2.resize(base, (w, h), interpolation=cv2.INTER_AREA) > 0.45).astype(np.float32)
            if sm.sum() < 30:
                continue
            for a in _ANGLES:
                if a:
                    R = cv2.getRotationMatrix2D((w / 2.0 - 0.5, h / 2.0 - 0.5), a, 1.0)
                    t = cv2.warpAffine(sm, R, (w, h), flags=cv2.INTER_NEAREST)
                else:
                    t = sm
                if t.sum() < 30:
                    continue
                out.append((bi, s, a, t - t.mean()))
    _MODELS[ch] = out
    return out


def _palette_layers(crop, k=4, merge_dist=45.0, min_area=55):
    q = (crop >> 3) << 3
    cols, cnt = np.unique(q.reshape(-1, 3), axis=0, return_counts=True)
    if not len(cols):
        return []
    cent = []
    for idx in np.argsort(-cnt)[:12]:
        c = cols[idx].astype(np.float32)
        if cnt[idx] < 20:
            break
        for g in cent:
            if np.linalg.norm(c - g[0]) <= merge_dist:
                g[1] += int(cnt[idx])
                break
        else:
            cent.append([c, int(cnt[idx])])
    if not cent:
        return []
    cent = sorted(cent, key=lambda z: -z[1])[:k]
    pal = np.stack([c for c, _ in cent])
    d = np.linalg.norm(crop[:, :, None, :].astype(np.float32) - pal[None, None, :, :], axis=3)
    idx = d.argmin(axis=2)
    out = []
    for i in range(len(pal)):
        m = (idx == i).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        n, cc, st, _ = cv2.connectedComponentsWithStats(m, 8)
        keep = np.zeros_like(m)
        for j in range(1, n):
            if st[j, cv2.CC_STAT_AREA] >= 10:
                keep[cc == j] = 1
        if keep.sum() >= min_area:
            out.append(keep)
    return out


def _ncc(layer, models):
    f = layer.astype(np.float32)
    if f.sum() < 30:
        return -9.9
    best = -9.9
    for _, _, _, t in models:
        if t.shape[0] >= f.shape[0] - 1 or t.shape[1] >= f.shape[1] - 1:
            continue
        best = max(best, float(cv2.matchTemplate(f, t, cv2.TM_CCOEFF_NORMED).max()))
    return best


def solve_enhanced(img, words, min_total_ncc=1.20, pad=6):
    """返回按题面顺序的点击坐标；置信不足返回 None（调用方走旧路径）。"""
    chars = [c for c in (words or []) if c and not c.isspace()]
    if len(chars) < 2 or not _banks():
        return None
    _T.get_pipe()
    H, W = _T._load_rgb(img).shape[:2]
    dets = _T._dedupe_dets(_T.detect(img, cls=0))
    if len(dets) < len(chars):
        return None
    boxes = []
    for d in dets:
        x1, y1 = max(0, d["x1"] - pad), max(0, d["y1"] - pad)
        x2, y2 = min(W, d["x2"] + pad), min(H, d["y2"] + pad)
        crop = _T._load_rgb(img)[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        crop = cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)
        layers = _palette_layers(crop)
        sc = {ch: -9.9 for ch in chars}
        for m in layers:
            for ch in chars:
                sc[ch] = max(sc[ch], _ncc(m, _models(ch)))
        boxes.append({"cx": d["cx"], "cy": d["cy"], "sc": sc})
    if len(boxes) < len(chars):
        return None
    best_perm, best_val = None, -1e9
    for perm in itertools.permutations(range(len(boxes)), len(chars)):
        v = sum(boxes[perm[i]]["sc"][ch] for i, ch in enumerate(chars))
        if v > best_val:
            best_val, best_perm = v, perm
    if best_perm is None or best_val < min_total_ncc:
        return None
    return [(boxes[best_perm[i]]["cx"], boxes[best_perm[i]]["cy"]) for i in range(len(chars))]
