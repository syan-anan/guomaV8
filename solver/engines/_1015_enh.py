# -*- coding: utf-8 -*-
"""1015 增强点选（text-click-enhanced）生产求解器 v1。

题型（易盾官方文档 docs/yidun.md）：
  5-6 个检测框 = 若干重叠双字 + 若干独立字；题面 3 字，顺序严格校验。
  要点的永远是被压住的下层，表层完整可读的字是诱饵。
  真对框尺度 = 字径 0.79-1.54 倍；>1.7 倍的是背景块。

做法：
  YOLO 检测框 -> 尺度剔背景 -> 框内 kmeans 墨色分层(K=10)
  -> 每层裁到检测框内 -> 48x48 -> 7 角度 TTA -> GlyphNet(3755 类)
  -> 每字每框取 top2 层均值 -> boxes x words 全局排列指派
  -> 锚点取框内墨迹距离变换峰值（偏离框心过远则回落框心）

只处理「存在重叠框对」的增强布局；标准 1015（5 独立字）不走这里。
"""
import itertools
import json
import os

import cv2
import numpy as np
from PIL import Image

from . import _text_select_v8 as _T

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
_CKPTS = [
    os.path.join(_ROOT, "cnn", "glyphcnn", "glyph_cnn_ft3b.pt"),
    os.path.join(_ROOT, "cnn", "glyphcnn", "glyph_cnn_ft4.pt"),
    os.path.join(_ROOT, "cnn", "glyphcnn", "glyph_cnn_ft5.pt"),
]
_META_PATH = os.path.join(_ROOT, "cnn", "glyphcnn", "meta_t.json")

_SIZE = 48
_ANGS = (-45, -30, -15, 0, 15, 30, 45)
_K = 10
_PAD = 6
_TOP = 2

_MODEL = None
_META = None


def _build_net(ncls=3755, w=32):
    import torch.nn as nn

    class GlyphNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.f = nn.Sequential(
                nn.Conv2d(1, w, 3, padding=1), nn.BatchNorm2d(w), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(w, w * 2, 3, padding=1), nn.BatchNorm2d(w * 2), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(w * 2, w * 4, 3, padding=1), nn.BatchNorm2d(w * 4), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(w * 4, w * 4, 3, padding=1), nn.BatchNorm2d(w * 4), nn.ReLU(),
                nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.15), nn.Linear(w * 4, ncls),
            )

        def forward(self, x):
            return self.f(x)

    return GlyphNet()


class _GlyphEnsemble:
    def __init__(self, nets):
        self.nets = nets

    def eval(self):
        for net in self.nets:
            net.eval()
        return self

    def __call__(self, x):
        out = self.nets[0](x)
        for net in self.nets[1:]:
            out = out + net(x)
        return out / len(self.nets)


def _load():
    global _MODEL, _META
    if _MODEL is None:
        import torch
        paths = [path for path in _CKPTS if os.path.exists(path)]
        if not paths:
            raise FileNotFoundError(_CKPTS[0])
        nets = []
        for path in paths:
            ck = torch.load(path, map_location="cpu")
            net = _build_net(ncls=ck.get("ncls", 3755))
            net.load_state_dict(ck["sd"])
            net.eval()
            nets.append(net)
        meta = json.load(open(_META_PATH, encoding="utf-8"))
        meta["_cidx"] = {c: i for i, c in enumerate(meta["chars"])}
        _MODEL = nets[0] if len(nets) == 1 else _GlyphEnsemble(nets)
        _META = meta
    return _MODEL, _META


def _layers(crop):
    """kmeans 墨色分层，返回二值层（crop 坐标系）。"""
    h, w = crop.shape[:2]
    data = crop.reshape(-1, 3).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    cv2.setRNGSeed(1234)
    _, lab, _ = cv2.kmeans(data, _K, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    lab = lab.reshape(h, w)
    out = []
    k3 = np.ones((3, 3), np.uint8)
    for i in range(_K):
        m = (lab == i).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k3)
        n, cc, st, _ = cv2.connectedComponentsWithStats(m, 8)
        keep = np.zeros_like(m)
        for j in range(1, n):
            if st[j, cv2.CC_STAT_AREA] >= 5:
                keep[cc == j] = 1
        if keep.sum() >= 20:
            out.append(keep)
    return out


def _tiles(sub):
    im = Image.fromarray(((1.0 - sub.astype(np.float32)) * 255).astype(np.uint8))
    out = []
    for a in _ANGS:
        q = im.rotate(a, resample=Image.BILINEAR, fillcolor=255) if a else im
        q = q.resize((_SIZE, _SIZE), Image.BILINEAR)
        out.append(1.0 - np.asarray(q, np.float32) / 255.0)
    return out


def _assign(S):
    nw, nb = S.shape
    best, bp = -1e9, None
    for cols in itertools.permutations(range(nb), nw):
        s = sum(S[i, cols[i]] for i in range(nw))
        if s > best:
            best, bp = s, cols
    return list(bp), float(best)


def _overlap_pair(dets, thr=0.12):
    for i in range(len(dets)):
        for j in range(i + 1, len(dets)):
            a, b = dets[i], dets[j]
            ix = max(0, min(a["x2"], b["x2"]) - max(a["x1"], b["x1"]))
            iy = max(0, min(a["y2"], b["y2"]) - max(a["y1"], b["y1"]))
            inter = ix * iy
            amin = max(1, (a["x2"] - a["x1"]) * (a["y2"] - a["y1"]))
            bmin = max(1, (b["x2"] - b["x1"]) * (b["y2"] - b["y1"]))
            if inter / float(min(amin, bmin)) >= thr:
                return True
    return False


def is_enhanced(img):
    """粗判是否增强布局：存在重叠框对。"""
    try:
        _T.get_pipe()
        dets = _T._dedupe_dets(_T.detect(img, cls=0))
    except Exception:
        return False
    if len(dets) < 4:
        return False
    return _overlap_pair(dets)


def _anchor(subs, cx, cy, x1, y1, max_dev=18):
    """目标层距离变换峰值；偏离框心过远回落框心。"""
    if not subs:
        return cx, cy
    d = cv2.distanceTransform(subs[0].astype(np.uint8), cv2.DIST_L2, 5)
    y, x = np.unravel_index(int(np.argmax(d)), d.shape)
    px, py = x1 + int(x), y1 + int(y)
    if abs(px - cx) <= max_dev and abs(py - cy) <= max_dev:
        return px, py
    return cx, cy


def solve_enhanced(img, words):
    """返回 dict(code/points/conf/method) 或 None（交给调用方回落）。"""
    chars = [c for c in (words or []) if c and not c.isspace()]
    if not (2 <= len(chars) <= 6):
        return None
    try:
        model, meta = _load()
    except Exception:
        return None
    widx = [meta["_cidx"].get(c, -1) for c in chars]
    if all(ci < 0 for ci in widx):
        return None

    try:
        _T.get_pipe()
        rgb = _T._load_rgb(img)
        H, W = rgb.shape[:2]
        dets = _T._dedupe_dets(_T.detect(img, cls=0))
    except Exception:
        return None
    if len(dets) < len(chars):
        return None

    # 尺度剔背景块
    sizes = [max(d["x2"] - d["x1"], d["y2"] - d["y1"]) for d in dets]
    med = float(np.median(sizes)) if sizes else 0.0
    if med > 0:
        keep = [d for d in dets if max(d["x2"] - d["x1"], d["y2"] - d["y1"]) <= 1.75 * med]
        if len(keep) >= len(chars):
            dets = keep
    if len(dets) < len(chars):
        return None

    import torch

    tiles = []
    tile_owner = []          # (box, layer)
    box_subs = []            # list[list[np.ndarray]]
    box_geom = []            # (x1,y1,cx,cy)
    for bi, d in enumerate(dets):
        x1 = max(0, d["x1"] - _PAD); y1 = max(0, d["y1"] - _PAD)
        x2 = min(W, d["x2"] + _PAD); y2 = min(H, d["y2"] + _PAD)
        crop = rgb[y1:y2, x1:x2]
        subs = []
        if crop.size:
            bgr = cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)
            dy0 = max(0, d["y1"] - y1); dy1 = min(crop.shape[0], d["y2"] - y1)
            dx0 = max(0, d["x1"] - x1); dx1 = min(crop.shape[1], d["x2"] - x1)
            if dy1 > dy0 and dx1 > dx0:
                for m in _layers(bgr):
                    sub = m[dy0:dy1, dx0:dx1]
                    if sub.sum() < 20:
                        continue
                    li = len(subs)
                    subs.append(sub)
                    for t in _tiles(sub):
                        tiles.append(t)
                        tile_owner.append((bi, li))
        box_subs.append(subs)
        box_geom.append((x1, y1, (d["x1"] + d["x2"]) // 2, (d["y1"] + d["y2"]) // 2))

    if not tiles:
        return None

    xb = torch.from_numpy(np.stack(tiles)).unsqueeze(1)
    with torch.no_grad():
        probs = []
        for i in range(0, len(xb), 512):
            probs.append(torch.softmax(model(xb[i:i + 512]), 1).numpy())
        prob = np.concatenate(probs, 0)

    # 层 -> 题面字概率（角度取最大）
    layer_p = {}
    for j, key in enumerate(tile_owner):
        p = prob[j]
        cur = layer_p.get(key)
        if cur is None:
            layer_p[key] = cur = np.full((len(chars),), -1e9, np.float32)
        for wi, ci in enumerate(widx):
            if ci >= 0 and p[ci] > cur[wi]:
                cur[wi] = p[ci]

    nb = len(dets)
    S = np.full((len(chars), nb), -1e-6, np.float32)
    for bi in range(nb):
        layers = [layer_p[(bi, li)] for li in range(len(box_subs[bi])) if (bi, li) in layer_p]
        if not layers:
            continue
        arr = np.stack(layers)  # (nlayer, nword)
        for wi in range(len(chars)):
            v = np.sort(arr[:, wi])[-_TOP:]
            S[wi, bi] = float(v.mean())

    picks, score = _assign(S)
    pts = []
    for wi, bi in enumerate(picks):
        x1, y1, cx, cy = box_geom[bi]
        subs = box_subs[bi]
        best_li, best_v = -1, -1e9
        for li in range(len(subs)):
            lp = layer_p.get((bi, li))
            if lp is not None and lp[wi] > best_v:
                best_v, best_li = lp[wi], li
        chosen = [subs[best_li]] if best_li >= 0 else []
        pts.append(_anchor(chosen, cx, cy, x1, y1))
    return {"code": 0, "points": pts, "conf": score / max(1, len(chars)), "method": "enh1015_kmeans_cnn"}
