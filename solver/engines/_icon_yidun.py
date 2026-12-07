# -*- coding: utf-8 -*-
"""1023 易盾图标点选 v11 — 面板模板自解 + 旋转/尺度模板匹配。

面板：320x240 图左下 84x80，4 行 x 3 列 tile 28x20；
row0 三格 = 目标图标（顺序即点击顺序），row2/3 为白/暗反色同图标。

匹配：场景 0..160 灰度上 12..20 步长 2 的 5 尺度 x 36 角度 TM_CCORR，
      得分 S = |ins-ring| / (1 + 3*sd/(|ins-ring|+10))，
      ins=掩膜内均值，ring=膨胀环均值，sd=掩膜内标准差（压高对比假峰）。
      每列保留 7 个峰（y 限 6..132），三列暴力组合，互斥 >=20px，取和最大。

实测：yidun 官方 trial 真机 34 例，服务端 check result=true 31 例（91.2%）。
"""
import cv2
import numpy as np

TW, TH = 28, 20
PANEL_Y = 160
SCALES = range(12, 21, 2)
ANGLES = range(0, 360, 10)
PAD = 4
TOPK_PER_MAP = 3
KEEP_PER_COL = 7
MIN_GAP = 20
Y_MIN, Y_MAX = 6, 132
BASE_W, BASE_H = 320, 240


def panel_masks(im, row=0):
    panel = cv2.cvtColor(im[PANEL_Y:PANEL_Y + 4 * TH], cv2.COLOR_BGR2GRAY)
    out = []
    for c in range(3):
        t = panel[row * TH:(row + 1) * TH, c * TW:(c + 1) * TW].astype(np.int16)
        m = (t < 125).astype(np.uint8) if row < 2 else (t > 175).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
        if n <= 1:
            out.append(None)
            continue
        amax = int(st[1:, 4].max())
        keep = np.zeros_like(m)
        for i in range(1, n):
            if st[i, 4] >= max(15, 0.3 * amax):
                keep[lab == i] = 1
        ys, xs = np.where(keep > 0)
        out.append(keep[ys.min():ys.max() + 1, xs.min():xs.max() + 1] if len(xs) >= 30 else None)
    return out


def peaks_for(g, g2, mask):
    best = []
    for s in SCALES:
        sc = s / 10.0
        h = max(10, int(round(mask.shape[0] * sc)))
        w = max(10, int(round(mask.shape[1] * sc)))
        m2 = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST).astype(np.float32)
        pp = np.pad(m2, PAD)
        d = cv2.dilate((pp > 0).astype(np.uint8), np.ones((PAD * 2 + 1,) * 2, np.uint8))
        ring = ((d > 0) & (pp == 0)).astype(np.float32)
        for ang in ANGLES:
            M = cv2.getRotationMatrix2D((pp.shape[1] / 2.0, pp.shape[0] / 2.0), ang, 1.0)
            P = cv2.warpAffine(pp, M, (pp.shape[1], pp.shape[0]))
            RR = cv2.warpAffine(ring, M, (pp.shape[1], pp.shape[0]))
            ps, rs = P.sum(), RR.sum()
            if ps < 20 or rs < 10:
                continue
            ins = cv2.matchTemplate(g, P, cv2.TM_CCORR) / ps
            rg = cv2.matchTemplate(g, RR, cv2.TM_CCORR) / rs
            sq = cv2.matchTemplate(g2, P, cv2.TM_CCORR) / ps
            sd = np.sqrt(np.maximum(sq - ins * ins, 0))
            d0 = np.abs(ins - rg)
            S = d0 / (1.0 + 3.0 * sd / (d0 + 10.0))
            for _ in range(TOPK_PER_MAP):
                _, mx, _, loc = cv2.minMaxLoc(S)
                best.append((float(mx), float(loc[0] + P.shape[1] / 2.0),
                             float(loc[1] + P.shape[0] / 2.0), ang, sc))
                S[max(0, loc[1] - 12):loc[1] + 12,
                  max(0, loc[0] - 12):loc[0] + 12] = -9
    best.sort(reverse=True)
    keep = []
    for b in best:
        if not (Y_MIN <= b[2] <= Y_MAX):
            continue
        if all((b[1] - k[1]) ** 2 + (b[2] - k[2]) ** 2 > 400 for k in keep):
            keep.append(b)
        if len(keep) >= KEEP_PER_COL:
            break
    return keep


def solve_array(im):
    """im: BGR uint8（任意尺度，内部归一到 320x240）→ [(x,y,score)] 或 None"""
    if im is None:
        return None
    h0, w0 = im.shape[:2]
    sx, sy = w0 / float(BASE_W), h0 / float(BASE_H)
    im_b = cv2.resize(im, (BASE_W, BASE_H), interpolation=cv2.INTER_AREA) if (w0, h0) != (BASE_W, BASE_H) else im
    g = cv2.cvtColor(im_b[0:PANEL_Y], cv2.COLOR_BGR2GRAY).astype(np.float32)
    g2 = g * g
    ms = panel_masks(im_b, 0)
    if any(m is None for m in ms):
        return None
    per = [peaks_for(g, g2, m) for m in ms]
    gap = MIN_GAP * MIN_GAP
    best = (-1.0, None)
    for a in per[0][:5]:
        for b in per[1][:5]:
            for c in per[2][:5]:
                pts = [a, b, c]
                if any((pts[i][1] - pts[j][1]) ** 2 + (pts[i][2] - pts[j][2]) ** 2 < gap
                       for i in range(3) for j in range(i + 1, 3)):
                    continue
                tot = a[0] + b[0] + c[0]
                if tot > best[0]:
                    best = (tot, pts)
    if best[1] is None:
        return None
    return [(p[1] * sx, p[2] * sy, p[0]) for p in best[1]]


def solve(img_src):
    """img_src: path / bytes / np.ndarray → 统一结果 dict"""
    if isinstance(img_src, np.ndarray):
        im = img_src
    elif isinstance(img_src, (bytes, bytearray)):
        im = cv2.imdecode(np.frombuffer(img_src, np.uint8), cv2.IMREAD_COLOR)
    else:
        im = cv2.imread(str(img_src))
    pts = solve_array(im)
    if not pts:
        return {"code": -1, "points": [], "count": 0, "engine": "yidun_icon_v11"}
    return {
        "code": 0,
        "points": [{"x": round(float(x), 1), "y": round(float(y), 1),
                    "conf": round(float(s), 3), "index": i} for i, (x, y, s) in enumerate(pts)],
        "count": len(pts),
        "total": 3,
        "engine": "yidun_icon_v11",
    }


if __name__ == "__main__":
    import sys, os, json
    sys.stdout.reconfigure(encoding="utf-8")
    root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "cases", "yidun", "icon-click")
    for d in sorted(os.listdir(root)):
        p = os.path.join(root, d, "bg.jpg")
        if os.path.exists(p):
            r = solve(p)
            print(d, [(q["x"], q["y"], q["conf"]) for q in r["points"]])
