# -*- coding: utf-8 -*-
"""1025 轨迹拖动类 · 三子类求解
  gesture   沿管拖动   -> start/end
  line      同色连线   -> 两点 + 线段
  avoid     找目标图标 -> target 点
"""
import math, collections
import numpy as np
import cv2
from skimage.morphology import skeletonize

# ---------- 公共 ----------
def _rd(src):
    if isinstance(src, np.ndarray):
        return src
    if isinstance(src, (bytes, bytearray)):
        return cv2.imdecode(np.frombuffer(src, np.uint8), cv2.IMREAD_COLOR)
    try:
        from solver.preprocess import load_to_cv
        img = load_to_cv(src)
        if img is not None and getattr(img, "size", 0):
            return img
    except Exception:
        pass
    if isinstance(src, str) and src.startswith("data:"):
        import base64
        return cv2.imdecode(np.frombuffer(base64.b64decode(src.split(",", 1)[1]),
                                          np.uint8), cv2.IMREAD_COLOR)
    return cv2.imdecode(np.fromfile(src, dtype=np.uint8), cv2.IMREAD_COLOR)

def _skel_ends(mask):
    if mask.sum() == 0:
        return None
    sk = skeletonize(mask > 0).astype(np.uint8)
    ys, xs = np.nonzero(sk)
    if len(xs) < 20:
        return None
    h, w = sk.shape
    def bfs(u, v):
        dist = -np.ones((h, w), np.int32)
        dq = collections.deque([(u, v)]); dist[v, u] = 0
        best = (0, u, v)
        while dq:
            x, y = dq.popleft(); d = dist[y, x]
            if d > best[0]:
                best = (d, x, y)
            for dx, dy in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
                nx, ny = x+dx, y+dy
                if 0 <= nx < w and 0 <= ny < h and sk[ny, nx] and dist[ny, nx] < 0:
                    dist[ny, nx] = d+1; dq.append((nx, ny))
        return best
    b1 = bfs(int(xs[0]), int(ys[0])); A = (b1[1], b1[2])
    b2 = bfs(*A); B = (b2[1], b2[2])
    dt = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    ws = dt[sk > 0]
    r = max(10, int(round(float(np.median(ws)) * 2.5)))
    def cap(pt):
        x, y = pt
        x0, x1 = max(0, x-r), min(w, x+r+1)
        y0, y1 = max(0, y-r), min(h, y+r+1)
        sub = dt[y0:y1, x0:x1].copy()
        yy, xx = np.mgrid[y0:y1, x0:x1]
        sub[(xx-x)**2 + (yy-y)**2 > r*r] = -1
        k = np.unravel_index(int(np.argmax(sub)), sub.shape)
        return (float(x0 + k[1]), float(y0 + k[0]))
    return cap(A), cap(B)

def _qual(mask):
    a = int((mask > 0).sum())
    if a < 500:
        return None
    sk = skeletonize(mask > 0).astype(np.uint8)
    L = int(sk.sum())
    if L < 200:
        return None
    dt = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    ws = dt[sk > 0]
    w = float(np.median(ws)) * 2 + 1
    if not (9 <= w <= 36):
        return None
    cv_ = float(np.std(ws) / max(np.mean(ws), 1e-6))
    nb = cv2.filter2D(sk, -1, np.ones((3,3), np.uint8)) - sk
    br = int(((sk > 0) & (nb >= 3)).sum())
    q = L * math.exp(-abs(w - 21) / 20.0) / (1 + cv_*2) / (1 + br*1.5)
    return dict(q=q, L=L, w=w, br=br)

# ---------- gesture ----------
def solve_gesture(src):
    img = _rd(src)
    V = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 2]
    darkfrac = float((V < 55).mean())
    dark = darkfrac > 0.02
    best = None
    if dark:
        for tt in (55, 60, 65, 50, 45):
            m = (V < tt).astype(np.uint8) * 255
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5,5), np.uint8))
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9,9), np.uint8))
            n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
            if n <= 1:
                continue
            i = 1 + int(np.argmax(st[1:, 4]))
            sub = (lab == i).astype(np.uint8) * 255
            q = _qual(sub)
            if not q:
                continue
            r = _skel_ends(sub)
            if not r:
                continue
            A, B = r
            if math.hypot(A[0]-B[0], A[1]-B[1]) < 130:
                continue
            best = (q['q'], A, B, 'dark')
            break
    else:
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        S = hsv[:, :, 1]; V = hsv[:, :, 2]
        H, W = img.shape[:2]
        masks = []
        for S_, T_ in ((60, 200), (80, 210), (100, 220), (120, 225)):
            masks.append((((S <= S_) & (V >= T_)).astype(np.uint8) * 255, 'w%d_%d' % (S_, T_)))
        for S_, T_, k in ((80, 210, 9), (100, 220, 9), (100, 220, 15), (120, 225, 9)):
            m = ((S <= S_) & (V >= T_)).astype(np.uint8) * 255
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE,
                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
            masks.append((m, 'wc%d_%d_%d' % (S_, T_, k)))
        for ks, t in ((25, 16), (31, 12), (41, 12), (41, 16), (41, 20), (41, 25)):
            th = cv2.morphologyEx(V, cv2.MORPH_TOPHAT,
                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks)))
            th = cv2.GaussianBlur(th, (0, 0), 1.0)
            masks.append((cv2.threshold(th, t, 255, cv2.THRESH_BINARY)[1], 'th%d_t%d' % (ks, t)))
        gb = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        for a_, b_, c1, c2 in ((9, 3, 20, 50), (13, 5, 20, 50), (13, 5, 25, 60), (9, 3, 25, 60)):
            e = cv2.Canny(gb, c1, c2)
            e = cv2.morphologyEx(e, cv2.MORPH_CLOSE,
                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (a_, a_)))
            e = cv2.morphologyEx(e, cv2.MORPH_OPEN,
                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (b_, b_)))
            masks.append((e, 'cn%d_%d' % (a_, b_)))
        pool = []
        loose = []
        for m, tag in masks:
            if m is None or not m.any():
                continue
            n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
            for i in range(1, n):
                x, y, w, h, ar = st[i]
                if ar < 600 or max(w, h) < 110:
                    continue
                sub = (lab == i).astype(np.uint8) * 255
                sk = skeletonize(sub > 0).astype(np.uint8)
                L = int(sk.sum())
                if L < 130:
                    continue
                dt = cv2.distanceTransform(sub, cv2.DIST_L2, 5)
                ws = dt[sk > 0]
                if len(ws) == 0:
                    continue
                wd = float(np.median(ws)) * 2 + 1
                cvs = float(np.std(ws) / max(np.mean(ws), 1e-6))
                nb = cv2.filter2D(sk, -1, np.ones((3, 3), np.uint8)) - sk
                br = int(((sk > 0) & (nb >= 3)).sum())
                r = _skel_ends(sub)
                if not r:
                    continue
                A, B = r
                d = math.hypot(A[0]-B[0], A[1]-B[1])
                if d < 130:
                    continue
                bd = math.hypot(w, h)
                fill = ar / float(w * h)
                srel = L / bd
                touch = int(x <= 2) + int(y <= 2) + int(x + w >= W - 2) + int(y + h >= H - 2)
                gated = (touch == 0 and 0.06 <= fill <= 0.35 and 0.9 <= srel <= 4.0
                         and 6 <= wd <= 28 and br <= 120 and d / bd >= 0.6)
                if gated:
                    q = L * min(srel, 3.2) / 3.2 / (1 + br * 0.05) / (1 + cvs * 0.5)
                    pool.append((q, A, B, 'neon-%s' % tag))
                else:
                    qq = _qual(sub)
                    if qq:
                        loose.append((qq['q'], A, B, 'neon-loose-%s' % tag))
        if pool:
            pool.sort(key=lambda z: -z[0])
            best = pool[0]
        elif loose:
            loose.sort(key=lambda z: -z[0])
            best = loose[0]
    if not best:
        return {"code": -1, "msg": "gesture: no track found"}
    _, A, B, eng = best
    return {"code": 0, "data": {
        "path": [[round(A[0],1), round(A[1],1)], [round(B[0],1), round(B[1],1)]],
        "start": [round(A[0],1), round(A[1],1)],
        "end":   [round(B[0],1), round(B[1],1)],
        "engine": "1025_track/gesture/" + eng}}

# ---------- line-connect ----------
PALETTE = {  # BGR -> 色名
    (28,110,255): "橘", (0,201,251): "黄", (92,186,21): "绿",
    (255,121,74): "蓝", (112,67,255): "红", (228,37,142): "紫", (1,58,123): "棕",
}
def _name_of(bgr):
    best = None
    for k, v in PALETTE.items():
        e = sum((a-b)**2 for a, b in zip(k, bgr))
        if best is None or e < best[0]:
            best = (e, v)
    return best[1], best[0]

def _dots(img):
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    S = hsv[:, :, 1].astype(int); V = hsv[:, :, 2].astype(int)
    m = ((S > 60) & (V > 50)).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < 150 or a > 9000:
            continue
        if not (0.5 < w / max(h, 1) < 2.0):
            continue
        med = np.median(rgb[lab == i], axis=0)
        bgr = [int(med[2]), int(med[1]), int(med[0])]
        nm, dist = _name_of(bgr)
        if dist > 2500:
            continue
        out.append(dict(x=float(cen[i][0]), y=float(cen[i][1]), name=nm))
    return out

def solve_line(src, color=None):
    img = _rd(src)
    ds = _dots(img)
    if color is None:
        # 无提示时取"恰好两点"的颜色组（有且仅有一组时最稳）
        cnt = collections.Counter(d['name'] for d in ds)
        pairs = [k for k, v in cnt.items() if v == 2]
        if len(pairs) != 1:
            return {"code": -1, "msg": "line: color unknown, groups=%s" % dict(cnt)}
        color = pairs[0]
    grp = [d for d in ds if d['name'] == color]
    if len(grp) < 2:
        return {"code": -1, "msg": "line: color %s not found (%d dots)" % (color, len(ds))}
    best = None
    import itertools
    for a, b in itertools.combinations(grp, 2):
        dd = math.hypot(a['x']-b['x'], a['y']-b['y'])
        if best is None or dd < best[0]:
            best = (dd, a, b)
    _, a, b = best
    return {"code": 0, "data": {
        "path": [[round(a['x'],1), round(a['y'],1)], [round(b['x'],1), round(b['y'],1)]],
        "start": [round(a['x'],1), round(a['y'],1)],
        "end":   [round(b['x'],1), round(b['y'],1)],
        "color": color,
        "engine": "1025_track/line"}}

# ---------- avoid ----------
def _crop_nz(m):
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return None
    return m[ys.min():ys.max()+1, xs.min():xs.max()+1]

def _aux_edges(a):
    g = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(g, (5,5), 0)
    return _crop_nz(cv2.Canny(g, 25, 75))

def _bg_edges(b):
    g = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(g, (3,3), 0)
    return cv2.Canny(g, 40, 110)

def solve_avoid(src, aux=None):
    img = _rd(src)
    if aux is None:
        return {"code": -1, "msg": "avoid: aux template required"}
    a = _rd(aux)
    ae = _aux_edges(a)
    if ae is None:
        return {"code": -1, "msg": "avoid: aux empty"}
    be = _bg_edges(img)
    H, W = be.shape
    DT = cv2.distanceTransform((255 - be), cv2.DIST_L2, 3)
    BE = (be > 0).astype(np.float32)
    peaks = {"corr": [], "coeff": []}
    for size in (24, 26, 28, 30, 32, 34, 36):
        k = size / max(ae.shape)
        t0 = cv2.resize(ae, (max(1, int(ae.shape[1]*k)), max(1, int(ae.shape[0]*k))),
                        interpolation=cv2.INTER_AREA)
        for ang in range(0, 180, 10):
            M = cv2.getRotationMatrix2D((t0.shape[1]/2, t0.shape[0]/2), ang, 1.0)
            tr = cv2.warpAffine(t0, M, (t0.shape[1], t0.shape[0]))
            T = (tr > 25).astype(np.float32)
            n = np.count_nonzero(T); h, w = T.shape
            if n < 10 or h >= H or w >= W:
                continue
            ov = cv2.matchTemplate(BE, T, cv2.TM_CCORR_NORMED)
            ce = cv2.matchTemplate(BE, T, cv2.TM_CCOEFF_NORMED)
            ch = cv2.filter2D(DT, -1, T) / n
            h2, w2 = (h-1)//2, (w-1)//2
            oh, ow = ov.shape
            chc = ch[h2:h2+oh, w2:w2+ow]
            if chc.shape != ov.shape or ce.shape != ov.shape:
                continue
            chn = (chc - chc.mean()) / max(chc.std(), 1e-6)
            for kind, sc in (("corr", ov - 1.0 * chn), ("coeff", ce - 1.0 * chn)):
                _, mx, _, ml = cv2.minMaxLoc(sc)
                peaks[kind].append((float(mx), ml[0] + w/2, ml[1] + h/2, ang, size))
    top = {}
    for kind, cands in peaks.items():
        if not cands:
            continue
        cands.sort(key=lambda z: -z[0])
        best = cands[0]; second = None
        for c in cands[1:]:
            if math.hypot(c[1]-best[1], c[2]-best[2]) > 15:
                second = c
                break
        top[kind] = (best, (best[0] - second[0]) if second else 0.0)
    if not top:
        return {"code": -1, "msg": "avoid: no match"}
    pick = "corr"
    if "coeff" in top and "corr" in top:
        mc = top["coeff"][1]; mr = top["corr"][1]
        if mc > 0.02 and mc > mr:
            pick = "coeff"
    elif "coeff" in top and "corr" not in top:
        pick = "coeff"
    best, _m = top[pick]
    _, cx, cy, ang, size = best
    return {"code": 0, "data": {
        "target": [round(cx, 1), round(cy, 1)],
        "path": [[20, 140], [round(cx, 1), round(cy, 1)]],
        "start": [20, 140],
        "engine": "1025_track/avoid/%s" % pick}}

# ---------- 统一入口 ----------
def solve_track(src, kind=None, aux=None, color=None):
    img = _rd(src)
    inferred = kind is None
    if kind is None:
        if aux is not None:
            kind = "avoid"
        else:
            h, w = img.shape[:2]
            square = abs(w - h) <= 0.15 * max(w, h)
            kind = "line" if square else "gesture"
            try:
                cc = collections.Counter(d['name'] for d in _dots(img))
                if sum(1 for v in cc.values() if v >= 2) >= 1 and len(cc) >= 2:
                    kind = "line"
            except Exception:
                pass

    def _run(k):
        if k == "gesture":
            return solve_gesture(img)
        if k in ("line", "line-connect"):
            return solve_line(img, color)
        if k == "avoid":
            return solve_avoid(img, aux)
        return {"code": -1, "msg": "1025: unknown kind %s" % k}

    r = _run(kind)
    if inferred and kind != "avoid" and (not isinstance(r, dict) or r.get("code") != 0):
        alt = "gesture" if kind == "line" else "line"
        r2 = _run(alt)
        if isinstance(r2, dict) and r2.get("code") == 0:
            r = r2
    return r
