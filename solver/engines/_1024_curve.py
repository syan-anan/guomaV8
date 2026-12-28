# -*- coding: utf-8 -*-
"""1024 双语义引擎。

mode="drag"  ：沿轨道拖动（tianai/curve、curve-bezier、curve-ellipse）
    轨道是一条细的、低饱和/高亮的曲线；用三联颜色掩膜提取骨架，再用
    「三次 Bezier + 两个控制点重合」做 chamfer 拟合，输出轨迹点与控制点 x。
mode="stroke"：描边画线（原有 Zhang-Suen 骨架 + 路径追踪），无轨道时回落。

判定口径：drag 看 control.x（display 300 宽）；stroke 看路径端点。
"""
from __future__ import annotations

import os
import io
import cv2
import numpy as np
from solver.curve_track import build as _curve_track_build


def rail_masks(rgb):
    """三种颜色先验的轨道掩膜（亮白 / 蓝灰 / 低饱和），逐个交给拟合去选。"""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    H, S, V = hsv[:, :, 0].astype(int), hsv[:, :, 1].astype(int), hsv[:, :, 2].astype(int)
    cands = [
        ((S < 85) & (V > 185)),                                  # 亮白轨道
        ((S < 80) & (V > 105) & (V < 232) & (H > 138) & (H < 179)),  # 蓝灰轨道
        ((S < 70) & (V > 90) & (V < 225)),                        # 低饱和轨道
    ]
    out = []
    for m in cands:
        mm = (m.astype(np.uint8)) * 255
        mm = cv2.morphologyEx(mm, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(mm, 8)
        keep = np.zeros_like(mm)
        for i in range(1, n):
            if st[i][4] >= 200:
                keep[lab == i] = 255
        if keep.any():
            out.append(keep)
    # 结构先验：细线 top-hat + Sobel，颜色随厂商变时靠形状兜底
    try:
        g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, k)
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)
        lm = (((th > 18) | (mag > 120)).astype(np.uint8)) * 255
        lm = cv2.morphologyEx(lm, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        if lm.any():
            out.append(lm)
    except Exception:
        pass
    return out


def _bezier(P0, C, P2, n=64):
    t = np.linspace(0, 1, n).reshape(-1, 1)
    return ((1 - t) ** 3) * P0 + 3 * t * (1 - t) * C + (t ** 3) * P2


def fit_rail(rgb, m=None, want_ep=False):
    """拟合轨道；返回 (control(cx,cy), score, path, coverage) 或四元 None。

    want_ep=True 时额外返回 (P0, P2) 端点，供响应核复用。
    """
    h, w = rgb.shape[:2]
    if m is None:
        ms = rail_masks(rgb)
        m = ms[0] if ms else np.zeros((h, w), np.uint8)
    ys, xs = np.nonzero(m)
    if len(xs) < 150:
        return (None, None, None, 0.0, None) if want_ep else (None, None, None, 0.0)
    cols = np.unique(xs)
    x0, x2 = int(cols.min()), int(cols.max())
    if x2 - x0 < w * 0.55:
        return (None, None, None, 0.0, None) if want_ep else (None, None, None, 0.0)
    y0 = float(np.median(ys[xs == x0]))
    y2 = float(np.median(ys[xs == x2]))
    P0 = np.array([x0, y0], float)
    P2 = np.array([x2, y2], float)
    dt = cv2.distanceTransform((m == 0).astype(np.uint8), cv2.DIST_L2, 3)

    def score(cx, cy, n=48):
        c = _bezier(P0, np.array([cx, cy], float), P2, n)
        xi = np.clip(c[:, 0].astype(int), 0, w - 1)
        yi = np.clip(c[:, 1].astype(int), 0, h - 1)
        return float(dt[yi, xi].mean())

    best = (1e9, None)
    for cy in range(0, h + 1, 10):
        for cx in range(0, w + 1, 10):
            s = score(cx, cy)
            if s < best[0]:
                best = (s, (cx, cy))
    bx, by = best[1]
    for cy in range(max(0, by - 10), min(h, by + 10) + 1, 2):
        for cx in range(max(0, bx - 10), min(w, bx + 10) + 1, 2):
            s = score(cx, cy, 96)
            if s < best[0]:
                best = (s, (cx, cy))
    cx, cy = best[1]
    path = _bezier(P0, np.array([cx, cy], float), P2, 40)
    xspan = float(path[-1][0] - path[0][0])
    coverage = xspan / max(1.0, x2 - x0)
    if want_ep:
        return (cx, cy), best[0], path, coverage, (P0, P2)
    return (cx, cy), best[0], path, coverage





def strip_bounds(rgb, thresh=0.6):
    """列向梯度峰 -> 竖条边界；不足 2 个峰就当成整条。"""
    import cv2, io, numpy as np
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    col = np.abs(np.diff(g, axis=1)).mean(axis=0)
    if col.max() <= 0:
        return [(0, rgb.shape[1])]
    col = (col - col.min()) / (col.max() - col.min() + 1e-6)
    peaks = [x + 1 for x in range(1, len(col) - 1)
             if col[x] > thresh and col[x] >= col[x - 1] and col[x] >= col[x + 1]]
    if len(peaks) < 2:
        return [(0, rgb.shape[1])]
    # 只留间距 >= 图宽 8% 的峰，避免重复
    keep = [peaks[0]]
    for p in peaks[1:]:
        if p - keep[-1] >= rgb.shape[1] * 0.04:
            keep.append(p)
    if len(keep) < 2:
        return [(0, rgb.shape[1])]
    cuts = [0] + keep + [rgb.shape[1]]
    return [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1) if cuts[i + 1] - cuts[i] > 20]


def fit_segments(rgb, max_segments=16):
    """逐条独立拟合：每条只用自己的掩膜，输出 N 段轨迹。"""
    import cv2, numpy as np
    out = []
    for (x0, x1) in strip_bounds(rgb)[:max_segments]:
        sub = rgb[:, x0:x1]
        cand = []
        for m in rail_masks(sub):
            ctrl, sc, path, cov = fit_rail(sub, m)
            if ctrl is None:
                continue
            area = float((m > 0).sum())
            plen = 0.0
            for i2 in range(1, len(path)):
                plen += float(((path[i2][0] - path[i2-1][0]) ** 2 + (path[i2][1] - path[i2-1][1]) ** 2) ** 0.5)
            thick = area / max(1.0, plen)
            cand.append((ctrl, sc, path, cov, thick))
        if not cand:
            continue
        thin = [c for c in cand if c[4] <= 25.0]
        pool = thin or cand
        ctrl, sc, path, cov, thick = min(pool, key=lambda c: c[1])
        w = x1 - x0
        out.append({
            "x0": int(x0), "x1": int(x1),
            "control": [int(ctrl[0]), int(ctrl[1])],
            "moveX": round(ctrl[0] * 300.0 / max(w, 1), 1),
            "fit": round(float(sc), 3),
            "xspan": round(float(path[-1][0] - path[0][0]), 1),
            "span_ratio": round(float((path[-1][0] - path[0][0]) / max(1, w)), 3),
            "edge_dist": round(float(np.median([min(pt[0], w - pt[0]) for pt in path])), 1),
            "thickness": round(float(thick), 1),
            "coverage": round(float(cov), 3),
            "path": [{"x": round(float(x), 1), "y": round(float(y), 1)} for x, y in path],
        })
    return out



# ---------------------------------------------------------------- v6 曲线核
# 多方向线匹配滤波 + 逐列 DP 寻迹 + 六参数联合最小二乘 + 法向剖面对比度选型。
# 端点由轨迹显著段给出，控制点 P1=P2=C 由整体拟合解出；moveX = C.x*300/W。
_V6_ANG = list(range(0, 180, 15))
_V6_KER = None


def _v6_kernels(L=15, Wd=3):
    global _V6_KER
    if _V6_KER is not None:
        return _V6_KER
    ks = []
    for a in _V6_ANG:
        m = np.zeros((L + 4, L + 4), np.float32)
        c0 = (L + 4) // 2
        m[c0 - Wd // 2:c0 + Wd // 2 + 1, 2:L + 2] = 1.0
        R = cv2.getRotationMatrix2D(((L + 4) / 2 - 0.5, (L + 4) / 2 - 0.5), a, 1.0)
        m = cv2.warpAffine(m, R, (L + 4, L + 4), flags=cv2.INTER_NEAREST)
        if m.sum() <= 0:
            continue
        m = m / m.sum()
        m = m - m.mean() * (m > 0)
        m = m - m.mean()
        ks.append(m.astype(np.float32))
    _V6_KER = ks
    return ks


def _v6_line_maps(rgb):
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), 0.8)
    pos = None
    neg = None
    for k in _v6_kernels():
        r = cv2.filter2D(g, cv2.CV_32F, k, borderType=cv2.BORDER_REPLICATE)
        pos = r if pos is None else np.maximum(pos, r)
        neg = r if neg is None else np.minimum(neg, r)
    return {"lineP": pos, "lineN": -neg}


def _v6_maps(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    Hh, Ss, Vv = hsv[:, :, 0].astype(int), hsv[:, :, 1].astype(int), hsv[:, :, 2].astype(int)
    minc = rgb.min(axis=2).astype(np.float32)
    k51 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (51, 51))
    out = {
        "bright": cv2.morphologyEx(minc, cv2.MORPH_TOPHAT, k51),
        "darkV": (255.0 - hsv[:, :, 2]).astype(np.float32),
        "lowS": (255.0 - hsv[:, :, 1]).astype(np.float32),
    }
    out.update(_v6_line_maps(rgb))
    return {k: cv2.GaussianBlur(np.maximum(v, 0), (3, 3), 0) for k, v in out.items()}


def _v6_dp(resp, k=5, lam=0.30, endpoints=None):
    H, W = resp.shape
    r = resp.astype(np.float64)
    r = (r - r.min()) / max(1e-6, r.max() - r.min())
    neg = -r
    INF = 1e9
    offs = np.arange(-k, k + 1)
    pen = lam * np.abs(offs)
    cost = neg[:, 0].copy()
    if endpoints is not None:
        cost += np.minimum(1e6, 1000 * np.abs(np.arange(H) - endpoints[0]))
    back = np.zeros((W, H), np.int16)
    idxH = np.arange(H)
    for x in range(1, W):
        ext = np.empty(H + 2 * k, np.float64)
        ext[:k] = INF
        ext[k:k + H] = cost
        ext[k + H:] = INF
        cand = np.empty((len(offs), H), np.float64)
        for i, o in enumerate(offs):
            cand[i] = ext[k + o:k + o + H] + pen[i]
        j = cand.argmin(0)
        cost = cand[j, idxH] + neg[:, x]
        back[x] = offs[j]
    y = int(np.argmin(cost)) if endpoints is None else int(round(endpoints[1]))
    ys = np.zeros(W, np.int32)
    ys[W - 1] = y
    for x in range(W - 1, 0, -1):
        ys[x - 1] = ys[x] + int(back[x, ys[x]])
    return ys


def _v6_bez(t, P0, C, P3):
    t = np.asarray(t, np.float64)[:, None]
    return (((1 - t) ** 3) * np.asarray(P0, float) + 3 * (1 - t) ** 2 * t * np.asarray(C, float)
            + 3 * (1 - t) * t ** 2 * np.asarray(C, float) + (t ** 3) * np.asarray(P3, float))


def _v6_ymodel(xq, P0, C, P3):
    tt = np.linspace(0, 1, 601)
    cur = _v6_bez(tt, P0, C, P3)
    o = np.argsort(cur[:, 0])
    xu, ui = np.unique(cur[o, 0], return_index=True)
    return np.interp(xq, xu, cur[o, 1][ui])


def _v6_fit(xs, yv):
    from scipy.optimize import least_squares
    lo = np.array([xs[0] - 45, yv[0] - 70, xs.min() - 45, -600, xs[-1] - 45, yv[-1] - 70], float)
    hi = np.array([xs[0] + 45, yv[0] + 70, xs.max() + 45, 1000, xs[-1] + 45, yv[-1] + 70], float)
    p0 = np.clip(np.concatenate([np.array([xs[0], yv[0]]),
                                 np.array([0.5 * (xs.min() + xs.max()), float(np.max(yv))]),
                                 np.array([xs[-1], yv[-1]])]), lo + 1e-6, hi - 1e-6)

    def res(p):
        return _v6_ymodel(xs, p[0:2], p[2:4], p[4:6]) - yv

    r = least_squares(res, p0, bounds=(lo, hi), loss="soft_l1", f_scale=2.0, max_nfev=400)
    return r.x, r.fun


def _v6_sample(img, x, y):
    H, W = img.shape
    x = np.clip(x, 0, W - 1.001)
    y = np.clip(y, 0, H - 1.001)
    x0 = x.astype(np.int32); y0 = y.astype(np.int32)
    x1 = np.minimum(x0 + 1, W - 1); y1 = np.minimum(y0 + 1, H - 1)
    fx = x - x0; fy = y - y0
    return (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x1] * fx * (1 - fy)
            + img[y1, x0] * (1 - fx) * fy + img[y1, x1] * fx * fy)


def _v6_candidates(rgb):
    H, W = rgb.shape[:2]
    maps = _v6_maps(rgb)
    out = []
    for name, r0 in maps.items():
        if float(np.max(r0)) <= 1e-6:
            continue
        r = cv2.GaussianBlur(np.maximum(r0.astype(np.float32), 0), (0, 0), 1.4)
        ys = _v6_dp(r)
        rv = r[ys, np.arange(W)].astype(np.float64)
        med = float(np.median(r)); mad = float(np.median(np.abs(r - med)))
        mad = max(mad, 0.02 * float(r.max()) + 1e-6)
        gi = np.nonzero(rv >= float(np.percentile(rv, 30)))[0]
        if len(gi) < 40:
            continue
        a, b = int(gi[0]), int(gi[-1])
        if b - a < 0.5 * W:
            continue
        xs = np.arange(a, b + 1, dtype=float)
        yv = np.convolve(ys[a:b + 1].astype(float), np.ones(9) / 9.0, mode="same")
        yv[:4] = ys[a:a + 4]; yv[-4:] = ys[b - 3:b + 1]
        par, fun = _v6_fit(xs, yv)
        for _ in range(2):
            m = _v6_ymodel(xs, par[0:2], par[2:4], par[4:6])
            inl = np.abs(m - yv) <= 4.0
            if inl.sum() < 60:
                break
            p2, f2 = _v6_fit(xs[inl], yv[inl])
            if not np.all(np.isfinite(p2)):
                break
            par, fun = p2, f2
        if not np.all(np.isfinite(par)):
            continue
        rms = float(np.sqrt(np.mean(fun ** 2)))
        tt = np.linspace(0, 1, 241)
        cur = _v6_bez(tt, par[0:2], par[2:4], par[4:6])
        d = np.gradient(cur, axis=0)
        nv = np.stack([-d[:, 1], d[:, 0]], 1)
        nv /= (np.linalg.norm(nv, axis=1, keepdims=True) + 1e-9)
        on = _v6_sample(r, cur[:, 0], cur[:, 1]).astype(np.float64)
        off = np.mean([_v6_sample(r, cur[:, 0] + nv[:, 0] * dl, cur[:, 1] + nv[:, 1] * dl)
                       for dl in (-10.0, -6.0, 6.0, 10.0)], axis=0)
        out.append({
            "response": name, "par": [float(v) for v in par], "rms": rms,
            "con": float((on.mean() - off.mean()) / mad),
            "con_frac": float(np.mean(on - off > mad)),
            "span": (b - a + 1) / W, "seg": [a, b],
            "moveX": float(par[2]) * 300.0 / W, "cur": cur,
        })
    return out


def _solve_v6(rgb):
    """v6 主估计；无可用候选返回 None（调用方回落旧轨道逻辑）。"""
    try:
        cs = _v6_candidates(rgb)
    except Exception:
        return None
    if not cs:
        return None
    best = max(cs, key=lambda c: 2.0 * c["con_frac"] - 0.35 * c["rms"])
    if best["con_frac"] < 0.40 or best["span"] < 0.45:
        return None
    W = rgb.shape[1]
    par = best["par"]
    path = _v6_bez(np.linspace(0, 1, 48), par[0:2], par[2:4], par[4:6])
    l1 = bool(best["con_frac"] >= 0.50 and best["rms"] <= 3.5 and best["span"] >= 0.50)
    return {"code": 0, "mode": "drag", "engine": "1024_rail_v6",
            "segments": [], "usable_segments": 1 if l1 else 0,
            "control": [int(round(par[2])), int(round(par[3]))],
            "moveX": round(best["moveX"], 1),
            "fit_score": round(float(best["rms"]), 3),
            "coverage": round(float(best["span"]), 3),
            "response": best["response"],
            "con_frac": round(float(best["con_frac"]), 3),
            "endpoints": [[round(par[0], 1), round(par[1], 1)], [round(par[4], 1), round(par[5], 1)]],
            "l1": l1,
            "path": [{"x": round(float(x), 1), "y": round(float(y), 1)} for x, y in path],
            "count": len(path),
            **_track_payload([(float(x), float(y)) for x, y in path], W)}


def _solve_endcaps(rgb):
    from scipy.optimize import least_squares
    height, width = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = (((hsv[:, :, 1] < 85) & (hsv[:, :, 2] > 185)).astype(np.uint8)) * 255
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    for index in range(1, count):
        if stats[index, 4] < 200:
            mask[labels == index] = 0
    ys, xs = np.nonzero(mask)
    if len(xs) < 200:
        return None
    left, right = int(xs.min()), int(xs.max())
    if right - left < width * 0.7:
        return None
    cap_width = max(4, min(12, int(height * 0.025)))
    left_y, right_y = ys[xs <= left + cap_width], ys[xs >= right - cap_width]
    if np.ptp(left_y) > height * 0.15 or np.ptp(right_y) > height * 0.15:
        return None
    A = [left + cap_width * 0.75, float(np.median(left_y))]
    B = [right - cap_width * 0.75, float(np.median(right_y))]
    x0, x1 = int(round(A[0])), int(round(B[0]))
    response = cv2.GaussianBlur(_v6_line_maps(rgb)["lineN"], (0, 0), 1.4)[:, x0:x1 + 1]
    yv = _v6_dp(response, lam=0.08, endpoints=(A[1], B[1]))
    xx = np.arange(x0, x1 + 1, dtype=float)
    def residual(control):
        return _v6_ymodel(xx, A, control, B) - yv
    fit = least_squares(residual, [(A[0] + B[0]) / 2, float(yv.max())],
        bounds=([A[0], 0], [B[0], height * 2.5]), loss="soft_l1", f_scale=3.0, max_nfev=150)
    rms = float(np.sqrt(np.mean(fit.fun ** 2)))
    if not fit.success or rms > height * 0.06:
        return None
    path = _v6_bez(np.linspace(0, 1, 64), A, fit.x, B)
    return {"code": 0, "mode": "drag", "engine": "1024_rail_endcaps",
        "control": [round(float(value), 1) for value in fit.x],
        "moveX": round(float(fit.x[0]) * 300.0 / width, 1),
        "endpoints": [A, B], "fit_score": round(rms, 3),
        "path": [{"x": round(float(x), 1), "y": round(float(y), 1)} for x, y in path],
        "count": len(path), **_track_payload(path, width)}


def solve(img_src, mode="auto"):
    from PIL import Image
    from solver.engines._1015_drawing_canvas import DrawingCanvasSolver
    try:
        from solver.preprocess import load
        rgb = load(img_src, "rgb")
    except Exception:
        rgb = None
    if rgb is not None and mode == "auto":
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        if float((gray > 240).mean()) >= 0.85 and 0.001 < float((gray < 180).mean()) < 0.15:
            mode = "stroke"
    if rgb is not None and mode in ("auto", "drag"):
        anchored = _solve_endcaps(rgb)
        if anchored is not None:
            return anchored
        _r6 = _solve_v6(rgb)
        if _r6 is not None:
            return _r6
        best = None
        for m in rail_masks(rgb):
            ctrl, sc, path, cov = fit_rail(rgb, m)
            if ctrl is None:
                continue
            if best is None or sc < best[1]:
                best = (ctrl, sc, path, cov)
        if best is not None:
            ctrl, sc, path, cov = best
            w = rgb.shape[1]
            segs = fit_segments(rgb)
            usable = [s2 for s2 in segs if s2["fit"] <= 2.0 and s2["coverage"] >= 0.9
                      and s2.get("thickness", 99) <= 25.0
                      and s2.get("span_ratio", 0) >= 0.8
                      and s2.get("edge_dist", 0) >= 8.0]
            if usable:
                _u = min(usable, key=lambda s2: s2["fit"])
                ctrl = (_u["control"][0], _u["control"][1])
                sc, cov = _u["fit"], _u["coverage"]
                path = [(p["x"], p["y"]) for p in _u["path"]]
                w = max(1, int(_u["x1"]) - int(_u["x0"]))
            return {"code": 0, "mode": "drag", "engine": "1024_rail",
                    "segments": segs, "usable_segments": len(usable),
                    "control": [int(ctrl[0]), int(ctrl[1])],
                    "moveX": round(ctrl[0] * 300.0 / max(w, 1), 1),
                    "fit_score": round(float(sc), 3),
                    "coverage": round(float(cov), 3),
                    "path": [{"x": round(float(x), 1), "y": round(float(y), 1)} for x, y in path],
                    "count": len(path),
                    **_track_payload(path, w)}
        if mode == "drag":
            return {"code": -1, "error": "no_rail"}
    res = DrawingCanvasSolver().solve(img_src)
    data = res.get("data") if isinstance(res, dict) else None
    if isinstance(data, dict):
        data = dict(data)
        data["mode"] = "stroke"
        return {"code": res.get("code", 0), "mode": "stroke", "engine": "1024_stroke", **data}
    return {"code": -2, "error": "stroke_failed", "mode": "stroke"}


def _track_payload(path, bg_width):
    try:
        return _curve_track_build(path, bg_width=bg_width)
    except Exception:
        return {}
