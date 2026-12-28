# -*- coding: utf-8 -*-
"""点选类通用适配层 —— vendored MgArcher/Text_select_captcha v8.

四种用法：
1. solve_text(img, words)       目标字已知 -> 渲染字形编码 + 检测框编码 -> 最优分配
2. solve_text(img, prompt_img=) 题面是图（如 bilibili text_prompt.png）-> 检测题面字 -> 同上
3. solve_templates(img, tmpls)  图标类 -> 用参考图当 prompt 编码 -> 最优分配
4. solve_count / solve_grid     只给数量 / 九宫格编号

检测器是 v8 的 YOLO（classes: target/title/char），编码器是 4 通道（RGB+Sobel）
字形编码，256 维、已 L2 归一化。
"""
from __future__ import annotations

import pathlib
import sys
import threading

import numpy as np

_LOCK = threading.Lock()
_PIPE = None
_VENDOR = pathlib.Path(__file__).resolve().parents[2] / "vendor" / "text_select"
_FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\simsun.ttc",
    r"C:\Windows\Fonts\msyhbd.ttc",
]


def get_pipe():
    global _PIPE
    if _PIPE is None:
        with _LOCK:
            if _PIPE is None:
                if str(_VENDOR) not in sys.path:
                    sys.path.insert(0, str(_VENDOR))
                from src.pipeline import V8Pipeline
                _PIPE = V8Pipeline("v8")
    return _PIPE


def _load_rgb(src):
    from src.imageio import load_rgb
    return load_rgb(src)


def _crop(rgb, box, pad=1):
    x1, y1, x2, y2 = [int(v) for v in box]
    h, w = rgb.shape[:2]
    x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
    x2, y2 = min(w, x2 + pad), min(h, y2 + pad)
    if x2 <= x1 or y2 <= y1:
        return None
    return rgb[y1:y2, x1:x2]


def _font(size, idx=0):
    from PIL import ImageFont
    order = _FONT_CANDIDATES[idx:] + _FONT_CANDIDATES[:idx]
    for p in order:
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            continue
    return ImageFont.load_default()


def render_glyph(ch, size=112, canvas=200, font_idx=0):
    """把单个字符渲染成白底黑字方块，返回 RGB uint8。"""
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (canvas, canvas), (255, 255, 255))
    d = ImageDraw.Draw(im)
    f = _font(int(canvas * 0.75), font_idx)
    bb = d.textbbox((0, 0), ch, font=f)
    w, h = bb[2] - bb[0], bb[3] - bb[1]
    d.text(((canvas - w) // 2 - bb[0], (canvas - h) // 2 - bb[1]), ch, font=f,
           fill=(0, 0, 0))
    bb2 = im.getbbox()
    if bb2:
        im = im.crop(bb2)
    side = max(im.size) + 20
    sq = Image.new("RGB", (side, side), (255, 255, 255))
    sq.paste(im, ((side - im.size[0]) // 2, (side - im.size[1]) // 2))
    return np.array(sq.resize((size, size), Image.BICUBIC))


def _embed(pipe, rgbs):
    rgbs = [r for r in rgbs if r is not None and getattr(r, "size", 0)]
    if not rgbs:
        return None
    return pipe.encoder.embed_tensors(pipe.encoder.tensors_from_rgbs(rgbs, pipe.prep))


def detect(img, conf=None, cls=None):
    """检测框。返回 [{x1,y1,x2,y2,cx,cy,score,cls}]，按分数降序。"""
    pipe = get_pipe()
    rgb = _load_rgb(img)
    dets = pipe.detector.detect(rgb, conf=conf) if conf else pipe.detector.detect(rgb)
    out = []
    for d in dets:
        if cls is not None and d.cls != cls:
            continue
        x1, y1, x2, y2 = [int(v) for v in d.box]
        out.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    "cx": (x1 + x2) // 2, "cy": (y1 + y2) // 2,
                    "score": float(d.score), "cls": int(d.cls)})
    out.sort(key=lambda r: -r["score"])
    return out


def _dedupe_dets(dets, iou_thr=0.55, cd_thr=6.0):
    """��⼸���ظ���ͬ���Ƶĸ�� (overlap-pair ��α)��"""
    out = []
    for d in sorted(dets, key=lambda r: -r["score"]):
        dup = False
        for k in out:
            ix = max(0, min(d["x2"], k["x2"]) - max(d["x1"], k["x1"]))
            iy = max(0, min(d["y2"], k["y2"]) - max(d["y1"], k["y1"]))
            inter = ix * iy
            a1 = max(1, (d["x2"] - d["x1"]) * (d["y2"] - d["y1"]))
            a2 = max(1, (k["x2"] - k["x1"]) * (k["y2"] - k["y1"]))
            iou = inter / float(a1 + a2 - inter)
            cd = ((d["cx"] - k["cx"]) ** 2 + (d["cy"] - k["cy"]) ** 2) ** 0.5
            if iou > iou_thr and cd < cd_thr:
                dup = True
                break
        if not dup:
            out.append(d)
    return out


def _fill_perm(sim, perm):
    """分配缺项时，用剩余检测框按最大相似度补齐（只补缺口，不改已定行）。"""
    perm = list(perm)
    used = {j for j in perm if j is not None and j >= 0}
    cand = [j for j in range(sim.shape[1]) if j not in used]
    for i in range(sim.shape[0]):
        if perm[i] is not None and perm[i] >= 0:
            continue
        if not cand:
            break
        best = max(cand, key=lambda j: sim[i, j])
        perm[i] = best
        cand.remove(best)
    return perm


def _assign(pipe, rgb, dets, prompt_rgbs):
    from src.assign import exact_assignment
    pe = _embed(pipe, prompt_rgbs)
    te = _embed(pipe, [_crop(rgb, (d["x1"], d["y1"], d["x2"], d["y2"])) for d in dets])
    if pe is None or te is None or pe.shape[0] == 0 or te.shape[0] == 0:
        return [], []
    sim = pe @ te.T
    perm, _, _margin = exact_assignment(sim)
    if sum(1 for j in perm if j is not None and j >= 0) < sim.shape[0]:
        perm = _fill_perm(sim, perm)
    pts, scores = [], []
    for i, j in enumerate(perm):
        if j is None or j < 0:
            continue
        pts.append({"x": dets[j]["cx"], "y": dets[j]["cy"]})
        scores.append(round(float(sim[i, j]), 4))
    return pts, scores


def _assign_groups(pipe, rgb, dets, groups):
    """groups: [[该字的多张渲染图], ...]；相似度取每字多视角最大值。"""
    from src.assign import exact_assignment
    flat, spans = [], []
    for g in groups:
        spans.append((len(flat), len(flat) + len(g)))
        flat.extend(g)
    pe = _embed(pipe, flat)
    te = _embed(pipe, [_crop(rgb, (d["x1"], d["y1"], d["x2"], d["y2"])) for d in dets])
    if pe is None or te is None:
        return [], []
    sim_all = pe @ te.T
    sim = np.stack([sim_all[a:b].max(axis=0) for a, b in spans]) if len(spans) > 1 else sim_all
    perm, _, _margin = exact_assignment(sim)
    if sum(1 for j in perm if j is not None and j >= 0) < sim.shape[0]:
        perm = _fill_perm(sim, perm)
    pts, scores = [], []
    for i, j in enumerate(perm):
        if j is None or j < 0:
            continue
        pts.append({"x": dets[j]["cx"], "y": dets[j]["cy"]})
        scores.append(round(float(sim[i, j]), 4))
    return pts, scores


def _supplement_tiles(img, rgb, dets, expect, limit_extra=2):
    """已检出数 < expect 时用分块放大补检测框；返回补后的 dets。"""
    if not expect or len(dets) >= expect:
        return dets
    try:
        cand = _tile_detections(img, rgb)
    except Exception:
        return dets
    cand = _dedupe_dets(cand)
    added = 0
    for c in sorted(cand, key=lambda r: -r["score"]):
        if len(dets) >= expect + limit_extra or added >= expect:
            break
        if all((c["cx"] - d["cx"]) ** 2 + (c["cy"] - d["cy"]) ** 2 > 24 ** 2
               for d in dets):
            dets.append(c)
            added += 1
    return dets


def _rotations(ch, angles=(-20, -10, 0, 10, 20)):
    from PIL import Image
    out = []
    for a in angles:
        g = render_glyph(ch)
        if a:
            g = np.array(Image.fromarray(g).rotate(a, resample=Image.BICUBIC,
                                                   fillcolor=(255, 255, 255)))
        out.append(g)
    return out


def _rotations_multi(ch, angles=(-20, -10, 0, 10, 20), fonts=(0, 1, 2, 3)):
    """多字体 + 多旋转：真实站点字体差异大，单字体相似度会挑错重叠字。"""
    from PIL import Image
    out = []
    for fi in fonts:
        base = render_glyph(ch, font_idx=fi)
        for a in angles:
            g = base
            if a:
                g = np.array(Image.fromarray(g).rotate(a, resample=Image.BICUBIC,
                                                       fillcolor=(255, 255, 255)))
            out.append(g)
    return out


def _contrast_boxes(rgb, need=2, max_boxes=14, ref_area=None):
    """低对比字形兜底：局部对比度分割（橄榄绿压深绿背景这类检测器看不见的字）。"""
    import cv2
    f = rgb.astype(np.float32)
    d = np.linalg.norm(f - cv2.GaussianBlur(f, (0, 0), 9), axis=2)
    m = (d > 32).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(m, 8)
    h_img, w_img = rgb.shape[:2]
    out = []
    for i in range(1, n):
        x, y, w, h, ar = (int(v) for v in st[i])
        if ar < 180 or ar > 9000 or w < 14 or h < 14:
            continue
        if not (0.35 < w / float(h) < 3.0):
            continue
        out.append({"x1": x, "y1": y, "x2": min(w_img, x + w), "y2": min(h_img, y + h),
                    "cx": x + w // 2, "cy": y + h // 2, "score": 0.3, "cls": 0, "area": ar})
    # 色相/饱和度偏离兜底：彩色字压彩色背景（橄榄绿压深绿这类）
    try:
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
        H = hsv[:, :, 0] * 2.0
        S = hsv[:, :, 1]
        Hb = cv2.GaussianBlur(H, (0, 0), 15)
        Sb = cv2.GaussianBlur(S, (0, 0), 15)
        dh = np.abs(H - Hb)
        dh = np.minimum(dh, 360 - dh)
        hm = (((dh > 18) & (S > 50)) | (np.abs(S - Sb) > 35)).astype(np.uint8) * 255
        hm = cv2.morphologyEx(hm, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        hm = cv2.morphologyEx(hm, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n2, _, st2, ce2 = cv2.connectedComponentsWithStats(hm, 8)
        for i in range(1, n2):
            x, y, w, h, ar = (int(v) for v in st2[i])
            if ar < 150 or ar > 9000 or w < 14 or h < 14:
                continue
            if not (0.3 < w / float(h) < 3.5):
                continue
            cx, cy = int(ce2[i][0]), int(ce2[i][1])
            if all((cx - o["cx"]) ** 2 + (cy - o["cy"]) ** 2 > 20 ** 2 for o in out):
                out.append({"x1": x, "y1": y, "x2": min(w_img, x + w), "y2": min(h_img, y + h),
                            "cx": cx, "cy": cy, "score": 0.28, "cls": 0, "area": ar})
    except Exception:
        pass
    if ref_area:
        out = [r for r in out if r["area"] <= max(3.0 * ref_area, 4000)]
        out.sort(key=lambda r: abs(np.log((r["area"] + 1.0) / (ref_area + 1.0))))
    else:
        out.sort(key=lambda r: -r["area"])
    return out[:min(max_boxes, max(need, 1) + 4)]


def _tile_detections(img, rgb, grid=2, overlap=0.25, scale=3.0, conf=0.12):
    """分块放大检测：低对比/小字号字形在原图全图检测里会漏，切块 3x 后能出来。

    返回全图坐标的检测框（未跨块去重）。
    """
    import cv2
    h_img, w_img = rgb.shape[:2]
    out = []
    tw = int(w_img / (grid - (grid - 1) * overlap))
    th = int(h_img / (grid - (grid - 1) * overlap))
    step_x = int(tw * (1.0 - overlap))
    step_y = int(th * (1.0 - overlap))
    for gy in range(grid):
        for gx in range(grid):
            x0 = min(gx * step_x, max(0, w_img - tw))
            y0 = min(gy * step_y, max(0, h_img - th))
            x1, y1 = x0 + tw, y0 + th
            crop = rgb[y0:y1, x0:x1]
            if crop.size == 0:
                continue
            big = cv2.resize(crop, None, fx=scale, fy=scale,
                             interpolation=cv2.INTER_CUBIC)
            try:
                dets = get_pipe().detector.detect(big, conf=conf)
            except Exception:
                continue
            for d in dets:
                if int(d.cls) != 0:
                    continue
                bx1, by1, bx2, by2 = [int(v) / scale for v in d.box]
                bx1, by1 = int(bx1 + x0), int(by1 + y0)
                bx2, by2 = int(bx2 + x0), int(by2 + y0)
                if bx2 - bx1 < 10 or by2 - by1 < 10:
                    continue
                out.append({"x1": bx1, "y1": by1, "x2": bx2, "y2": by2,
                            "cx": (bx1 + bx2) // 2, "cy": (by1 + by2) // 2,
                            "score": float(d.score) * 0.9, "cls": 0})
    return out



def _split_strip(rgb, n):
    """把题面条按列方向的墨迹间隙切成 n 段（同字体域，比渲染字库匹配好得多）。"""
    import cv2
    if n <= 0:
        n = 0
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if n <= 0 and rgb.shape[0] >= 12:
        h, w = g.shape
        inset = max(1, h // 15)
        projection = (g[inset:h - inset] < 180).sum(axis=0).astype(float)
        smooth = np.convolve(projection, np.ones(3) / 3, mode="same")
        threshold = float(np.quantile(smooth, 0.23))
        margin = max(8, int(h * 0.45))
        low = np.nonzero(smooth[margin:w - margin] <= threshold)[0] + margin
        groups = np.split(low, np.nonzero(np.diff(low) > 1)[0] + 1) if len(low) else []
        valleys = sorted((min(group, key=lambda x: smooth[x]) for group in groups if len(group)),
                         key=lambda x: smooth[x])
        cuts = []
        for x in valleys:
            if all(abs(x - cut) >= h * 0.5 for cut in cuts):
                cuts.append(int(x))
        cuts = [0] + sorted(cuts) + [w]
        widths = np.diff(cuts)
        if 2 <= len(widths) <= 12 and widths.min() >= h * 0.4 and widths.max() <= 2 * widths.min():
            return [rgb[:, a:b] for a, b in zip(cuts, cuts[1:])]
    ink = 255 - g  # 深色字 -> 高值
    col = (ink > 60).sum(axis=0).astype(float)
    if col.max() > 0:
        col /= col.max()
    runs, start = [], None
    for x in range(len(col)):
        if col[x] > 0.02:
            if start is None:
                start = x
        else:
            if start is not None:
                runs.append((start, x))
                start = None
    if start is not None:
        runs.append((start, len(col)))
    runs = [r for r in runs if r[1] - r[0] >= 5]
    if n <= 0:
        return [rgb[:, a:b] for a, b in runs] if len(runs) >= 2 else []
    if len(runs) == n:
        return [rgb[:, a:b] for a, b in runs]
    w = rgb.shape[1]
    cuts = [round(i * w / n) for i in range(n + 1)]
    return [rgb[:, cuts[i]:cuts[i + 1]] for i in range(n)]

def solve_text(img, words=None, prompt_img=None, max_targets=12, rot_sweep=True, expect=None):
    """文字点选：目标字由 words（字符串/列表）或 prompt_img 提供。"""
    pipe = get_pipe()
    rgb = _load_rgb(img)
    pr_rgb = _load_rgb(prompt_img) if prompt_img is not None else None
    prompt_parts = _split_strip(pr_rgb, int(expect or 0)) if pr_rgb is not None else []
    if not expect and 2 <= len(prompt_parts) <= max_targets:
        expect = len(prompt_parts)
    dets = detect(img, cls=0)
    dets = _dedupe_dets(dets)
    if expect and len(dets) < expect:
        low = detect(img, conf=0.15, cls=0)
        if len(low) >= expect:
            dets = low
    if expect and len(dets) < expect:
        dets = _supplement_tiles(img, rgb, dets, expect)
    if expect and len(dets) < expect:
        areas = sorted(max(1, (d["x2"] - d["x1"]) * (d["y2"] - d["y1"])) for d in dets)
        ref_area = float(areas[len(areas) // 2]) if areas else None
        for e in _contrast_boxes(rgb, expect - len(dets), ref_area=ref_area):
            if len(dets) >= expect + 1:
                break
            if all((e["cx"] - d["cx"]) ** 2 + (e["cy"] - d["cy"]) ** 2 > 30 ** 2 for d in dets):
                dets.append(e)
    dets = dets[:max_targets]
    groups = None
    if not dets:
        return {"code": -1, "error": "no_target_detected"}
    if prompt_img is not None:
        prompt_rgbs = []
        # 题面条：只有知道目标个数时才按墨迹切段（切段保住原生字体）；
        # 不知道个数就回到检测题面字的老路，避免把两个粘连字切错。
        parts = prompt_parts
        prompt_rgbs = [p for p in parts if p is not None and p.size]
        if not prompt_rgbs:
            # 未知目标个数时用低阈值 + 去重：题面条里小字/淡字常被 0.25 阈值漏掉
            pr = detect(prompt_img, conf=0.12, cls=2) if not expect else detect(prompt_img, cls=2)
            pr = _dedupe_dets(pr)
            if not pr:
                pr = detect(prompt_img)
            pr = sorted(pr, key=lambda r: (r["y1"] // 20, r["cx"]))
            prompt_rgbs = [_crop(pr_rgb, (d["x1"], d["y1"], d["x2"], d["y2"])) for d in pr]
        labels = [None] * len(prompt_rgbs)
    else:
        chars = list(words) if isinstance(words, (list, tuple)) else list(str(words or ""))
        chars = [c for c in chars if c and not c.isspace()]
        if not chars:
            return {"code": -1, "error": "no_words"}
        if rot_sweep:
            groups = [_rotations(c) for c in chars]
            prompt_rgbs = [g[0] for g in groups]
        else:
            groups = None
            prompt_rgbs = [render_glyph(c) for c in chars]
        labels = chars
    if not prompt_rgbs:
        return {"code": -1, "error": "no_prompt"}
    if prompt_img is None and groups:
        pts, scores = _assign_groups(pipe, rgb, dets, groups)
    else:
        pts, scores = _assign(pipe, rgb, dets, prompt_rgbs)
    for i, p in enumerate(pts):
        if i < len(labels) and labels[i]:
            p["target"] = labels[i]
    by_center = {(d["cx"], d["cy"]): [d["x1"], d["y1"], d["x2"], d["y2"]] for d in dets}
    boxes = [by_center.get((p["x"], p["y"])) for p in pts]
    return {"code": 0 if pts else -2, "points": pts, "count": len(pts), "boxes": boxes,
            "total": len(prompt_rgbs), "scores": scores, "engine": "text_select_v8",
            "prompt_source": "image_segmentation" if prompt_img is not None else "words"}


def solve_templates(img, templates, max_targets=16):
    """图标点选：templates 为参考图（路径/bytes/ndarray）列表，顺序即点击顺序。

    先走「同域原生模板像素匹配」（多尺度 + 尺度先验 + 唯一分配）；
    没有峰值再退回字形编码器分配。
    """
    try:
        px = solve_templates_pixel(img, templates, max_targets)
        pts0 = px.get("points") or []
        if px.get("code") == 0 and len(pts0) == len(templates):
            worst = min(float(p.get("score", 0)) for p in pts0)
            if worst >= 0.75:
                return px
    except Exception:
        pass
    pipe = get_pipe()
    rgb = _load_rgb(img)
    dets = detect(img, cls=0)[:max_targets]
    if not dets or not templates:
        return {"code": -1, "error": "no_target_or_template"}
    prompt_rgbs = []
    for t in templates:
        try:
            prompt_rgbs.append(_load_rgb(t))
        except Exception:
            continue
    pts, scores = _assign(pipe, rgb, dets, prompt_rgbs)
    return {"code": 0 if pts else -2, "points": pts, "count": len(pts),
            "total": len(templates), "scores": scores, "engine": "text_select_v8_tmpl"}





def _template_peaks(scene_rgb, tmpl, topk=8, wscale=0.6):
    """原生模板峰值：多尺度 TM_CCOEFF_NORMED + 尺度先验（同域时才准）。"""
    import cv2, math
    if tmpl.ndim == 2:
        tmpl = cv2.cvtColor(tmpl, cv2.COLOR_GRAY2RGB)
    if tmpl.shape[2] == 4:
        mask = (tmpl[:, :, 3] > 8).astype(np.float32)
        t = tmpl[:, :, :3]
        ys, xs = np.where(mask > 0)
        if len(xs) < 20:
            return []
        t = t[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        mask = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    else:
        t, mask = tmpl[:, :, :3], None
    g = cv2.cvtColor(scene_rgb, cv2.COLOR_RGB2GRAY)
    t0 = cv2.cvtColor(t, cv2.COLOR_RGB2GRAY)
    out = []
    for s in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4, 1.6, 1.8, 2.0):
        tt = cv2.resize(t0, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s != 1 else t0
        if tt.shape[0] > g.shape[0] or tt.shape[1] > g.shape[1] or tt.shape[0] < 8 or tt.shape[1] < 8:
            continue
        if mask is not None:
            mm = cv2.resize(mask, (tt.shape[1], tt.shape[0]), interpolation=cv2.INTER_NEAREST)
            tt = (tt.astype(np.float32) * mm + 128.0 * (1.0 - mm)).astype(np.uint8)
        try:
            res = cv2.matchTemplate(g, tt, cv2.TM_CCOEFF_NORMED)
        except Exception:
            continue
        res[~np.isfinite(res)] = -1
        kd = cv2.dilate(res, np.ones((15, 15), np.uint8))
        ys, xs = np.where((res >= kd - 1e-9) & (res > 0.25))
        for x, y in zip(xs, ys):
            out.append((float(res[y, x]) * math.exp(-wscale * abs(math.log(s))),
                        int(x + tt.shape[1] // 2), int(y + tt.shape[0] // 2)))
    out.sort(key=lambda z: -z[0])
    ded = []
    for sc, x, y in out:
        if all((x - a) ** 2 + (y - b) ** 2 > 14 ** 2 for _, a, b in ded):
            ded.append((sc, x, y))
        if len(ded) >= topk:
            break
    return ded


def _load_template_rgba(source):
    """模板专用：保留 alpha（剪影/遮罩），不做白底合成。"""
    import cv2
    import base64 as _b64
    from pathlib import Path as _P
    if isinstance(source, np.ndarray):
        a = source
        if a.ndim == 2:
            a = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
        if a.ndim == 3 and a.shape[2] == 3:
            a = np.dstack([a, np.full(a.shape[:2], 255, np.uint8)])
        return cv2.cvtColor(a, cv2.COLOR_BGRA2RGBA)
    data = None
    if isinstance(source, (bytes, bytearray)):
        data = bytes(source)
    elif isinstance(source, (str, _P)):
        s0 = str(source)
        if s0.strip().lower().startswith("data:"):
            data = _b64.b64decode(s0.split(",", 1)[1] if "," in s0 else s0)
        else:
            data = _P(s0).read_bytes()
    if data is None:
        raise TypeError("unsupported template input")
    a = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if a is None:
        raise ValueError("template decode fail")
    if a.ndim == 2:
        a = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
    if a.ndim == 3 and a.shape[2] == 3:
        a = np.dstack([a, np.full(a.shape[:2], 255, np.uint8)])
    return cv2.cvtColor(a, cv2.COLOR_BGRA2RGBA)


def solve_templates_pixel(img, templates, max_targets=16):
    """同域原生模板像素匹配：模板 x 场景 -> 峰值 -> 唯一分配。"""
    from scipy.optimize import linear_sum_assignment
    get_pipe()
    rgb = _load_rgb(img)
    tmpls = []
    for t in templates:
        try:
            if isinstance(t, np.ndarray):
                a = t
                if a.ndim == 3 and a.shape[2] == 3:
                    a = np.dstack([a, np.full(a.shape[:2], 255, np.uint8)])
                tmpls.append(a)
            else:
                tmpls.append(_load_template_rgba(t))
        except Exception:
            continue
    if not tmpls or not templates:
        return {"code": -1, "error": "no_template"}
    pk = [_template_peaks(rgb, t) for t in tmpls]
    if any(len(p) == 0 for p in pk):
        return {"code": -1, "error": "no_peak"}
    cands = []
    for p in pk:
        for _, x, y in p:
            if all((x - a) ** 2 + (y - b) ** 2 > 10 ** 2 for a, b in cands):
                cands.append((x, y))
    sim = np.zeros((len(pk), len(cands)))
    for i, p in enumerate(pk):
        for sc, x, y in p:
            j = min(range(len(cands)), key=lambda k: (cands[k][0] - x) ** 2 + (cands[k][1] - y) ** 2)
            sim[i, j] = max(sim[i, j], sc)
    r, c = linear_sum_assignment(-sim)
    pts = []
    for i, j in zip(r, c):
        if sim[i, j] <= 0:
            continue
        pts.append({"x": int(cands[j][0]), "y": int(cands[j][1]),
                    "score": round(float(sim[i, j]), 4), "index": int(i)})
    return {"code": 0 if pts else -2, "points": pts, "count": len(pts),
            "total": len(tmpls), "engine": "text_select_v8_pixel"}





_REC = None


def _get_rec():
    """PaddleOCR ch_PP-OCRv3 识别器（rapidocr 自带权重），惰性加载。"""
    global _REC
    if _REC is None:
        import yaml
        import rapidocr_onnxruntime as R
        root = __import__("os").path.dirname(R.__file__)
        cfg = yaml.safe_load(open(__import__("os").path.join(root, "config.yaml"), encoding="utf-8"))
        for k in ("Det", "Rec", "Cls"):
            if k in cfg and "model_path" in cfg[k]:
                cfg[k]["model_path"] = __import__("os").path.join(root, cfg[k]["model_path"])
        from rapidocr_onnxruntime.ch_ppocr_v3_rec import TextRecognizer
        _REC = TextRecognizer(cfg["Rec"])
    return _REC


def read_glyph(crop, angles=(-40, -30, -20, -10, 0, 10, 20, 30, 40)):
    """单字识别：旋转扫角 + 3x 放大 + 白边，取置信度最高的读数。"""
    import cv2
    rec = _get_rec()
    best = None
    for a in angles:
        im = crop
        if a:
            m = cv2.getRotationMatrix2D((im.shape[1] / 2.0, im.shape[0] / 2.0), a, 1.0)
            im = cv2.warpAffine(im, m, (im.shape[1], im.shape[0]), flags=cv2.INTER_CUBIC,
                                borderMode=cv2.BORDER_REPLICATE)
        im = cv2.resize(im, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        im = cv2.copyMakeBorder(im, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        try:
            out = rec([im])[0]
        except Exception:
            out = None
        if out and (best is None or out[0][1] > best[1]):
            best = (out[0][0], float(out[0][1]), a)
    return best


def solve_text_ocr(img, words, max_targets=12):
    """认字优先：检测 -> 逐字识别 -> 按题面顺序配对（同域无关，只依赖识别）。"""
    if not words:
        return None
    chars = list(words) if isinstance(words, (list, tuple)) else list(str(words))
    chars = [c for c in chars if c and not c.isspace()]
    if not chars:
        return None
    get_pipe()
    rgb = _load_rgb(img)
    dets = detect(img, cls=0)[:max_targets]
    if len(dets) < len(chars):
        low = detect(img, conf=0.15, cls=0)
        if len(low) >= len(chars):
            dets = low[:max_targets]
    if len(dets) < len(chars):
        dets = _supplement_tiles(img, rgb, dets, len(chars))
    if len(dets) < len(chars):
        return None
    reads = []
    for d in dets:
        crop = _crop(rgb, (d["x1"], d["y1"], d["x2"], d["y2"]), pad=2)
        if crop is None:
            reads.append(None); continue
        reads.append(read_glyph(crop))
    used = set()
    pts = []
    for ch in chars:
        best_j, best_s = -1, -1.0
        for j, r in enumerate(reads):
            if j in used or not r:
                continue
            if r[0] == ch and r[1] > best_s:
                best_j, best_s = j, r[1]
        if best_j < 0:
            return None
        used.add(best_j)
        pts.append({"x": dets[best_j]["cx"], "y": dets[best_j]["cy"],
                    "target": ch, "score": round(best_s, 3)})
    boxes = [[dets[j]["x1"], dets[j]["y1"], dets[j]["x2"], dets[j]["y2"]] for j in used]
    return {"code": 0, "points": pts, "count": len(pts), "total": len(chars),
            "boxes": boxes, "engine": "ocr_read"}


def solve_count(img, count=3):
    """只给数量：按检测分数取前 count 个（点过 / 无感）。"""
    dets = detect(img, cls=0)
    if not dets:
        dets = detect(img)
    dets = dets[: max(1, int(count))]
    pts = [{"x": d["cx"], "y": d["cy"], "score": round(d["score"], 4)} for d in dets]
    return {"code": 0 if pts else -2, "points": pts, "count": len(pts),
            "engine": "text_select_v8_count"}


def solve_grid(img, grid=3):
    """九宫格：检测框映射到 grid×grid 格子编号（1-based，行优先）。"""
    rgb = _load_rgb(img)
    h, w = rgb.shape[:2]
    dets = detect(img, cls=0)
    ids = []
    for d in dets:
        c = min(grid - 1, max(0, int(d["cx"] * grid / w)))
        r = min(grid - 1, max(0, int(d["cy"] * grid / h)))
        idx = r * grid + c + 1
        if idx not in ids:
            ids.append(idx)
    return {"code": 0, "indices": sorted(ids), "count": len(ids),
            "points": [{"x": d["cx"], "y": d["cy"]} for d in dets],
            "engine": "text_select_v8_grid"}

# ---------------------------------------------------------------- v2 融合匹配（2026-12-07）
def _refine_peak(gray, tmpl_gray, mask, x, y, win=22):
    """在 (x,y) 附近小窗口内用细分尺度重搜峰，返回更精确的中心。"""
    import cv2, math
    cx, cy = int(x), int(y)
    h, w = tmpl_gray.shape[:2]
    best = (-9e9, cx, cy)
    for s in (0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15, 1.25):
        tt = cv2.resize(tmpl_gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s != 1.0 else tmpl_gray
        th, tw = tt.shape[:2]
        x0 = max(0, cx - tw // 2 - win); y0 = max(0, cy - th // 2 - win)
        x1 = min(gray.shape[1], cx + tw // 2 + win); y1 = min(gray.shape[0], cy + th // 2 + win)
        if x1 - x0 < tw or y1 - y0 < th:
            continue
        sub = gray[y0:y1, x0:x1]
        if mask is not None:
            mm = cv2.resize(mask, (tw, th), interpolation=cv2.INTER_NEAREST)
            tt = (tt.astype(np.float32) * mm + 128.0 * (1.0 - mm)).astype(np.uint8)
        try:
            res = cv2.matchTemplate(sub, tt, cv2.TM_CCOEFF_NORMED)
        except Exception:
            continue
        res[~np.isfinite(res)] = -1
        _, mx, _, mxloc = cv2.minMaxLoc(res)
        px = x0 + mxloc[0] + tw // 2
        py = y0 + mxloc[1] + th // 2
        # 惩罚偏离起点太远的结果，避免锁到隔壁同形字
        pen = math.exp(-0.5 * ((px - cx) ** 2 + (py - cy) ** 2) / (win * win))
        sc = float(mx) * pen
        if sc > best[0]:
            best = (sc, px, py)
    return best


def solve_templates_pixel2(img, templates, max_targets=16, fuse=True):
    """v2：峰值缺失不再整体失败；补点 + 局部细化 + 嵌入融合。"""
    import cv2
    from scipy.optimize import linear_sum_assignment
    pipe = get_pipe()
    rgb = _load_rgb(img)
    tmpls = []
    for t in templates:
        try:
            if isinstance(t, np.ndarray):
                a = t
                if a.ndim == 3 and a.shape[2] == 3:
                    a = np.dstack([a, np.full(a.shape[:2], 255, np.uint8)])
                tmpls.append(a)
            else:
                tmpls.append(_load_template_rgba(t))
        except Exception:
            continue
    if not tmpls:
        return {"code": -1, "error": "no_template"}
    pk = [_template_peaks(rgb, t) for t in tmpls]
    if all(len(p) == 0 for p in pk):
        return {"code": -1, "error": "no_peak"}

    # 候选池：所有峰按 10px 去重
    cands = []
    for p in pk:
        for _, x, y in p:
            if all((x - a) ** 2 + (y - b) ** 2 > 10 ** 2 for a, b in cands):
                cands.append((x, y))
    sim = np.zeros((len(pk), len(cands)))
    for i, p in enumerate(pk):
        for sc, x, y in p:
            j = min(range(len(cands)), key=lambda k: (cands[k][0] - x) ** 2 + (cands[k][1] - y) ** 2)
            sim[i, j] = max(sim[i, j], sc)

    # 嵌入融合：候选位置裁场景 -> 与模板算相似度，与像素分相乘
    if fuse and len(cands):
        try:
            tvec = _embed(pipe, [cv2.cvtColor(t[:, :, :3], cv2.COLOR_RGB2BGR) for t in tmpls])
            crops, keep = [], []
            for j, (x, y) in enumerate(cands):
                b = 26
                x0, y0 = max(0, x - b), max(0, y - b)
                c = rgb[y0:min(rgb.shape[0], y + b), x0:min(rgb.shape[1], x + b)]
                if c.size == 0:
                    continue
                crops.append(cv2.cvtColor(c, cv2.COLOR_RGB2BGR)); keep.append(j)
            if crops:
                cvec = _embed(pipe, crops)
                M = cvec @ tvec.T
                for k, j in enumerate(keep):
                    for i in range(len(pk)):
                        if sim[i, j] > 0:
                            sim[i, j] *= float(max(0.0, M[k, i]))
        except Exception:
            pass

    n_t = len(tmpls)
    r, c = linear_sum_assignment(-sim)
    chosen = {}
    for i, j in zip(r, c):
        if sim[i, j] > 0:
            chosen[int(i)] = int(j)

    # 补点：没分到的模板取自己最高峰（排除已占用），再不行就复用最近候选
    used = set(chosen.values())
    for i in range(n_t):
        if i in chosen:
            continue
        order = sorted(range(len(cands)), key=lambda k: -sim[i, k]) if len(cands) else []
        pick = next((k for k in order if k not in used and sim[i, k] > 0), None)
        if pick is None and pk[i]:
            _, x, y = pk[i][0]
            pick = min(range(len(cands)), key=lambda k: (cands[k][0] - x) ** 2 + (cands[k][1] - y) ** 2)
        if pick is not None:
            chosen[i] = pick
            used.add(pick)

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    pts = []
    for i in sorted(chosen):
        j = chosen[i]
        x, y = cands[j]
        try:
            t = tmpls[i]
            if t.shape[2] == 4:
                mask = (t[:, :, 3] > 8).astype(np.float32)
                t3 = t[:, :, :3]
            else:
                mask, t3 = None, t[:, :, :3]
            tg = cv2.cvtColor(t3, cv2.COLOR_RGB2GRAY)
            sc, x2, y2 = _refine_peak(gray, tg, mask, x, y)
            if sc > 0.2:
                x, y = x2, y2
        except Exception:
            pass
        pts.append({"x": int(x), "y": int(y),
                    "score": round(float(sim[i, j]), 4), "index": int(i)})
    return {"code": 0 if pts else -2, "points": pts, "count": len(pts),
            "total": n_t, "engine": "text_select_v8_pixel2"}


