# -*- coding: utf-8 -*-
"""极验 icon-click (四代图标点选) 引擎：模板板差分找涂鸦图标 + 轮廓带匹配。

用法:
    from solver.engines._icon_plate import solve_icon_plate
    r = solve_icon_plate(bg_bytes_or_path, [icon1, icon2, icon3])
    -> {"code":0,"type":"click","engine":"icon_plate","data":{"points":[(x,y),...]}}
"""
import io
import os
import numpy as np
import cv2
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from scipy.optimize import linear_sum_assignment
from solver.modelio import ensure as _ensure

BANK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_icon_plates.npz")
N = 96


_CLIP_GATE = 0.05

def _load(src):
    if isinstance(src, np.ndarray):
        return src
    if isinstance(src, bytes):
        return cv2.imdecode(np.frombuffer(src, np.uint8), cv2.IMREAD_COLOR)
    if isinstance(src, str):
        if src.startswith("data:"):
            src = src.split(",", 1)[1]
            import base64
            return cv2.imdecode(np.frombuffer(base64.b64decode(src), np.uint8), cv2.IMREAD_COLOR)
        if os.path.isfile(src):
            return cv2.imread(src, cv2.IMREAD_COLOR)
        import base64
        try:
            return cv2.imdecode(np.frombuffer(base64.b64decode(src.strip().replace(" ", "+")), np.uint8), cv2.IMREAD_COLOR)
        except Exception:
            return None
    if hasattr(src, "read"):
        return cv2.imdecode(np.frombuffer(src.read(), np.uint8), cv2.IMREAD_COLOR)
    raise ValueError("bad image source")


def load_bank(path=BANK):
    d = np.load(path)
    return [d["p%d" % i] for i in range(int(d["n"]))]


def pick_plate(img, plates):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    best = (1e9, None)
    for p in plates:
        d = np.linalg.norm(lab - cv2.cvtColor(p, cv2.COLOR_BGR2LAB).astype(np.float32), axis=2)
        m = float(np.median(d))
        if m < best[0]:
            best = (m, p)
    return best


def residual(img, plate, thr=26):
    d = np.linalg.norm(cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
                       - cv2.cvtColor(plate, cv2.COLOR_BGR2LAB).astype(np.float32), axis=2)
    m = (d > thr).astype(np.uint8) * 255
    # 不做闭运算：同色笔画靠后面的颜色聚类合并，闭运算会把相邻的两枚涂鸦粘成一枚
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2)))
    return m


def candidates(m, img, amin=140, smin=20, smax=104, eps=20, ceps=42, topk=3):
    """残差笔画按 (位置, 颜色) 聚类成涂鸦块；返回含局部 mask 的候选。"""
    n, lb, st, _ = cv2.connectedComponentsWithStats(m, 8)
    comps = []
    for i in range(1, n):
        a = int(st[i][4])
        x, y, w, h = st[i][:4]
        if a < 4 or max(w, h) > 120:
            continue
        ys, xs = np.nonzero(lb == i)
        comps.append(dict(label=i, a=a, c=(xs.mean(), ys.mean()),
                          bbox=(int(x), int(y), int(w), int(h)), col=img[ys, xs].mean(0)))
    par = list(range(len(comps)))

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a

    for i in range(len(comps)):
        for j in range(i + 1, len(comps)):
            A, B = comps[i], comps[j]
            if abs(A["c"][0] - B["c"][0]) > eps or abs(A["c"][1] - B["c"][1]) > eps:
                continue
            if np.linalg.norm(A["col"] - B["col"]) > ceps:
                continue
            ra, rb = find(i), find(j)
            if ra != rb:
                par[rb] = ra
    buckets = {}
    for i in range(len(comps)):
        buckets.setdefault(find(i), []).append(i)
    out = []
    for root, idxs in buckets.items():
        area = sum(comps[i]["a"] for i in idxs)
        if area < amin:
            continue
        x0 = min(comps[i]["bbox"][0] for i in idxs)
        y0 = min(comps[i]["bbox"][1] for i in idxs)
        x1 = max(comps[i]["bbox"][0] + comps[i]["bbox"][2] for i in idxs)
        y1 = max(comps[i]["bbox"][1] + comps[i]["bbox"][3] for i in idxs)
        bw, bh = x1 - x0, y1 - y0
        if not (smin <= bw <= smax and smin <= bh <= smax):
            continue
        sub = np.zeros((bh, bw), np.uint8)
        for i in idxs:
            x, y, w, h = comps[i]["bbox"]
            piece = (lb[y:y + h, x:x + w] == comps[i]["label"]).astype(np.uint8) * 255
            sub[y - y0:y - y0 + h, x - x0:x - x0 + w] |= piece
        out.append(dict(a=int(area), c=((x0 + x1) // 2, (y0 + y1) // 2),
                        bbox=(int(x0), int(y0), int(bw), int(bh)), mask=sub))
    out.sort(key=lambda t: -t["a"])
    keep = []
    for d in out:
        if all(abs(d["c"][0] - e["c"][0]) > 14 or abs(d["c"][1] - e["c"][1]) > 14 for e in keep):
            keep.append(d)
    return keep[:topk]


def _mask_of(src):
    if isinstance(src, str) and src.strip().lower().startswith("data:"):
        import base64
        _b = base64.b64decode(src.split(",", 1)[1])
        im = cv2.imdecode(np.frombuffer(_b, np.uint8), cv2.IMREAD_UNCHANGED)
    elif isinstance(src, str):
        im = cv2.imread(src, cv2.IMREAD_UNCHANGED)
    elif isinstance(src, bytes):
        im = cv2.imdecode(np.frombuffer(src, np.uint8), cv2.IMREAD_UNCHANGED)
    else:
        im = src if isinstance(src, np.ndarray) else _load(src)
    if im is None:
        return None
    if im.ndim == 4:
        m = (im[:, :, 3] > 110).astype(np.uint8)
        if m.sum() < 40:
            m = (cv2.cvtColor(im[:, :, :3], cv2.COLOR_BGR2GRAY) < 110).astype(np.uint8)
    elif im.ndim == 3:
        if im.shape[2] == 4:
            m = (im[:, :, 3] > 110).astype(np.uint8)
        else:
            m = (cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) < 110).astype(np.uint8)
            if m.mean() > 0.5:
                m = 1 - m
    else:
        m = (im < 110).astype(np.uint8)
    return m


def _norm(mask, n=N, inner_pad=8):
    m = (mask > 0).astype(np.uint8)
    ys, xs = np.nonzero(m)
    if len(xs) < 30:
        return None
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    sub = (m[y0:y1, x0:x1] * 255).astype(np.uint8)
    h, w = sub.shape
    s = (n - inner_pad) / float(max(h, w))
    sub = cv2.resize(sub, (max(2, int(round(w * s))), max(2, int(round(h * s)))), interpolation=cv2.INTER_NEAREST)
    out = np.zeros((n, n), np.uint8)
    out[(n - sub.shape[0]) // 2:(n - sub.shape[0]) // 2 + sub.shape[0],
        (n - sub.shape[1]) // 2:(n - sub.shape[1]) // 2 + sub.shape[1]] = sub
    return out > 127


def _fill(mask):
    m = (mask > 0).astype(np.uint8)
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), 1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    n, lb, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n < 2:
        return None
    m = (lb == 1 + int(np.argmax(st[1:, 4]))).astype(np.uint8)
    return ndi.binary_fill_holes(m).astype(np.uint8)


def _holes(mask):
    """Interior negative space of a stroke/silhouette mask (binary 0/1)."""
    m = (mask > 0).astype(np.uint8)
    if m.sum() < 20:
        return None
    n, lb, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n < 2:
        return None
    m = (lb == 1 + int(np.argmax(st[1:, 4]))).astype(np.uint8)
    filled = ndi.binary_fill_holes(m).astype(np.uint8)
    holes = (filled > 0) & (m == 0)
    if holes.sum() < 10:
        return None
    return holes.astype(np.uint8)


def _hole_hist(holes, grid=4):
    ys, xs = np.nonzero(holes)
    if len(xs) < 10:
        return None
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    w = max(1, x1 - x0); h = max(1, y1 - y0)
    gx = np.clip(((xs - x0) * grid // w), 0, grid - 1)
    gy = np.clip(((ys - y0) * grid // h), 0, grid - 1)
    hist = np.zeros((grid, grid), np.float64)
    for a, b in zip(gy, gx):
        hist[a, b] += 1
    hist = hist.ravel()
    s = hist.sum()
    return hist / s if s > 0 else None


def _hole_sim(pmask, doodle_stroke):
    hp = _holes(pmask); hd = _holes(doodle_stroke)
    if hp is None or hd is None:
        return 0.0
    a = _hole_hist(hp); b = _hole_hist(hd)
    if a is None or b is None:
        return 0.0
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0


def _unit(pts):
    c = pts.mean(0)
    q = pts - c
    return q / max(float(np.sqrt((q ** 2).sum(1)).mean()), 1e-6)


def _band_score(doodle_pts, prompt_edge, angs=range(-10, 11, 4), scales=(0.92, 1.0, 1.08)):
    tb = cKDTree(prompt_edge)
    ta = cKDTree(doodle_pts)
    best = -9.0
    for ang in angs:
        th = np.deg2rad(ang)
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        for s in scales:
            q = (prompt_edge * s) @ R.T
            d1, _ = tb.query(doodle_pts, k=1)
            d2, _ = ta.query(q, k=1)
            v = 0.55 * float(np.mean(d1 < 0.10)) + 0.45 * float(np.mean(d2 < 0.10))
            if v > best:
                best = v
    return best


def _iou(a, b, angs=(-8, -4, 0, 4, 8)):
    ya, xa = np.nonzero(a)
    best = 0.0
    for ang in angs:
        M = cv2.getRotationMatrix2D((b.shape[1] / 2.0 - 0.5, b.shape[0] / 2.0 - 0.5), ang, 1.0)
        r = cv2.warpAffine(b.astype(np.uint8) * 255, M, (b.shape[1], b.shape[0]), flags=cv2.INTER_NEAREST) > 127
        if r.sum() < 20:
            continue
        yr, xr = np.nonzero(r)
        r2 = np.roll(np.roll(r, int(round(ya.mean() - yr.mean())), 0), int(round(xa.mean() - xr.mean())), 1)
        best = max(best, (a & r2).sum() / float(max((a | r2).sum(), 1)))
    return best


_CLIP = None
_CLIP_TRIED = False


def _clip_model():
    """Lazy local CLIP-B/32 (openai weights). Returns (model, transform) or None."""
    global _CLIP, _CLIP_TRIED
    if _CLIP is not None or _CLIP_TRIED:
        return _CLIP
    _CLIP_TRIED = True
    try:
        import glob
        import torch
        import open_clip
        from safetensors.torch import load_file
        m, _, tf = open_clip.create_model_and_transforms("ViT-B-32", pretrained=None)
        sd = None
        for cand in glob.glob(os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                "__cache", "hf", "hub", "models--timm--vit_base_patch32_clip_224.openai",
                "snapshots", "*", "open_clip_model.safetensors")):
            sd = load_file(cand)
            break
        if sd is not None:
            m.load_state_dict(sd, strict=False)
        else:
            vis = _ensure(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                               "cnn", "rot1009_clip_visual_fp16.pt"))
            if not os.path.isfile(vis):
                return None
            v = torch.load(vis, map_location="cpu")
            m.visual.load_state_dict({k: x.float() for k, x in v.items()}, strict=True)
        m.eval()
        try:
            torch.set_num_threads(min(8, os.cpu_count() or 4))
        except Exception:
            pass
        _CLIP = (m, tf)
    except Exception:
        _CLIP = None
    return _CLIP


def _pil_prompt(pmask, gray=True):
    from PIL import Image
    a = pmask > 0
    out = np.full((pmask.shape[0], pmask.shape[1], 3), 255, np.uint8)
    out[a] = 120 if gray else 0
    return Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))


def _pil_cand(img, cand, pad=6):
    from PIL import Image
    x, y, w, h = cand["bbox"]
    mk = cand["mask"] > 0
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(img.shape[1], x + w + pad), min(img.shape[0], y + h + pad)
    crop = img[y0:y1, x0:x1]
    m = np.zeros(crop.shape[:2], bool)
    m[y - y0:y - y0 + h, x - x0:x - x0 + w] = mk
    out = np.full_like(crop, 255)
    out[m] = 0
    return Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))


def _clip_scores(img, cand, pmask):
    """Cosine matrix (3 x n) between gray prompt silhouettes and black candidate silhouettes."""
    cm = _clip_model()
    if cm is None:
        return None
    import torch
    model, tf = cm
    pils = [_pil_prompt(p, True) for p in pmask] + [_pil_cand(img, d) for d in cand]
    with torch.no_grad():
        x = torch.stack([tf(p) for p in pils])
        f = model.encode_image(x)
        f = f / f.norm(dim=-1, keepdim=True)
    f = f.cpu().numpy()
    return f[:3] @ f[3:].T


def _perm_margin(S):
    import itertools
    best = (-1e9, None, -1e9)
    for p in itertools.permutations(range(3)):
        v = float(sum(S[i, p[i]] for i in range(3)))
        if v > best[0]:
            best = (v, p, best[0])
    return (best[0] - best[2]) / (abs(best[0]) + 1e-9), best[1]


def solve_icon_plate(img_src, icons, bank=BANK, plate_max_med=34.0, conf_min=0.0, topk=3, hole_w=0.0, use_clip=False):
    """img_src: 300x200 background; icons: 3 reference icons (paths/bytes/arrays)."""
    img = _load(img_src)
    if img is None:
        return {"code": -1, "error": "bg load failed"}
    h, w = img.shape[:2]
    if abs(w / float(h) - 1.5) > 0.18:
        return {"code": -1, "error": "not a 3:2 icon-click board"}
    if img.shape[:2] != (200, 300):
        img = cv2.resize(img, (300, 200))
    try:
        plates = load_bank(bank)
    except Exception as e:
        return {"code": -1, "error": "plate bank missing: %s" % e}
    med, plate = pick_plate(img, plates)
    if plate is None or med > plate_max_med:
        return {"code": -1, "error": "unknown template (median=%.1f)" % med}
    m = residual(img, plate)
    cand = candidates(m, img, topk=topk)
    if len(cand) < 3:
        return {"code": -1, "error": "candidates=%d" % len(cand), "engine": "icon_plate"}
    pmask = [_mask_of(ic) for ic in icons]
    if any(p is None for p in pmask):
        return {"code": -1, "error": "icon decode failed"}
    psil = [_norm(p) for p in pmask]
    pedge = []
    for p in pmask:
        e = p - cv2.erode(p, np.ones((3, 3), np.uint8))
        ys, xs = np.nonzero(e)
        if len(xs) < 20:
            return {"code": -1, "error": "icon edge empty"}
        P = np.stack([xs, ys], 1).astype(np.float64)
        P = _unit(P)
        idx = np.linspace(0, len(P) - 1, min(220, len(P))).astype(int)
        pedge.append(P[idx])
    dicon, dstroke = [], []
    for d in cand:
        crop = d["mask"]
        dicon.append(_fill(crop))
        ys, xs = np.nonzero(crop > 0)
        dstroke.append(_unit(np.stack([xs, ys], 1).astype(np.float64)) if len(xs) >= 30 else None)
    if any(d is None for d in dicon) or any(d is None for d in dstroke):
        return {"code": -1, "error": "doodle mask empty"}
    n = min(len(cand), max(3, int(topk)))
    S = np.zeros((3, n))
    for i in range(3):
        if psil[i] is None:
            return {"code": -1, "error": "icon silhouette empty"}
        for j in range(n):
            s = np.sqrt(psil[i].sum() / float(max(dicon[j].sum(), 1)))
            mm = cv2.resize(dicon[j] * 255, (max(2, int(round(dicon[j].shape[1] * s))),
                                             max(2, int(round(dicon[j].shape[0] * s)))),
                            interpolation=cv2.INTER_NEAREST) > 127
            a = _norm(mm)
            iou = 0.0 if a is None else _iou(psil[i], a)
            S[i, j] = iou + 0.8 * _band_score(dstroke[j], pedge[i])
            if hole_w:
                S[i, j] += float(hole_w) * _hole_sim(pmask[i], cand[j]["mask"])
    S_use = S
    try:
        Sc = _clip_scores(img, cand, pmask) if use_clip else None
        if Sc is not None and Sc.shape == S.shape and len(cand) == 3:
            zs = (Sc - Sc.mean()) / (Sc.std() + 1e-9)
            zg = (S - S.mean()) / (S.std() + 1e-9)
            mg, _ = _perm_margin(zs)
            S_use = zs if mg >= _CLIP_GATE else zg
    except Exception:
        S_use = S
    r, c = linear_sum_assignment(-S_use)
    conf = 9.0
    S = S_use
    for i in range(3):
        row = np.sort(S[i])[::-1]
        conf = min(conf, float(row[0] - row[1]) if len(row) > 1 else 9.0)
    pts = [cand[c[i]]["c"] for i in range(3)]
    out = {"code": 0, "type": "click", "engine": "icon_plate",
           "data": {"points": [{"x": int(p[0]), "y": int(p[1])} for p in pts], "count": 3},
           "conf": round(conf, 4), "plate_median": round(med, 2)}
    if conf < conf_min:
        out["code"] = -1
        out["error"] = "low confidence %.4f" % conf
    return out

