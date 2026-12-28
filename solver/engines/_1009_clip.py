# -*- coding: utf-8 -*-
"""1009 rotation engine v2: vendor detect -> two-stage cross-modal upright head.

stage 1: 5 deg grid (72 rot) -> CLIP-B/32 + DINOv2-S/14 -> per-vendor heads
         -> z-score mean -> circular kernel readout (kappa 4) -> coarse phi
stage 2: 2 deg grid inside +-6 deg of coarse phi (7 rot) -> same towers/heads
         -> masked kernel readout -> fine phi
answer: phi for baidu, (360 - phi) for qingtongbu / tianai

Heads trained on the raw-disc (inference) domain, per vendor:
  tools/train_rot1009_2stage_vendor.py
  LOO 32/36 (88.9%), in-sample 34/36 (94.4%)
Inputs:
  - baidu: 152x152 disc image
  - qingtongbu: 360x360 disc image
  - tianai: 230x360 aux disc, or 600x360 scene bg WITH the disc present.
    Offline tianai split: bg holds a black hole, disc lives in aux-01.png
    (API: gap_image / extra.aux). bg alone -> code -1 hint.
Falls back to the legacy PCA engine only when vendor is unknown / model missing.
"""
import os
import cv2
import numpy as np
from solver.modelio import ensure as _ensure

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CNN = os.path.join(ROOT, "cnn")
VISUAL = os.path.join(CNN, "rot1009_clip_visual_fp16.pt")
DINO_CKPT = os.path.join(CNN, "dinov2_vits14_224.safetensors")
if not os.path.isfile(DINO_CKPT):
    DINO_CKPT = os.path.join(ROOT, "__cache", "models", "dinov2_s14", "model.safetensors")
HEADS = os.path.join(CNN, "rot1009_ens2_i.npz")
SIZE = 224
_MODEL = None
_HEADS = None


def detect_vendor(img):
    """Accepts ndarray (load_cv already decoded path/base64/bytes)."""
    if img is None or not hasattr(img, "shape"):
        return None
    h, w = img.shape[:2]
    if abs(h - 152) <= 2 and abs(w - 152) <= 2:
        return "baidu"
    if abs(h - 360) <= 4 and abs(w - 360) <= 4:
        return "qingtongbu"
    # tianai: aux disc ~230x360, or scene bg ~600x360 (also wider 3:2/16:9 at h~360)
    if abs(h - 360) <= 8 and 180 <= w <= 760:
        return "tianai"
    return None


def _load_model():
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    import torch
    from config import CPU_THREADS
    torch.set_num_threads(CPU_THREADS)
    from open_clip.factory import get_model_config
    from open_clip.model import _build_vision_tower
    from open_clip.transform import image_transform_v2, PreprocessCfg
    import timm
    from safetensors.torch import load_file

    cfg_clip = get_model_config("ViT-B-32")
    with torch.device("meta"):
        vis = _build_vision_tower(cfg_clip["embed_dim"], cfg_clip["vision_cfg"])
    sd = torch.load(_ensure(VISUAL), map_location="cpu", mmap=True, weights_only=True)
    vis.load_state_dict({k: v.float() for k, v in sd.items()}, strict=True, assign=True)
    del sd
    tf_clip = image_transform_v2(PreprocessCfg(size=SIZE), is_train=False)
    vis.eval()

    with torch.device("meta"):
        dino = timm.create_model("vit_small_patch14_dinov2.lvd142m",
                                 pretrained=False, num_classes=0, img_size=SIZE)
    dsd = load_file(DINO_CKPT)
    pe = dsd["pos_embed"]
    if pe.shape[1] != dino.pos_embed.shape[1]:
        import torch.nn.functional as F
        tgt = int(round((dino.pos_embed.shape[1] - 1) ** 0.5))
        g = int(round((pe.shape[1] - 1) ** 0.5))
        cls, grid = pe[:, :1], pe[:, 1:].reshape(1, g, g, -1).permute(0, 3, 1, 2)
        grid = F.interpolate(grid, size=(tgt, tgt), mode="bicubic", align_corners=False)
        dsd["pos_embed"] = torch.cat(
            [cls, grid.permute(0, 2, 3, 1).reshape(1, tgt * tgt, -1)], dim=1)
    dino.load_state_dict(dsd, strict=False, assign=True)
    if any(p.is_meta for p in dino.parameters()):
        raise RuntimeError("rotation model weights incomplete")
    del dsd
    dino.eval()

    cfg = timm.data.resolve_data_config({}, model=dino)
    cfg["input_size"] = (3, SIZE, SIZE)
    tf_dino = timm.data.create_transform(**cfg, is_training=False)
    try:
        from config import CPU_THREADS
        torch.set_num_threads(CPU_THREADS)
    except Exception:
        pass
    _MODEL = (vis, dino, tf_clip, tf_dino)
    return _MODEL


def _load_heads():
    global _HEADS
    if _HEADS is None:
        if not os.path.isfile(HEADS):
            return None
        z = np.load(HEADS, allow_pickle=True)
        h = {"coarse_angles": z["coarse_angles"].astype(np.float64),
             "fine_angles": z["fine_angles"].astype(np.float64),
             "kappa": float(z["kappa"]), "window": float(z["window"]),
             "coarse_step": float(z["coarse_step"]), "fine_step": float(z["fine_step"]),
             "vendors": [str(v) for v in z["vendors"]], "w": {}}
        for v in h["vendors"]:
            h["w"][v] = {
                "clip1": (z["clip_%s_coef1" % v].astype(np.float32), float(z["clip_%s_bias1" % v][0])),
                "dino1": (z["dino_%s_coef1" % v].astype(np.float32), float(z["dino_%s_bias1" % v][0])),
                "clip2": (z["clip_%s_coef2" % v].astype(np.float32), float(z["clip_%s_bias2" % v][0])),
                "dino2": (z["dino_%s_coef2" % v].astype(np.float32), float(z["dino_%s_bias2" % v][0])),
            }
        _HEADS = h
    return _HEADS


def _square(img, size=256):
    h, w = img.shape[:2]
    s = max(h, w)
    canvas = np.zeros((s, s, 3), np.uint8)
    canvas[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = img
    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)


def _crop_disc(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    cx, cy = 114.5, 180.0
    if min(img.shape[:2]) > 300:
        cx, cy = img.shape[1] / 2.0, img.shape[0] / 2.0
    best = None
    for p2 in (40, 30, 50):
        try:
            cir = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1.2, minDist=200,
                                   param1=120, param2=p2, minRadius=80, maxRadius=120)
        except Exception:
            cir = None
        if cir is not None:
            c = cir[0][0]
            best = (float(c[0]), float(c[1]))
            break
    if best is not None:
        cx, cy = best
    r = 97.5
    x1, y1 = max(0, int(cx - r)), max(0, int(cy - r))
    x2, y2 = min(img.shape[1], int(cx + r)), min(img.shape[0], int(cy + r))
    return img[y1:y2, x1:x2]


def _has_hole(img):
    """Scene bg (tianai offline split) carries a black circular hole instead of the disc."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    m = (g < 12).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cnts:
        a = cv2.contourArea(c)
        if a < 3000:
            continue
        (cx, cy), r = cv2.minEnclosingCircle(c)
        fill = a / max(1.0, np.pi * r * r)
        if 60 <= r <= 180 and fill > 0.6:
            return True
    return False


def _is_black_disc(crop):
    if crop is None or crop.size == 0:
        return True
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    return float(g.mean()) < 8.0 and float(g.std()) < 4.0


def _rot(img, ang):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _feats(base_bgr, angles):
    """Rotation features for the given angle list: (clip L2, dino L2)."""
    import torch
    from PIL import Image
    vis, dino, tf_clip, tf_dino = _load_model()
    rgb = cv2.cvtColor(_square(base_bgr, 256), cv2.COLOR_BGR2RGB)
    fc, fd = [], []
    with torch.inference_mode():
        from solver.runtime import remaining_time
        for i in range(0, len(angles), 8):
            remaining_time()
            pils = [Image.fromarray(_rot(rgb, float(a)) if a else rgb) for a in angles[i:i + 8]]
            fc.append(vis(torch.stack([tf_clip(p) for p in pils])).float().numpy())
            remaining_time()
            fd.append(dino(torch.stack([tf_dino(p) for p in pils])).float().numpy())
    l2 = lambda x: x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
    return l2(np.concatenate(fc, 0).astype(np.float32)), l2(np.concatenate(fd, 0).astype(np.float32))


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _zs(p):
    return (p - p.mean()) / max(float(p.std()), 1e-8)


def _readout(p, angles, kappa, step, mask=None):
    th = np.deg2rad(angles)
    s = np.exp(kappa * np.cos(th[:, None] - th[None, :])) @ p
    if mask is not None:
        s = np.where(mask, s, -1e9)
    bi = int(np.argmax(s))
    n = len(p)
    y0, y1, y2 = p[(bi - 1) % n], p[bi], p[(bi + 1) % n]
    den = y0 - 2 * y1 + y2
    d = 0.5 * (y0 - y2) / den if den != 0 else 0.0
    return float((angles[bi] + step * float(np.clip(d, -1, 1))) % 360.0)


class ClipRotationSolver:
    def load_cv(self, src):
        from solver.utils import load_to_cv
        return load_to_cv(src)

    def _tianai_disc(self, img, aux):
        if aux is not None:
            a = self.load_cv(aux)
            if a is not None:
                crop = _crop_disc(a)
                if not _is_black_disc(crop):
                    return crop
        if min(img.shape[:2]) <= 300:
            crop = _crop_disc(img)
            return None if _is_black_disc(crop) else crop
        if _has_hole(img):
            return None
        crop = _crop_disc(img)
        return None if _is_black_disc(crop) else crop

    def solve(self, src, aux=None):
        try:
            img = self.load_cv(src)
            if img is None:
                return {"code": -1, "error": "image load failed"}
            vendor = detect_vendor(img)
            if vendor is None:
                return self._fallback(src, "vendor_unknown")
            hh = _load_heads()
            if hh is None:
                return self._fallback(src, "model_missing")
            base = img
            if vendor == "tianai":
                base = self._tianai_disc(img, aux)
                if base is None:
                    return {"code": -1,
                            "error": "tianai_no_disc: bg has no disc; pass aux via gap_image/extra.aux"}
            w = hh["w"][vendor]
            # ---- stage 1: 5 deg coarse ----
            Xc, Xd = _feats(base, hh["coarse_angles"])
            p1 = np.mean([_zs(_sigmoid(Xc @ w["clip1"][0] + w["clip1"][1])),
                          _zs(_sigmoid(Xd @ w["dino1"][0] + w["dino1"][1]))], 0)
            phi0 = _readout(p1, hh["coarse_angles"], hh["kappa"], hh["coarse_step"])
            # ---- stage 2: 2 deg fine, window around coarse peak ----
            fa = hh["fine_angles"]
            fine = fa[np.abs(((fa - phi0 + 180) % 360) - 180) <= hh["window"]]
            Xc2, Xd2 = _feats(base, fine)
            p2 = np.mean([_zs(_sigmoid(Xc2 @ w["clip2"][0] + w["clip2"][1])),
                          _zs(_sigmoid(Xd2 @ w["dino2"][0] + w["dino2"][1]))], 0)
            phi = _readout(p2, fine, hh["kappa"], hh["fine_step"])
            if np.abs(((phi - phi0 + 180) % 360) - 180) > 20:
                phi = phi0
            angle = phi if vendor == "baidu" else (360.0 - phi) % 360.0
            return {"code": 0, "type": "rotation", "engine": "1009_ens2_i",
                    "data": {"angle": round(float(angle), 1), "vendor": vendor,
                             "phi": round(float(phi), 1), "coarse": round(float(phi0), 1),
                             "peak": round(float(max(p1.max(), p2.max())), 3)}}
        except TimeoutError:
            return {"code": -504, "error": "rotation inference timed out", "engine": "1009_ens2_i"}
        except MemoryError:
            return {"code": -503, "error": "rotation model exceeded memory budget", "engine": "1009_ens2_i"}
        except Exception as e:
            if "alloc_cpu" in str(e) or "allocate memory" in str(e).lower():
                return {"code": -503, "error": "rotation model exceeded memory budget", "engine": "1009_ens2_i"}
            return self._fallback(src, "exception:%s" % str(e)[:40])

    def _fallback(self, src, why):
        try:
            from solver.engines._1009_rotation import RotationSolver
            res = RotationSolver().solve(src)
            if isinstance(res, dict) and isinstance(res.get("data"), dict):
                res["data"]["fallback"] = why
            return res
        except Exception as e:
            return {"code": -2, "error": "rotation failed: %s / %s" % (why, str(e)[:60])}


def preload():
    """Load both towers + heads ahead of the first request."""
    try:
        _load_model()
        _load_heads()
        return True
    except Exception:
        return False


def solve_rotation_clip(src, aux=None):
    return ClipRotationSolver().solve(src, aux=aux)
