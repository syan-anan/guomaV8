# -*- coding: utf-8 -*-
"""1008 空间推理引擎 + 真实图全命题评测。

图像：真实极验空间推理截图 106 张（含 102 张 YOLO 真值框）。
真值键：由真值框几何推导（属性 + 关系唯一化）。求解器只看像素检测结果。
"""
import sys, os, re, json, types
sys.stdout.reconfigure(encoding="utf-8")
pr = types.ModuleType("pkg_resources")
pr.parse_version = lambda v: tuple(int(x) for x in re.findall(r"\d+", str(v)))
pr.require = lambda *a, **k: []
pr.get_distribution = lambda n: type("D", (), {"version": "0.0"})()
pr.DistributionNotFound = type("DistributionNotFound", (Exception,), {})
sys.modules["pkg_resources"] = pr

ROOT = r"H:\qinglong\_real\gc_unz\GeetestCrack-master"
sys.path.insert(0, os.path.join(ROOT, "yolov5"))
import torch, numpy as np, cv2
_tl = torch.load
def _load(f, *a, **k):
    k["weights_only"] = False
    return _tl(f, *a, **k)
torch.load = _load
from models.common import DetectMultiBackend
from utils.general import non_max_suppression, scale_boxes
from utils.augmentations import letterbox

COLS = ["Red", "Yellow", "Blue", "Green", "Grey"]
SHS = ["Block", "Cylinder", "Cone", "Polyhedron", "Ball"]
CN_COL = {"红": 0, "黄": 1, "蓝": 2, "绿": 3, "灰": 4}
CN_SH = {"方块": 0, "圆柱": 1, "圆锥": 2, "多面体": 3, "球": 4}
HEIGHT_TH = {0: 65, 1: 68, 2: 68, 3: 57, 4: 55}

_model = None
def _get_model(path):
    global _model
    if _model is None:
        _model = DetectMultiBackend(path, device=torch.device("cpu"), dnn=False, fp16=False)
        _model.eval()
    return _model


def detect(img_bgr, weights, conf=0.25, iou_th=0.45):
    m = _get_model(weights)
    im = letterbox(img_bgr, 640, stride=32, auto=True)[0].transpose((2, 0, 1))[::-1]
    im = np.ascontiguousarray(im)
    t = torch.from_numpy(im)[None].float() / 255.0
    with torch.no_grad():
        p = m(t, augment=False, visualize=False)
        p = non_max_suppression(p, conf, iou_th, max_det=60)[0]
    out = []
    if p is not None and len(p):
        p[:, :4] = scale_boxes(t.shape[2:], p[:, :4], img_bgr.shape).round()
        for x1, y1, x2, y2, cf, cl in p.tolist():
            c = int(cl); col, sh = c % 5, c // 5
            h = y2 - y1
            size = "大" if h >= HEIGHT_TH[sh] else "小"
            out.append({"color": col, "shape": sh, "size": size, "cf": round(float(cf), 3),
                        "box": [int(x1), int(y1), int(x2), int(y2)],
                        "cx": (x1 + x2) / 2.0, "cy": (y1 + y2) / 2.0, "h": h})
    return out


def _cnt(o):
    return len(o)


def relation_filter(objs, ref, rel):
    cands = []
    rw = ref["box"][2] - ref["box"][0]; rh = ref["h"]
    for o in objs:
        if o is ref:
            continue
        dx = o["cx"] - ref["cx"]; dy = o["cy"] - ref["cy"]
        if rel == "后面":
            ok = dy < -0.12 * rh and abs(dx) < 0.75 * rw
        elif rel == "前面":
            ok = dy > 0.12 * rh and abs(dx) < 0.75 * rw
        elif rel == "左边":
            ok = dx < -0.12 * rw and abs(dy) < 0.6 * rh
        elif rel == "右边":
            ok = dx > 0.12 * rw and abs(dy) < 0.6 * rh
        elif rel == "上面":
            ok = o["box"][3] < ref["cy"]
        elif rel == "下面":
            ok = o["box"][1] > ref["cy"]
        elif rel == "旁边":
            ok = abs(dx) < 1.2 * rw and abs(dy) < 0.6 * rh and not (abs(dx) < 0.05 * rw and abs(dy) < 0.05 * rh)
        else:
            ok = False
        if ok:
            cands.append(o)
    return cands


def parse_sign(sign):
    """返回 (ref_attrs, rel, target_attrs)。attrs=dict(color?,shape?,size?)"""
    cols = [i for i, k in enumerate(COLS) if {"Red": "红", "Yellow": "黄", "Blue": "蓝", "Green": "绿", "Grey": "灰"}[k] in sign]
    # 用中文色字定位
    cpos = []
    for ch, ci in CN_COL.items():
        for mth in re.finditer(ch, sign):
            cpos.append((mth.start(), ci))
    cpos.sort()
    shpos = []
    for kw, si in CN_SH.items():
        for mth in re.finditer(kw, sign):
            shpos.append((mth.start(), si, len(kw)))
    shpos.sort()
    rel = None; relpos = -1
    for r in ["后面", "前面", "左边", "右边", "上面", "下面", "旁边"]:
        i = sign.find(r)
        if i >= 0:
            rel, relpos = r, i; break
    big = sign.find("大"); small = sign.find("小")

    def attrs_at(range_lo, range_hi):
        a = {}
        for p, ci in cpos:
            if range_lo <= p < range_hi: a["color"] = ci
        for p, si, ln in shpos:
            if range_lo <= p < range_hi: a["shape"] = si
        if big >= 0 and range_lo <= big < range_hi: a["size"] = "大"
        if small >= 0 and range_lo <= small < range_hi: a["size"] = "小"
        return a

    if rel is None:
        return None
    ref_attrs = attrs_at(0, relpos)
    tgt_attrs = attrs_at(relpos + 2, len(sign))
    return ref_attrs, rel, tgt_attrs


def pick(objs, ref_attrs, rel, tgt_attrs):
    refs = [o for o in objs if all(o.get(k2) == v2 for k2, v2 in
                                   {"color": "color", "shape": "shape", "size": "size"}.items()
                                   if k2 in ref_attrs for v2 in [ref_attrs[k2]])]
    if not refs:
        return None
    ref = min(refs, key=lambda o: -o["cf"])
    cands = relation_filter(objs, ref, rel)
    out = [o for o in cands if all(o.get(k) == tgt_attrs[k] for k in tgt_attrs if k in ("color", "shape", "size"))]
    if not out:
        return None
    # 多解：取离 ref 最近的
    out.sort(key=lambda o: (o["cx"] - ref["cx"]) ** 2 + (o["cy"] - ref["cy"]) ** 2)
    return out[0]


def solve(img_bgr, weights, sign=None):
    objs = detect(img_bgr, weights)
    if sign is None:
        return {"code": 0, "objs": objs}
    ps = parse_sign(sign)
    if ps is None:
        return {"code": -2, "msg": "sign parse fail", "objs": objs}
    ref_attrs, rel, tgt_attrs = ps
    o = pick(objs, ref_attrs, rel, tgt_attrs)
    if o is None:
        return {"code": -3, "msg": "no match", "ref": ref_attrs, "rel": rel, "tgt": tgt_attrs, "objs": objs}
    return {"code": 0, "x": int(o["cx"]), "y": int(o["cy"]), "obj": o,
            "ref": ref_attrs, "rel": rel, "tgt": tgt_attrs}
