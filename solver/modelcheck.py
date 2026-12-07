# -*- coding: utf-8 -*-
"""启动/就绪自检 — 模型清单存在性与大小校验。

/ready 用这个：任何一个必需模型缺失或为 0 字节就返回 503，
避免「服务起来了但推理全是空」这种假在线。
"""
from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
CORE = ("cnn/crnn63_ocr.onnx", "cnn/crnn63_ocr.json")


def _arbiters():
    meta_path = ROOT / "cnn" / "crnn63_ocr.json"
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    out = []
    for arb in meta.get("case_arbiters") or []:
        name = arb.get("model")
        if name:
            out.append("cnn/" + str(name).replace("\\", "/"))
    return out


def verify_models():
    """返回 (ok, detail)。detail 只列缺失/异常项，全好时为空列表。"""
    bad = []
    for rel in CORE + tuple(_arbiters()):
        p = ROOT / rel
        if not p.exists():
            bad.append({"file": rel, "state": "missing"})
        elif p.stat().st_size <= 0:
            bad.append({"file": rel, "state": "empty"})
    return (len(bad) == 0), bad
