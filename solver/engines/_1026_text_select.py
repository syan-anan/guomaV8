# -*- coding: utf-8 -*-
"""1026 图文组合点选 — vendored MgArcher/Text_select_captcha v8 pipeline.

Detects the prompt characters and the scene characters itself (no external hint
needed), encodes both with a 4-channel glyph encoder and solves the assignment.
"""
import base64
import binascii
import pathlib
import sys
import threading

_LOCK = threading.Lock()
_PIPE = None
_VENDOR = pathlib.Path(__file__).resolve().parents[2] / "vendor" / "text_select"


def _as_bytes(src):
    if isinstance(src, (bytes, bytearray)):
        return bytes(src)
    if isinstance(src, str):
        s = src.strip()
        if s.startswith("data:") and "," in s:
            s = s.split(",", 1)[1]
        if len(s) > 200 or "/" in s or "+" in s:
            try:
                return base64.b64decode(s, validate=False)
            except (binascii.Error, ValueError):
                pass
        p = pathlib.Path(s)
        if p.exists():
            return p.read_bytes()
    return src


def _get_pipe():
    global _PIPE
    if _PIPE is None:
        with _LOCK:
            if _PIPE is None:
                if str(_VENDOR) not in sys.path:
                    sys.path.insert(0, str(_VENDOR))
                from src.pipeline import V8Pipeline  # noqa: WPS433
                _PIPE = V8Pipeline("v8")
    return _PIPE


def solve_text_select(img_src):
    try:
        pipe = _get_pipe()
        res = pipe.predict(_as_bytes(img_src))
        d = res.to_dict()
        points = [{"x": int(p[0]), "y": int(p[1])} for p in (d.get("points") or [])]
        return {"code": 0, "type": "click", "engine": "1026_v8_ts",
                "data": {"points": points, "count": len(points),
                         "order": d.get("order"), "margin": d.get("margin"),
                         "n_prompts": d.get("n_prompts"), "n_targets": d.get("n_targets"),
                         "error": d.get("error")}}
    except Exception as e:  # noqa: BLE001
        return {"code": -99, "error": f"text_select_failed: {type(e).__name__}: {e}"}
