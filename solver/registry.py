# -*- coding: utf-8 -*-
"""题型注册表 — 将 19 个题型映射到具体的求解函数。"""
from solver.ocr import solve_ocr
from solver.crnn63_ocr import solve_ocr63
from solver.slide import detect_gap_multiscale
try:
    from solver.slide_v2 import detect_gap_multiscale_v2 as _v2_gap_ms
except Exception:
    _v2_gap_ms = None
from solver.trajectory import generate_track
from solver.click import solve_click_word, solve_click_icon, solve_click_pass
from solver.logic import solve_word_order, solve_spatial_reasoning, solve_nine_grid
from config import COORD_OFFSETS


def _apply_offset(type_code, result):
    """对坐标型结果应用全局偏移补偿。"""
    key = str(type_code)
    dx, dy = COORD_OFFSETS.get(key, COORD_OFFSETS.get("default", [0, 0]))
    if dx == 0 and dy == 0:
        return result
    # 补偿滑动距离
    if "distance" in result:
        result["distance"] = round(result["distance"] + dx)
    # 补偿点选坐标
    if "points" in result and isinstance(result["points"], list):
        for p in result["points"]:
            if isinstance(p, dict):
                if "x" in p:
                    p["x"] = round(p["x"] + dx)
                if "y" in p:
                    p["y"] = round(p["y"] + dy)
    # 补偿单点坐标
    for k in ("x", "y"):
        if k in result and isinstance(result[k], (int, float)):
            offset = dx if k == "x" else dy
            result[k] = round(result[k] + offset)
    return result


from solver.engines._1008_math import solve_math_v8


def _json_safe(o):
    """递归清理 numpy 类型，保证 API JSON 可序列化"""
    import numpy as _np
    if isinstance(o, dict):
        return {k: _json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json_safe(v) for v in o]
    if isinstance(o, (_np.integer,)):
        return int(o)
    if isinstance(o, (_np.floating,)):
        return float(o)
    if isinstance(o, (_np.ndarray,)):
        return o.tolist()
    return o

def _handle_slide(bg, gap=None):
    from solver.slide import detect_gap_multiscale as _ms
    gap_result = _ms(bg, gap) if gap is not None else None
    if (not gap_result) or gap_result.get("distance", 0) <= 0:
        if _v2_gap_ms is not None:
            gap_result = _v2_gap_ms(bg, gap)
        else:
            gap_result = _ms(bg, gap)
    if not gap_result or gap_result.get("confidence", 0) <= 0:
        gap_result = detect_gap_multiscale(bg, gap)
    distance = gap_result["distance"]
    track = generate_track(distance) if distance > 0 else []
    y = gap_result.get("y", 0)
    return {"distance": distance, "y": y, "track": track, "method": gap_result["method"], "confidence": gap_result["confidence"]}



# --- engine dispatcher (26-type parity with ddddocr) ---
_engine_cache = {}


def _engine(name):
    if name not in _engine_cache:
        mod = __import__(f"solver.engines.{name}", fromlist=["*"])
        _engine_cache[name] = mod
    return _engine_cache[name]


def _unwrap_engine(res):
    if isinstance(res, dict) and isinstance(res.get("data"), dict):
        if res.get("code") in (None, 0):
            flat = {"code": 0}
            flat.update(res["data"])
            for k in ("type", "engine"):
                if k in res and k not in flat:
                    flat[k] = res[k]
            return flat
    return res


def _rotation(img_src):
    mod = _engine("_1009_rotation")
    if hasattr(mod, "RotationSolver"):
        return _unwrap_engine(mod.RotationSolver().solve(img_src))
    if hasattr(mod, "solve_rotation_v8"):
        return _unwrap_engine(mod.solve_rotation_v8(img_src))
    return {"code": -3, "error": "no rotation fn found"}


def _long_slider(img_src, gap=None):
    mod = _engine("_1011_long_slider")
    cls = getattr(mod, "LongSliderSolver", None) or getattr(mod, "LongSliderTrajectory", None) or getattr(mod, "solve_long_slider", None)
    if cls is None:
        raise RuntimeError("long slider unavailable")
    dist = 0.0
    if gap is not None:
        try:
            dist = float(detect_gap_multiscale(img_src, gap).get("distance") or 0.0)
        except Exception:
            dist = 0.0
        if dist <= 0:
            return {"code": -102, "error": "gap detect failed"}
    inst = cls() if callable(cls) else None
    if inst is not None and hasattr(inst, "generate_trajectory"):
        return _unwrap_engine(inst.generate_trajectory(dist))
    if inst is not None and hasattr(inst, "solve"):
        return _unwrap_engine(inst.solve(img_src, dist))
    return cls(img_src, dist)


def _match3(img_src):
    mod = _engine("_1014_match3_solver")
    cls = getattr(mod, "Match3Solver", None)
    if cls is None:
        raise RuntimeError("match3 unavailable")
    return _unwrap_engine(cls().solve(img_src))


def _match3_or_ques(img_src=None, ques=None):
    if ques:
        from solver.engines._1014_gt4_match3 import solve as gt4_solve
        return gt4_solve(ques=ques)
    if img_src is None:
        raise RuntimeError("match3 needs image or ques")
    return _match3(img_src)


def _drawing(img_src):
    mod = _engine("_1015_drawing_canvas")
    cls = getattr(mod, "DrawingCanvasSolver", None) or getattr(mod, "DrawingSolver", None)
    if cls is None:
        raise RuntimeError("drawing unavailable")
    return _unwrap_engine(cls().solve(img_src))


def _calendar(img_src):
    mod = _engine("_1016_calendar_picker")
    cls = getattr(mod, "CalendarPickerSolver", None) or getattr(mod, "CalendarSolver", None)
    if cls is None:
        raise RuntimeError("calendar unavailable")
    return _unwrap_engine(cls().solve(img_src))


def _arith(img_src):
    from solver.engines._1027_arithmetic import solve_arithmetic
    return solve_arithmetic(img_src)


def _combo(img_src, hint=None):
    # 1) v8 text-select pipeline: detects the prompt bar itself, no external hint needed
    try:
        from solver.engines._1026_text_select import solve_text_select
        r = _unwrap_engine(solve_text_select(img_src))
        if (r.get("count") or 0) > 0:
            return r
    except Exception:
        pass
    # 2) hint-driven matcher (works when the caller already parsed the prompt)
    mod = _engine("_1017_image_text_combo")
    cls = getattr(mod, "ImageTextComboSolver", None) or getattr(mod, "ComboSolver", None)
    if cls is None:
        raise RuntimeError("combo unavailable")
    return _unwrap_engine(cls().solve(img_src, hint))


# 题型注册表
def _spatial(img_src, question=None):
    """1008 spatial reasoning: the targets are the most saturated color blobs."""
    try:
        import base64 as _b64
        import binascii as _bin
        import cv2 as _cv2
        import numpy as _np
        from solver.utils import load_to_cv
        raw = img_src
        if isinstance(raw, str):
            s = raw.strip()
            if len(s) > 200 or "/" in s or "+" in s:
                try:
                    raw = _b64.b64decode(s, validate=False)
                except (_bin.Error, ValueError):
                    raw = img_src
        img = load_to_cv(raw)
        if img is not None:
            hsv = _cv2.cvtColor(img, _cv2.COLOR_BGR2HSV)
            sat = hsv[:, :, 1].astype(int)
            val = hsv[:, :, 2].astype(int)
            mask = ((sat > 80) & (val > 130)).astype(_np.uint8)
            mask = _cv2.morphologyEx(mask, _cv2.MORPH_CLOSE, _np.ones((5, 5), _np.uint8))
            n, _lb, st, cents = _cv2.connectedComponentsWithStats(mask, 8)
            pts = []
            for i in range(1, n):
                x, y, w, h, area = st[i]
                if 10 <= w <= 100 and 10 <= h <= 100 and area >= 150:
                    pts.append({"x": int(cents[i][0]), "y": int(cents[i][1]), "area": int(area)})
            pts.sort(key=lambda q: -q["area"])
            if len(pts) >= 2:
                return {"points": pts, "count": len(pts), "engine": "1008_colorblob"}
    except Exception:
        pass
    return solve_spatial_reasoning(img_src, question)


def _word_order(img_src, phrase=None):
    """1007: v10 blob+split path first, fall back to the legacy word-order solver."""
    try:
        from solver.engines._1007_order_v10 import solve_1007_v10
        r = solve_1007_v10(img_src, phrase)
        if r and r.get("count") and r.get("count") == r.get("total"):
            return r
    except Exception:
        pass
    return solve_word_order(img_src, phrase)


def _word_click(img_src, words):
    """1005/1015/1022: v10 blob detection first, fall back to detect_text_regions."""
    try:
        from solver.engines._1007_order_v10 import solve_word_v10
        r = solve_word_v10(img_src, words)
        if r and r.get("count") and r.get("count") == r.get("total"):
            return r
    except Exception:
        pass
    return solve_click_word(img_src, words or [])


REGISTRY = {
    # 文字识别
    1001: {"name": "英数混合", "fn": lambda img, **kw: solve_ocr(img, 1001)},
    1002: {"name": "纯数字", "fn": lambda img, **kw: solve_ocr(img, 1002)},
    1003: {"name": "纯字母", "fn": lambda img, **kw: solve_ocr(img, 1003)},
    # 极验综合
    1010: {"name": "极验-二代三代通用", "fn": lambda bg, gap=None, **kw: _handle_slide(bg, gap)},
    # 极验三代
    1004: {"name": "极验-三代滑动", "fn": lambda bg, gap=None, **kw: _handle_slide(bg, gap)},
    1005: {"name": "极验-三代点选(选字)", "fn": lambda img, words=None, **kw: _word_click(img, words)},
    1006: {"name": "极验-三代点选(选物)", "fn": lambda img, icons=None, **kw: solve_click_icon(img, icons or [])},
    1007: {"name": "极验-三代点选(语序选择)", "fn": lambda img, phrase=None, **kw: _word_order(img, phrase)},
    1008: {"name": "极验-三代空间推理", "fn": lambda img, question=None, **kw: _spatial(img, question)},
    1019: {"name": "极验-三代九宫格", "fn": lambda img, pos=None, **kw: solve_nine_grid(img, pos)},
    # 极验四代
    1012: {"name": "极验-四代滑动", "fn": lambda bg, gap=None, **kw: _handle_slide(bg, gap)},
    1015: {"name": "极验-四代选汉字", "fn": lambda img, words=None, **kw: _word_click(img, words)},
    1016: {"name": "极验-四代点过", "fn": lambda img, count=3, **kw: solve_click_pass(img, count)},
    1017: {"name": "极验-四代点图标", "fn": lambda img, icons=None, **kw: solve_click_icon(img, icons or [])},
    1018: {"name": "极验-四代九宫格", "fn": lambda img, pos=None, **kw: solve_nine_grid(img, pos)},
    # 易盾
    1020: {"name": "易盾-滑动拼图", "fn": lambda bg, gap=None, **kw: _handle_slide(bg, gap)},
    1021: {"name": "易盾-无感(点过)", "fn": lambda img, count=3, **kw: solve_click_pass(img, count)},
    1022: {"name": "易盾-点字", "fn": lambda img, words=None, **kw: _word_click(img, words)},
    1023: {"name": "易盾-点图标", "fn": lambda img, icons=None, **kw: solve_click_icon(img, icons or [])},

    1009: {"name": "图形-旋转纠偏", "fn": lambda img, **kw: _rotation(img)},
    1011: {"name": "长滑块专家", "fn": lambda bg, gap=None, **kw: _long_slider(bg, gap)},
    1014: {"name": "趣味-连连看", "fn": lambda img=None, ques=None, **kw: _match3_or_ques(img, ques)},
    1024: {"name": "趣味-描边画线", "fn": lambda img, **kw: _drawing(img)},
    1025: {"name": "趣味-日期选择", "fn": lambda img, **kw: _calendar(img)},
    1026: {"name": "趣味-图文组合点选", "fn": lambda img, hint=None, **kw: _combo(img, hint)},
    1027: {"name": "算术验证码(实操版)", "fn": lambda img, **kw: _arith(img)},
}

def solve(type_code: int, **params) -> dict:
     """统一入口：根据题型号路由到对应求解函数。"""
     entry = REGISTRY.get(type_code)
     if not entry:
         return {"code": -1, "error": f"不支持的题型: {type_code}"}
     try:
         result = entry["fn"](**params)
         result = _apply_offset(type_code, result)
         return _json_safe({"code": 0, "type": type_code, "name": entry["name"], "data": result})
     except Exception as e:
         return _json_safe({"code": -2, "error": str(e), "type": type_code})

from solver.engines._1008_math import solve_math_v8
