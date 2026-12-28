# -*- coding: utf-8 -*-
"""题型注册表 v2 — 将原有 19 个题型映射到求解函数，并启用闲置引擎 + v2 轨迹/滑块/逻辑。"""
from solver.ocr import solve_ocr
from solver.slide import detect_gap_multiscale as _legacy_gap_ms
try:
    from solver.slide_v2 import detect_gap_multiscale_v2 as _v2_gap_ms
except Exception:
    _v2_gap_ms = None

try:
    from solver.trajectory_v2 import generate_track as _trk_v2
except Exception:
    from solver.trajectory import generate_track as _trk_v2

from solver.click import solve_click_word, solve_click_icon, solve_click_pass
from solver.logic import solve_word_order, solve_spatial_reasoning, solve_nine_grid
try:
    from solver.logic_v2 import solve_word_order_v2, solve_spatial_reasoning_v2
    # fallback chain: try v2 first
    def _wo(img_src, target_phrase=None):
        try:
            return solve_word_order_v2(img_src, target_phrase)
        except Exception:
            return solve_word_order(img_src, target_phrase)
    def _sr(img_src, question=None):
        try:
            from solver.engines._1008_order import solve_order
            r = None if question else solve_order(img_src)
            if r and r.get("count", 0) >= 2:
                return r
        except Exception:
            pass
        try:
            return solve_spatial_reasoning_v2(img_src, question)
        except Exception:
            return solve_spatial_reasoning(img_src, question)
except Exception:
    def _wo(img_src, target_phrase=None):
        return solve_word_order(img_src, target_phrase)
    def _sr(img_src, question=None):
        try:
            from solver.engines._1008_order import solve_order
            r = None if question else solve_order(img_src)
            if r and r.get("count", 0) >= 2:
                return r
        except Exception:
            pass
        return solve_spatial_reasoning(img_src, question)

from config import COORD_OFFSETS
from solver.runtime import DependencyUnavailable
from solver.contracts import result_problem


def detect_gap_multiscale(bg, gap):
    """优先使用 v2 融合，失败回退旧版"""
    if _v2_gap_ms is not None:
        r = _v2_gap_ms(bg, gap)
        if r and r.get("confidence", 0) > 0:
            return r
        legacy = _legacy_gap_ms(bg, gap)
        return legacy or {"distance": 0, "y": 0, "method": "none", "confidence": 0.0}
    r = _legacy_gap_ms(bg, gap)
    return r or {"distance": 0, "y": 0, "method": "none", "confidence": 0.0}


def _apply_offset(type_code, result):
    """对坐标型结果应用全局偏移补偿。"""
    key = str(type_code)
    dx, dy = COORD_OFFSETS.get(key, COORD_OFFSETS.get("default", [0, 0]))
    if dx == 0 and dy == 0:
        return result
    if "distance" in result:
        result["distance"] = round(result["distance"] + dx)
    if "points" in result and isinstance(result["points"], list):
        for p in result["points"]:
            if isinstance(p, dict):
                if "x" in p: p["x"] = round(p["x"] + dx)
                if "y" in p: p["y"] = round(p["y"] + dy)
    for k in ("x", "y"):
        if k in result and isinstance(result[k], (int, float)):
            offset = dx if k == "x" else dy
            result[k] = round(result[k] + offset)
    return result


def _json_safe(o):
    """递归清理 numpy 类型"""
    import numpy as _np
    if isinstance(o, dict): return {k: _json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [_json_safe(v) for v in o]
    if isinstance(o, (_np.integer,)): return int(o)
    if isinstance(o, (_np.floating,)): return float(o)
    if isinstance(o, (_np.ndarray,)): return o.tolist()
    return o


def _gap_detected(r):
    """2026-12-07: distance==0 是合法答案（缺口贴左边缘）。
    只有 method=none / confidence<=0 才算检测失败。"""
    if not r:
        return False
    if str(r.get("method", "none")) == "none":
        return False
    return float(r.get("confidence") or 0.0) > 0.0


def _handle_slide(bg, gap=None):
    gap_result = detect_gap_multiscale(bg, gap)
    distance = gap_result["distance"]
    if not _gap_detected(gap_result):
        return {"code": -102, "error": "gap detect failed"}
    track = _trk_v2(distance) if distance > 0 else []
    y = gap_result.get("y", 0)
    return {"distance": distance, "y": y, "track": track,
            "method": gap_result["method"], "confidence": gap_result["confidence"]}


# 闲置引擎懒加载（避免启动时全部加载）
_engine_cache = {}
def _engine(name):
    if name not in _engine_cache:
        mod = __import__(f"solver.engines.{name}", fromlist=["*"])
        _engine_cache[name] = mod
    return _engine_cache[name]


def _rotation(img_src, aux=None):
    try:
        mod = _engine("_1009_clip")
        res = _unwrap_engine(mod.ClipRotationSolver().solve(img_src, aux=aux))
        if isinstance(res, dict) and res.get("code") == 0 and "angle" in res:
            return res
        if isinstance(res, dict) and res.get("code") in (-502, -503, -504):
            return res
        if isinstance(res, dict) and str(res.get("error", "")).startswith("tianai_no_disc"):
            return res
    except Exception:
        pass
    mod = _engine("_1009_rotation")
    if hasattr(mod, "RotationSolver"):
        return _unwrap_engine(mod.RotationSolver().solve(img_src))
    if hasattr(mod, "solve_rotation_v8"):
        return _unwrap_engine(mod.solve_rotation_v8(img_src))
    return {"code": -3, "error": "no rotation fn found"}


def _long_slider(img_src, gap=None):
    if gap is None:
        return {"code": -101, "error": "long slider requires gap image; distance was not detected"}
    mod = _engine("_1011_long_slider")
    cls = getattr(mod, "LongSliderSolver", None) or getattr(mod, "LongSliderTrajectory", None) or getattr(mod, "solve_long_slider", None)
    if cls is None: raise RuntimeError("long slider unavailable")
    dist = 0.0
    if gap is not None:
        try:
            _r = detect_gap_multiscale(img_src, gap)
        except Exception:
            _r = None
        if not _gap_detected(_r):
            return {"code": -102, "error": "gap detect failed"}
        dist = float(_r.get("distance") or 0.0)
    if dist == 0:
        return {"trajectory": [], "total_distance": 0.0, "total_time": 0.0,
                "steps": 0, "engine": "1011_v8", "method": _r["method"],
                "confidence": _r["confidence"]}
    inst = cls() if callable(cls) else None
    if inst is not None and hasattr(inst, "generate_trajectory"):
        return _unwrap_engine(inst.generate_trajectory(dist))
    if inst is not None and hasattr(inst, "solve"):
        return _unwrap_engine(inst.solve(img_src, dist))
    return cls(img_src, dist)


def _match3(img_src):
    mod = _engine("_1014_match3_solver")
    cls = getattr(mod, "Match3Solver", None)
    if cls is None: raise RuntimeError("match3 unavailable")
    return _unwrap_engine(cls().solve(img_src))


def _match3_or_ques(img_src=None, ques=None):
    """有 ques（GT4 load 返回的 3x3 类型矩阵）就直接算，否则走图像引擎。"""
    if ques:
        from solver.engines._1014_gt4_match3 import solve as gt4_solve
        return gt4_solve(ques=ques)
    if img_src is None:
        raise RuntimeError("match3 needs image or ques")
    if not hasattr(img_src, "shape"):
        try:
            from solver.preprocess import load as _load
            _arr = _load(img_src, "bgr")
            if _arr is not None:
                img_src = _arr
        except Exception:
            pass
    try:
        from solver.engines._1014_crush import solve_crush
        r = solve_crush(img_src)
        if isinstance(r, dict) and r.get("code") == 0 and r.get("swap"):
            return {"swap": r["swap"], "line": r["line"], "groups": r.get("groups"),
                    "method": r.get("method", "color-ncc"), "confidence": r.get("confidence", 0.9)}
    except Exception:
        pass
    try:
        from solver.engines._1014_emoji import solve as solve_emoji
        r2 = solve_emoji(img_src)
        if isinstance(r2, dict) and r2.get("sols"):
            a, b = r2["sols"][0][0]
            ln = r2["sols"][0][1]
            return {"swap": [[a // 3, a % 3], [b // 3, b % 3]], "line": ln,
                    "groups": r2.get("groups"), "method": r2.get("method", "emoji-shape"),
                    "confidence": 0.85, "n_sols": r2.get("n_sols")}
    except Exception:
        pass
    return _match3(img_src)


def _unwrap_engine(res):
    """把引擎自带的 {code,type,engine,data:{...}} 折平，和 1005/1018 的字段形态一致。

    2026-11-28：1024/1025/1026 的引擎返回自带 data 层，经 solve() 包装后变成
    data.data，调用方读不到坐标。这里统一折叠。
    """
    if isinstance(res, dict) and isinstance(res.get("data"), dict):
        if res.get("code") in (None, 0):
            flat = {"code": 0}
            flat.update(res["data"])
            for k in ("type", "engine"):
                if k in res and k not in flat:
                    flat[k] = res[k]
            return flat
    return res


def _drawing(img_src):
    mod = _engine("_1015_drawing_canvas")
    cls = getattr(mod, "DrawingCanvasSolver", None) or getattr(mod, "DrawingSolver", None)
    if cls is None: raise RuntimeError("drawing unavailable")
    return _unwrap_engine(cls().solve(img_src))


def _curve1024(img_src):
    """1024 双语义：先试轨道拖动，失败回落描边。"""
    try:
        mod = _engine("_1024_curve")
        r = mod.solve(img_src)
        if isinstance(r, dict) and r.get("code") == 0:
            return r
    except Exception:
        pass
    return _drawing(img_src)


def _calendar(img_src):
    mod = _engine("_1016_calendar_picker")
    cls = getattr(mod, "CalendarPickerSolver", None) or getattr(mod, "CalendarSolver", None)
    if cls is None: raise RuntimeError("calendar unavailable")
    return _unwrap_engine(cls().solve(img_src))


def _track1025(img, kind=None, aux=None, color=None):
    """1025 轨迹拖动类：手势轨迹 gesture / 两点连线 line / 避障拖动 avoid。

    槽位历史：2026-12-07 前 1025 = 日历选择（检索确认公开世界不存在该题型），
    本版该槽位重定义为轨迹拖动类。无 kind/aux 时先按图推断，
    轨迹求解失败才回落到历史日历引擎，保证旧调用不炸。
    """
    try:
        from solver.engines._1025_track import solve_track
    except Exception:
        return _calendar(img)
    if kind is not None or aux is not None:
        return _unwrap_engine(solve_track(img, kind, aux, color))
    try:
        r = solve_track(img, None, None, color)
        if isinstance(r, dict) and r.get("code") == 0:
            return _unwrap_engine(r)
    except Exception:
        pass
    try:
        return _calendar(img)
    except Exception:
        return {"code": -1, "msg": "1025: unsupported"}


def _arith(img_src):
    from solver.engines._1027_arithmetic import solve_arithmetic
    return solve_arithmetic(img_src)


# --- 2026-12-04: 点选类主路径（vendored Text_select_captcha v8）-------------
def _v8_text(img, words=None, prompt_img=None):
    try:
        from solver.engines._text_select_v8 import solve_text
        expect = len(words) if words else None
        r = solve_text(img, words=words, prompt_img=prompt_img, expect=expect)
        if prompt_img is not None:
            return r
        if r.get("code") == 0 and r.get("points"):
            return r
    except Exception as exc:
        if prompt_img is not None:
            return {"code": -2, "error": str(exc), "engine": "text_select_v8"}
    return None


def _v8_tmpl(img, templates=None):
    try:
        from solver.engines._text_select_v8 import solve_templates
        r = solve_templates(img, templates or [])
        if r.get("code") == 0 and r.get("points"):
            return r
    except Exception:
        pass
    return None


def _v8_count(img, count=3):
    try:
        from solver.engines._text_select_v8 import solve_count
        r = solve_count(img, count)
        if r.get("code") == 0 and r.get("points"):
            return r
    except Exception:
        pass
    return None


def _v8_grid(img, grid=3):
    try:
        from solver.engines._text_select_v8 import solve_grid
        r = solve_grid(img, grid)
        if r.get("code") == 0 and r.get("indices"):
            return r
    except Exception:
        pass
    return None


def _legacy_confident(legacy_res, targets):
    """旧引擎读出来的字是否能对上题面；对不上说明它只是硬凑点位。"""
    pts = (legacy_res or {}).get("points") or []
    if not pts or len(pts) != len(targets):
        return False
    try:
        if min(float(p.get("confidence") or p.get("conf") or 1.0) for p in pts) < 0.95:
            return False
    except Exception:
        return False
    got = []
    for p in pts:
        got.append(str(p.get("target") or p.get("text") or "").strip().upper())
    want = [str(t).strip().upper() for t in targets]
    return sorted(got) == sorted(want)


def _pick(v8_res, legacy_res, tol=25.0, total=None, confident=False):
    """v8 与旧引擎双跑：旧引擎有空/缺项才让 v8 接管，两者都齐全时以旧引擎为准。

    这样合成集（旧引擎 100%）不会因为接入 v8 而回退，真实图上旧引擎 0 点时才换新路。
    """
    lp = (legacy_res or {}).get("points") or []
    vp = (v8_res or {}).get("points") or []
    if not vp:
        return legacy_res
    if not lp:
        return v8_res
    if confident:
        return legacy_res
    if total is not None and len(vp) >= total:
        return v8_res
    return legacy_res


def _click_word(img, words=None, prompt_img=None, icons=None):
    if not words and icons:
        try:
            from solver.engines._1015_icon_ocr import icon_chars
            _ic = icon_chars(icons)
            if _ic and all(_ic):
                words = _ic
        except Exception:
            pass
    legacy = solve_click_word(img, words or [])
    v8 = _v8_text(img, words, prompt_img)
    if prompt_img is not None and v8:
        # 调用方显式给了题面图：以 v8 为准（题面字不在图里，旧引擎看不到）
        return v8
    targets = list(words) if isinstance(words, (list, tuple)) else list(str(words or ""))
    return _pick(v8, legacy,
                 total=len(targets) if targets else None,
                 confident=_legacy_confident(legacy, targets) if targets else False)


def _click_word_1015(img, words=None, prompt_img=None, icons=None):
    result = _click_word(img, words, prompt_img, icons)
    targets = list(words) if isinstance(words, (list, tuple)) else list(str(words or ""))
    if targets and prompt_img is None:
        points = (result or {}).get("points") or []
        top_scores = (result or {}).get("scores") or []
        if not top_scores:
            top_scores = [float(p.get("score", 0) or 0) for p in points if isinstance(p, dict)]
        low = len(points) < len(targets) or (bool(top_scores) and min(float(s) for s in top_scores) < .5)
        if low:
            try:
                import cv2
                from solver.engines._text_overlap import solve_overlap
                overlap = solve_overlap(img, targets)
            except TimeoutError:
                raise
            except (cv2.error, OSError):
                overlap = None
            if overlap and len(overlap.get("points", [])) == len(targets):
                return overlap
    return result


def _word_order(img, phrase=None):
    legacy = _wo(img, phrase)
    if not phrase:
        return legacy
    targets = list(phrase) if phrase else []
    if targets:
        try:
            from solver.engines._text_select_v8 import solve_text_ocr
            r = solve_text_ocr(img, targets)
            if r and r.get("points") and len(r["points"]) == len(targets):
                return r  # 认字优先：识别到的字与题面完全对上才采用
        except Exception:
            pass
    # 语序题的旧引擎在真实图上会硬凑 4 个点且字面能对上题面，per-text 置信不可信；
    # 这里以 v8 为准（真实 yidun 11/11、shumei 4/6），只有 v8 缺项才回旧路。
    return _pick(_v8_text(img, targets or None), legacy,
                 total=len(targets) if targets else None, confident=False)


def _yidun_word(img, words=None, prompt_img=None, icons=None):
    if words and prompt_img is None:
        import cv2
        from solver.engines._text_overlap import solve_overlap
        try:
            overlap = solve_overlap(img, words)
        except TimeoutError:
            raise
        except (cv2.error, OSError):
            overlap = None
        if overlap:
            return overlap
    return _click_word(img, words, prompt_img, icons)


def _yidun_icon(img, icons=None):
    """易盾图标点选：面板自带目标图标，先走 v11 自解引擎，失败再回旧模板路。"""
    if not icons:
        try:
            from solver.engines._icon_yidun import solve as _solve_yidun
            r = _solve_yidun(img)
            if r.get("code") == 0 and r.get("points"):
                return r
        except Exception:
            pass
    return _click_icon(img, icons, prefer_iou=True)


def _click_icon(img, icons=None, prefer_iou=False, use_clip=False):
    fallbacks = []
    if prefer_iou and icons and 3 <= len(icons) <= 4:
        try:
            from solver.engines._icon_meituan_iou import solve_icon_iou
            ri = solve_icon_iou(img, icons)
            if ri and ri.get("code") == 0 and ri.get("points"):
                return {"code": 0, "points": ri["points"], "count": len(ri["points"]),
                        "total": len(icons), "engine": ri.get("engine"),
                        "conf": ri.get("conf"), "boxes": ri.get("boxes"),
                        "restored": ri.get("restored")}
        except Exception:
            pass
    if icons and len(icons) == 3:
        try:
            from solver.engines._icon_plate import solve_icon_plate
            rp = solve_icon_plate(img, icons, use_clip=use_clip)
            if rp.get("code") == 0 and (rp.get("data") or {}).get("points"):
                pts = rp["data"]["points"]
                return {"code": 0, "points": pts, "count": len(pts), "total": 3,
                        "engine": "icon_plate", "conf": rp.get("conf"),
                        "plate_median": rp.get("plate_median")}
            fallbacks.append({"engine": "icon_plate", "code": rp.get("code", -2),
                              "error": rp.get("error") or "no target points"})
        except Exception as exc:
            fallbacks.append({"engine": "icon_plate", "code": -2, "error": str(exc)})
    v8 = _v8_tmpl(img, icons)
    if icons and v8 and v8.get("points"):
        # 有参考图标时以原生模板匹配为准（同域时远好于旧颜色分配）
        if fallbacks:
            v8["fallbacks"] = fallbacks
        return v8
    if icons:
        from solver.engines._icon_color_shape import solve_color_shape
        colored = solve_color_shape(img, icons)
        if colored:
            if fallbacks:
                colored['fallbacks'] = fallbacks
            return colored
    legacy = solve_click_icon(img, icons or [])
    if isinstance(legacy, dict):
        legacy.setdefault("engine", "legacy_icon")
    result = _pick(v8, legacy)
    if isinstance(result, dict) and fallbacks:
        result["fallbacks"] = fallbacks
    return result


def _icon_cov(icons):
    """提示图标的平均不透明度占比：细描边新素材 ~0.13，粗实心旧素材 ~0.4。"""
    try:
        from solver.engines._icon_plate import _mask_of
        ms = [_mask_of(ic) for ic in (icons or [])]
        ms = [m for m in ms if m is not None]
        if not ms:
            return None
        return float(sum(float(m.mean()) for m in ms) / len(ms))
    except Exception:
        return None


def _icon_auto(img, icons=None):
    """1006 图标点选总入口：按提示图标风格分流两套引擎。

    细描边（极验四代新素材，alpha 占比 < 0.22）走 v8 模板；粗实心（旧素材）走
    plate + CLIP。首选引擎点不齐时尝试另一套，结果契约检查数量。
    """
    cov = _icon_cov(icons)
    expected = len(icons) if icons else 3
    if cov is not None and cov < 0.22:
        v8 = _v8_tmpl(img, icons)
        if v8 and len(v8.get("points") or []) == expected:
            v8["route"] = "v8(new-icon)"
            return v8
        rp = _click_icon(img, icons, use_clip=True)
        if rp:
            rp["route"] = str(rp.get("engine") or "unknown") + "(new-icon-fallback)"
        return rp
    rp = _click_icon(img, icons, use_clip=True)
    if rp and len(rp.get("points") or []) == expected:
        rp["route"] = str(rp.get("engine") or "unknown") + "(old-icon)"
        return rp
    v8 = _v8_tmpl(img, icons)
    if v8:
        v8["route"] = "v8-fallback"
        return v8
    return rp or {"code": -1, "error": "no icon engine"}


def _nit_pass(img, count, target, vlm, grid=3):
    """点过型：有文字目标 -> 网格逐格判定；否则原 _click_pass。"""
    if target:
        try:
            from solver.engines._vlm_grid import solve_grid
            from solver.utils import load_to_cv
            _im = load_to_cv(img)
            if _im is not None:
                r = solve_grid(_im, target, url=(vlm or None), grid=int(grid or 3), votes=3)
                pts = [{"x": c["x"], "y": c["y"]} for c in r["cells"] if c["has"]]
                return {"code": 0, "points": pts, "count": len(pts), "hits": r["hits"],
                        "cells": r["cells"], "target": target, "engine": "vlm_grid"}
            return {"code": -102, "error": "image decode failed"}
        except DependencyUnavailable as exc:
            return {"code": -502, "error": str(exc)}
        except TimeoutError:
            return {"code": -504, "error": "推理超时"}
        except Exception as exc:
            return {"code": -2, "error": str(exc)}
    return _click_pass(img, count)


def _nit_grid(img, pos, target, vlm, grid=3):
    """九宫格：有文字目标且给了 VLM 端点 -> 逐格判定；否则回落到格子坐标。"""
    if target:
        try:
            from solver.engines._vlm_grid import solve_grid
            from solver.utils import load_to_cv
            _im = load_to_cv(img)
            if _im is not None:
                r = solve_grid(_im, target, url=(vlm or None), grid=grid, mode="yes", votes=2)
                pts = [{"x": c["x"], "y": c["y"]} for c in r["cells"] if c["has"]]
                out = {"points": pts, "count": len(pts), "hits": r["hits"],
                       "cells": r["cells"], "target": target, "engine": "vlm_grid"}
                if not pts:
                    out["engine"] = "vlm_grid"
                return out
            return {"code": -102, "error": "image decode failed"}
        except DependencyUnavailable as exc:
            return {"code": -502, "error": str(exc)}
        except TimeoutError:
            return {"code": -504, "error": "推理超时"}
        except Exception as exc:
            return {"code": -2, "error": str(exc)}
    return solve_nine_grid(img, pos)


def _pass1021(img, count=3, target=None, vlm=None, grid=3, **kw):
    """1021 易盾-无感：行为风控，不出图就没有可识别的题。

    历史行为：无图时会走 _click_pass 的网格兜底，吐出三个 conf=0.4 的假坐标，
    调用方会误以为识别成功。这里改成显式语义：
      - 无图 / 纯色图 / 没有题面目标  -> pass_through=true，points=[]
      - 有图且给了 target（真出图）    -> 走点过管线，识别不到就 points=[] 并说明原因
    绝不返回编造的坐标。
    """
    im = None
    try:
        from solver.utils import load_to_cv
        im = load_to_cv(img) if img else None
    except Exception:
        im = None
    blank = True
    if im is not None and getattr(im, "size", 0):
        try:
            import numpy as _np, cv2 as _cv
            g = _cv.cvtColor(im, _cv.COLOR_BGR2GRAY) if im.ndim == 3 else im
            blank = bool(float(_np.std(g)) < 3.0)
        except Exception:
            blank = False
    if im is None or blank or not target:
        return {"code": 0, "pass_through": True, "points": [], "count": 0,
                "reason": "invisible_challenge" if (im is None or blank) else "no_target_prompt",
                "engine": "pass_through",
                "hint": "易盾无感为行为风控，不出图；若站点确有图像挑战请改用 1016"}
    try:
        r = _nit_pass(img, count, target, vlm, grid)
    except Exception as e:
        return {"code": -2, "error": str(e)}
    if r.get("code", 0) != 0:
        return r
    eng = str(r.get("engine") or "")
    pts = []
    for p in (r.get("points") or []):
        if not isinstance(p, dict) or "x" not in p or "y" not in p:
            continue
        # 只有 VLM 逐格判定出的点位算真识别；其余引擎必须自带 conf>=0.5
        if eng == "vlm_grid":
            pts.append(p)
            continue
        try:
            conf = float(p.get("conf"))
        except (TypeError, ValueError):
            continue
        if conf >= 0.5:
            pts.append(p)
    if pts:
        r["pass_through"] = False
        r["points"] = pts
        r["count"] = len(pts)
        return r
    return {"code": 0, "pass_through": False, "points": [], "count": 0,
            "reason": "nothing_detected", "engine": r.get("engine", "nit_pass")}


def _click_pass(img, count=3):
    return _pick(_v8_count(img, count), solve_click_pass(img, int(count or 3)))


def _combo(img_src):
    mod = _engine("_1017_image_text_combo")
    cls = getattr(mod, "ImageTextComboSolver", None) or getattr(mod, "ComboSolver", None)
    if cls is None: raise RuntimeError("combo unavailable")
    return _unwrap_engine(cls().solve(img_src))


REGISTRY = {
    # 文字识别
    1001: {"name": "英数混合", "fn": lambda img, **kw: solve_ocr(img, 1001)},
    1002: {"name": "纯数字", "fn": lambda img, **kw: solve_ocr(img, 1002)},
    1003: {"name": "纯字母", "fn": lambda img, **kw: solve_ocr(img, 1003)},
    # 极验综合
    1010: {"name": "极验-二代三代通用", "fn": lambda bg, gap=None, **kw: _handle_slide(bg, gap)},
    # 极验三代
    1004: {"name": "极验-三代滑动", "fn": lambda bg, gap=None, **kw: _handle_slide(bg, gap)},
    1005: {"name": "极验-三代点选(选字)",
           "fn": lambda img, words=None, prompt_img=None, icons=None, **kw:
           _click_word(img, words, prompt_img, icons)},
    1006: {"name": "极验-图标点选(选物)",
           "fn": lambda img, icons=None, **kw: _icon_auto(img, icons)},
    1007: {"name": "极验-三代点选(语序选择)",
           "fn": lambda img, phrase=None, **kw:
           _word_order(img, phrase)},
    1008: {"name": "极验-三代空间推理", "fn": lambda img, question=None, **kw: _sr(img, question)},
    1019: {"name": "极验-三代九宫格",
           "fn": lambda img, pos=None, target=None, vlm=None, **kw:
           _nit_grid(img, pos, target, vlm, 3)},
    # 极验四代
    1012: {"name": "极验-四代滑动", "fn": lambda bg, gap=None, **kw: _handle_slide(bg, gap)},
    1015: {"name": "极验-四代选汉字",
           "fn": lambda img, words=None, prompt_img=None, icons=None, **kw:
           _click_word_1015(img, words, prompt_img, icons)},
    1016: {"name": "极验-四代点过",
           "fn": lambda img, count=3, target=None, vlm=None, grid=3, **kw:
           _nit_pass(img, count, target, vlm, grid)},
    1017: {"name": "极验-四代点图标",
           "fn": lambda img, icons=None, **kw: _icon_auto(img, icons)},
    1018: {"name": "极验-四代九宫格",
           "fn": lambda img, pos=None, target=None, vlm=None, **kw:
           _nit_grid(img, pos, target, vlm, 3)},
    # 易盾
    1020: {"name": "易盾-滑动拼图", "fn": lambda bg, gap=None, **kw: _handle_slide(bg, gap)},
    1021: {"name": "易盾-无感(点过)",
           "fn": lambda img=None, count=3, target=None, vlm=None, grid=3, **kw:
           _pass1021(img, count, target, vlm, grid)},
    1022: {"name": "易盾-点字",
           "fn": lambda img, words=None, prompt_img=None, icons=None, **kw:
           _yidun_word(img, words, prompt_img, icons)},
    1023: {"name": "易盾-点图标",
           "fn": lambda img, icons=None, **kw: _yidun_icon(img, icons)},
    # 新增：之前闲置的引擎
    1009: {"name": "图形-旋转滑块", "fn": lambda img, **kw: _rotation(img, kw.get("aux"))},
    1014: {"name": "趣味-消消乐", "fn": lambda img=None, ques=None, **kw: _match3_or_ques(img, ques)},
    1024: {"name": "趣味-描边画线/沿轨拖动", "fn": lambda img, **kw: _curve1024(img)},
    1025: {"name": "趣味-轨迹拖动(手势/连线/避障)",
           "fn": lambda img, kind=None, aux=None, color=None, **kw:
           _track1025(img, kind, aux, color)},
    1026: {"name": "趣味-图文组合点选",
           "fn": lambda img, icons=None, words=None, prompt_img=None, target=None, pos=None, vlm=None, grid=3, **kw:
           _nit_grid(img, pos, target, vlm, grid) if (target or pos)
           else (_click_word(img, words, prompt_img) if (words or prompt_img)
                 else (_click_icon(img, icons, prefer_iou=True) if icons else _combo(img)))},
    1027: {"name": "算术验证码(实验性)", "fn": lambda img, **kw: _arith(img)},
    1011: {"name": "长滑块专用", "fn": lambda bg, gap=None, **kw: _long_slider(bg, gap)},
}

UNKNOWN_TYPE_FALLBACK = 1002


_UNKNOWN_ALNUM = 1001
_UNKNOWN_DIGIT = UNKNOWN_TYPE_FALLBACK
_UNKNOWN_LETTER = 1003


_HOMOGLYPH = {"O": "0", "o": "0", "D": "0", "Q": "0", "I": "1", "i": "1",
              "l": "1", "L": "1", "|": "1", "Z": "2", "z": "2", "S": "5",
              "s": "5", "B": "8", "G": "6", "g": "6", "q": "9", "T": "7"}


def _homoglyph(s):
    return "".join(_HOMOGLYPH.get(c, c) for c in s)


def _unknown_fail(result, type_code):
    """未知型分支：内层失败透传，坏图统一 -102。"""
    if isinstance(result, dict) and result.get("code") not in (None, 0):
        msg = str(result.get("error") or "")
        low = msg.lower()
        code = -102 if ("load fail" in low or "解码失败" in msg or "decode" in low) else -2
        return _json_safe({"code": code, "error": msg or "solver failed",
                           "type": type_code})
    return None


def _solve_unknown(type_code, params):
    """未注册题型：三路兜底（1001 主 / 1003 同串 / 1002 数字）。

    2026-11-28 实测（699 行：D 设计集 300、V 独立验证 399）：
    - 1002 当未知型读 1001 图 0/100、1003 图 0/100（只读数字）；
    - 1001 当未知型读 1001 90/100、1002 52/100、1003 75/100；
    - 1001 与 1003 的输出 casefold 相同时，原图 94% 是 1003 皮肤，
      此时 1003 路由更准（D 88/100 vs 75/100，V 87/100 vs 71/100）。
    规则：1001 结果含非数字且与 1003 casefold 一致 -> 取 1003；
          1001 全数字 -> 1002 全数字时取 1002；
          1001 含非数字但同构(l/1,O/0,S/5)映射后 == 1002 全数字 -> 取 1002；
          其余取 1001。
    成绩：D 268/300=89.33%，V 342/399=85.71%（旧规则 D 85.00%、V 81.45%），
    V 四个分型零回退。
    """
    alnum = REGISTRY.get(_UNKNOWN_ALNUM)
    digit = REGISTRY.get(_UNKNOWN_DIGIT)
    letter = REGISTRY.get(_UNKNOWN_LETTER)
    if alnum is None and digit is None:
        return {"code": -1, "error": f"不支持的题型: {type_code}"}
    if alnum is not None:
        result = alnum["fn"](**params)
        failed = _unknown_fail(result, type_code)
        if failed is not None:
            return failed
        text = str((result or {}).get("text") or (result or {}).get("raw") or "")
        if text:
            if letter is not None and not text.isdigit():
                alt = letter["fn"](**params)
                alt_text = str((alt or {}).get("text") or (alt or {}).get("raw") or "")
                if alt_text and alt_text.casefold() == text.casefold():
                    return _json_safe({"code": 0, "type": type_code, "name": letter["name"],
                                       "data": _apply_offset(type_code, alt),
                                       "auto_routed": True,
                                       "inferred_type": _UNKNOWN_LETTER})
            use_digit = False
            if digit is not None:
                alt = digit["fn"](**params)
                alt_text = str((alt or {}).get("text") or (alt or {}).get("raw") or "")
                if alt_text.isdigit():
                    if text.isdigit():
                        use_digit = True
                    elif len(_homoglyph(text)) == len(alt_text) and _homoglyph(text) == alt_text:
                        use_digit = True
            if use_digit:
                return _json_safe({"code": 0, "type": type_code, "name": digit["name"],
                                   "data": _apply_offset(type_code, alt),
                                   "auto_routed": True, "inferred_type": _UNKNOWN_DIGIT})
            return _json_safe({"code": 0, "type": type_code, "name": alnum["name"],
                               "data": _apply_offset(type_code, result),
                               "auto_routed": True, "inferred_type": _UNKNOWN_ALNUM})
    if digit is None:
        return {"code": -1, "error": f"不支持的题型: {type_code}"}
    result = digit["fn"](**params)
    return _json_safe({"code": 0, "type": type_code, "name": digit["name"],
                       "data": _apply_offset(type_code, result),
                       "auto_routed": True, "inferred_type": _UNKNOWN_DIGIT})


def solve(type_code: int, **params) -> dict:
    """统一入口。

    未知题型（未注册的 type_code）不再直接报错：只要带了图像，就自动落到通用
    OCR 分支（1001 主，1003 同串取 1003，纯数字/同构数字交 1002 裁决），
    并在结果里标 auto_routed / inferred_type。没有图像才报错。
    """
    entry = REGISTRY.get(type_code)
    auto = False
    if not entry:
        has_img = any(params.get(k) for k in ("img", "image", "path", "file", "image_path"))
        if not has_img:
            return {"code": -1, "error": f"不支持的题型: {type_code}"}
        return _solve_unknown(type_code, params)
    try:
        from solver.preprocess import image_bytes
        import os
        for key in ("img", "bg", "gap", "aux", "prompt_img"):
            value = params.get(key)
            if isinstance(value, (str, bytes, bytearray, memoryview, os.PathLike)):
                params[key] = image_bytes(value)
        if params.get("icons"):
            params["icons"] = [image_bytes(value) if isinstance(value,
                (str, bytes, bytearray, memoryview, os.PathLike)) else value for value in params["icons"]]
        result = entry["fn"](**params)
        if not isinstance(result, dict):
            return {"code": -500, "error": "engine result must be an object", "type": type_code}
        result = _apply_offset(type_code, result)
        if isinstance(result, dict) and result.get("code") not in (None, 0):
            msg = str(result.get("error") or result.get("message") or result.get("msg") or "")
            low = msg.lower()
            if "load fail" in low or "解码失败" in msg or "decode" in low:
                return _json_safe({"code": -102, "error": msg or "image decode failed",
                                   "type": type_code})
            try:
                inner = int(result.get("code"))
            except Exception:
                inner = -2
            return _json_safe({"code": inner, "error": msg or "solver failed",
                               "type": type_code, "data": result})
        problem = result_problem(type_code, _json_safe(result), params)
        if problem:
            return _json_safe({"code": -2, "error": problem, "type": type_code, "data": result})
        out = {"code": 0, "type": type_code, "name": entry["name"], "data": result}
        if auto:
            out["auto_routed"] = True
            out["inferred_type"] = UNKNOWN_TYPE_FALLBACK
        return _json_safe(out)
    except Exception as e:
        msg = str(e)
        low = msg.lower()
        code = -102 if ("load fail" in low or "解码失败" in msg or "decode" in low) else -2
        return _json_safe({"code": code, "error": msg, "type": type_code,
                           "auto_routed": auto})
    try:
        result = entry["fn"](**params)
        result = _apply_offset(type_code, result)
        return _json_safe({"code": 0, "type": type_code, "name": entry["name"], "data": result})
    except Exception as e:
        return _json_safe({"code": -2, "error": str(e), "type": type_code})

