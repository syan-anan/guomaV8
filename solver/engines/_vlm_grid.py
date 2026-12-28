# -*- coding: utf-8 -*-
"""VLM 逐格判定后端（可选）：题面给文字目标时，逐格问本地 VLM「这一格是否包含 X」。

设计：
- 无 target → 参数错误；有 target 时使用配置的 VLM 端点。
- 有 target → 返回命中格子编号与格子中心坐标，顺序按 1..9。
- 单次调用最多 20s；共享 API 总期限，失败显式返回依赖/超时错误。
"""
from __future__ import annotations

import base64
import json
import os
import time
import urllib.request
import urllib.error
import socket

import cv2
import numpy as np
from solver.runtime import remaining_time, DependencyUnavailable

DEFAULT_URL = os.getenv("VLM_URL", "http://127.0.0.1:15721/v1/chat/completions")
DEFAULT_MODEL = os.getenv("VLM_MODEL", "cn:deepseek-v4.1-flash")
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_RESPONSES_URLS = set()

Q_CELL = ("这一格图里有没有{t}？{h}"
          "用 JSON 回答：{{\"has\":true或false,\"frac\":{t}占本格面积百分比整数0-100}}。只输出 JSON。")

DISAMB = {
    "飞机": "注意：不是水上飞机。",
    "自行车": "注意：不是摩托车。",
    "船": "注意：不是水上飞机。",
    "公交车": "注意：不是卡车，也不是火车。",
    "摩托车": "注意：不是自行车。",
    "水上飞机": "注意：是能停在水面的飞机，不是普通飞机，也不是船。",
    "火车": "注意：不是公交车。",
    "卡车": "注意：不是公交车。",
    "汽车": "注意：不是公交车，也不是卡车。",
}

Q_CELL_YES = ("这是九宫格验证码的第 {i} 格（第{r}行第{c}列）。"
             "题目要求点击所有包含「{t}」的格子。这一格里是否包含「{t}」？"
             "只回 JSON：{{\"has\":true}} 或 {{\"has\":false}}")
Q_CELL_ONE = ("这是验证码图片中的第 {i} 个候选区域。"
              "题目要求点击所有包含「{t}」的位置。这里是否包含「{t}」？"
              "只回 JSON：{{\"has\":true}} 或 {{\"has\":false}}")


def _post(png, question, url, model, retries=2, timeout=20):
    b64 = base64.b64encode(png).decode()
    image_url = f"data:image/png;base64,{b64}"
    use_responses = url.rstrip('/').endswith('/responses') or url in _RESPONSES_URLS
    if use_responses and url.rstrip('/').endswith('/chat/completions'):
        url = url.rstrip('/')[:-len('chat/completions')] + 'responses'
    chat_body = {
        "model": model,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": question},
            {"type": "image_url", "image_url": {"url": image_url}},
        ]}],
        "max_tokens": 128,
        "temperature": 0,
    }
    responses_body = {"model": model, "input": [{"role": "user", "content": [
        {"type": "input_text", "text": question},
        {"type": "input_image", "image_url": image_url},
    ]}], "max_output_tokens": 256, "store": False}
    failure = None
    attempt = 0
    while attempt <= retries:
        data = json.dumps(responses_body if use_responses else chat_body).encode()
        request_timeout = remaining_time(timeout)
        try:
            req = urllib.request.Request(url, data=data, headers={
                "Authorization": "Bearer " + os.getenv("VLM_KEY", "sk-local"),
                "Content-Type": "application/json"})
            with _OPENER.open(req, timeout=request_timeout) as r:
                j = json.loads(r.read(1 << 20).decode("utf-8"))
            if use_responses:
                if j.get("error") or j.get("status") in ("failed", "incomplete", "cancelled"):
                    raise ValueError("incomplete response")
                content = ''.join(part.get('text', '') for item in j.get('output', [])
                    if item.get('type') == 'message' for part in item.get('content', [])
                    if part.get('type') == 'output_text')
            else:
                content = j["choices"][0]["message"]["content"]
            if not isinstance(content, str) or not content.strip():
                raise ValueError("empty content")
            return content
        except urllib.error.HTTPError as exc:
            error_code = ''
            try:
                detail = json.loads(exc.read(65536).decode('utf-8'))
                error_code = str((detail.get('error') or {}).get('code') or detail.get('code') or '')
            except (ValueError, AttributeError, TypeError):
                pass
            if not use_responses and exc.code == 400 and error_code == 'chat_completions_disabled' and url.rstrip('/').endswith('/chat/completions'):
                _RESPONSES_URLS.add(url)
                url = url.rstrip('/')[:-len('chat/completions')] + 'responses'
                use_responses = True
                continue
            safe_code = error_code if error_code.replace('_', '').isalnum() else ''
            failure = DependencyUnavailable(f"VLM 请求失败 (HTTP {exc.code})" + (f": {safe_code}" if safe_code else ''))
            if exc.code not in (429, 500, 502, 503, 504):
                break
        except (TimeoutError, socket.timeout) as exc:
            failure = TimeoutError("VLM 请求超时")
        except urllib.error.URLError as exc:
            failure = (TimeoutError("VLM 请求超时") if isinstance(exc.reason, (TimeoutError, socket.timeout))
                       else DependencyUnavailable("VLM 不可用"))
        except (ValueError, KeyError, IndexError, TypeError):
            failure = DependencyUnavailable("VLM 不可用或返回格式错误")
        if attempt < retries:
            time.sleep(remaining_time(1))
        attempt += 1
    remaining_time()
    raise failure or DependencyUnavailable("VLM 不可用")


def _png(im):
    ok, buf = cv2.imencode(".png", im)
    return buf.tobytes() if ok else b""


def _parse_has(rep):
    import re as _re
    if not isinstance(rep, str) or not rep.strip():
        raise DependencyUnavailable("VLM 返回内容为空")
    text = rep.strip()
    match = _re.search(r"\{.*?\}", text, _re.S)
    if match:
        try:
            result = json.loads(match.group())
            if not isinstance(result.get("has"), bool):
                raise ValueError("has must be a boolean")
            frac = max(0, min(100, int(result.get("frac", 0))))
            return result["has"], frac
        except (ValueError, TypeError):
            raise DependencyUnavailable("VLM 返回内容无法判定") from None
    if text.lower() in ("true", "有", "是"):
        return True, 0
    if text.lower() in ("false", "没有", "否"):
        return False, 0
    raise DependencyUnavailable("VLM 返回内容无法判定")


def _vote_has(votes):
    return sum(votes) * 2 > len(votes)


def _grid_bounds(gray, n, axis):
    """沿 axis 找 n 段边界：优先用全白缝（gap），找不到则等分。"""
    a = gray.min(axis=axis)
    white = a > 245
    segs = []
    k = 0
    while k < len(white):
        if white[k]:
            st = k
            while k < len(white) and white[k]:
                k += 1
            segs.append((st, k))
        else:
            k += 1
    # 只保留内部缝（不贴边），取最宽 n-1 条
    inner = [t for t in segs if t[0] > 2 and t[1] < len(white) - 2]
    inner.sort(key=lambda t: -(t[1] - t[0]))
    inner = sorted(inner[:max(0, n - 1)])
    if len(inner) == n - 1:
        bounds = [0] + [(t[0] + t[1]) // 2 for t in inner] + [len(white)]
        return bounds
    L = len(white)
    return [int(round(L * q / n)) for q in range(n + 1)]


def solve_grid(img, target, url=None, model=None, grid=3, upscale=2, fracthr=0, votes=1, mode="frac"):
    if not target:
        raise ValueError("target required")
    url = url or DEFAULT_URL
    model = model or DEFAULT_MODEL
    h_img, w_img = img.shape[:2]
    board = min(h_img, w_img)
    sub = img[:board, :board]
    g = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)
    xs = _grid_bounds(g, grid, 0)
    ys = _grid_bounds(g, grid, 1)
    cells, hits = [], []
    for r in range(grid):
        for c in range(grid):
            remaining_time()
            x0, x1 = xs[c], xs[c + 1]
            y0, y1 = ys[r], ys[r + 1]
            pad = 2
            x0, x1 = min(x0 + pad, x1), max(x1 - pad, x0 + pad + 1)
            y0, y1 = min(y0 + pad, y1), max(y1 - pad, y0 + pad + 1)
            tile = sub[y0:y1, x0:x1]
            if tile.size == 0:
                continue
            if mode != "frac":
                upscale = 1
            if upscale > 1:
                tile = cv2.resize(tile, ((x1 - x0) * upscale, (y1 - y0) * upscale),
                                  interpolation=cv2.INTER_LANCZOS4)
            idx = r * grid + c + 1
            _h = DISAMB.get(target, "")
            _tpl = Q_CELL if mode == "frac" else Q_CELL_YES
            q = _tpl.replace("{h}", _h).format(i=idx, r=r + 1, c=c + 1, t=target)
            if _h and "{h}" not in _tpl:
                q = q + _h
            has, frac = False, 0
            _nv = max(1, int(votes))
            _votes = []
            for _v in range(_nv):
                _has, _frac = _parse_has(_post(_png(tile), q, url, model))
                frac = max(frac, _frac)
                _votes.append(1 if (_has and (mode != "frac" or _frac > fracthr)) else 0)
            _yes = sum(_votes)
            if _nv > 1 and 0 < _yes < len(_votes):
                _has, _frac = _parse_has(_post(_png(tile), q, url, model))
                frac = max(frac, _frac)
                _votes.append(1 if (_has and (mode != "frac" or _frac > fracthr)) else 0)
                _yes = sum(_votes)
            has = _vote_has(_votes)
            cells.append({"idx": idx, "x": (x0 + x1) // 2, "y": (y0 + y1) // 2,
                          "has": has, "frac": frac})
            if has:
                hits.append(idx)
    return {"cells": cells, "hits": hits, "target": target, "bounds": [xs, ys]}


def solve_nine_grid_vlm(img, letters, url=None, model=None):
    """3x3 字母点选（极验三代九宫格变体）：逐格识别包含哪些字母，按 letters 顺序取出坐标."""
    raise NotImplementedError
