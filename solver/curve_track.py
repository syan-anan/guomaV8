# -*- coding: utf-8 -*-
"""Turn a fitted pixel polyline into a submittable human mouse track.

Vendor servers (tianai / yidun / geetest style) validate the submitted
trackList before comparing geometry:

  1  duration > 300 ms
  2  10 <= len <= bgWidth * 5
  3  first point within +-10 of (0, 0)
  4  y must not be constant
  5  no per-step jump larger than 50
  6  decelerating: mean dt of the last 30 pct exceeds the first 70 pct
  7  x stays below bgWidth

build() emits points relative to the first sample and reports each check.
The checks mirror BasicCaptchaTrackValidator in tianai-captcha 1.5.6.
"""
import math
import random


def _resample(path, n):
    pts = [(float(x), float(y)) for x, y in path]
    if len(pts) < 2:
        return pts * max(1, n)
    acc = [0.0]
    for i in range(1, len(pts)):
        dx = pts[i][0] - pts[i - 1][0]
        dy = pts[i][1] - pts[i - 1][1]
        acc.append(acc[-1] + math.hypot(dx, dy))
    total = acc[-1] or 1.0
    out = []
    j = 0
    for k in range(n):
        target = total * k / (n - 1)
        while j < len(acc) - 2 and acc[j + 1] < target:
            j += 1
        seg = acc[j + 1] - acc[j]
        f = 0.0 if seg <= 0 else (target - acc[j]) / seg
        x = pts[j][0] + (pts[j + 1][0] - pts[j][0]) * f
        y = pts[j][1] + (pts[j + 1][1] - pts[j][1]) * f
        out.append((x, y))
    return out


def _timeline(n, duration_ms, rng, exponent=1.7):
    ts = []
    for k in range(n):
        u = k / (n - 1)
        ts.append(duration_ms * (u ** exponent))
    for k in range(1, n - 1):
        jitter = rng.uniform(-0.18, 0.18) * max(8.0, ts[k] - ts[k - 1])
        ts[k] = ts[k] + jitter
    ts[0] = 0.0
    for k in range(1, n):
        if ts[k] <= ts[k - 1]:
            ts[k] = ts[k - 1] + 8.0
    return ts


def build(path, bg_width=None, seed=None, target_n=72):
    if path is None or len(path) < 2:
        return {}
    rng = random.Random(seed)
    n = max(12, min(int(target_n), 200))
    pts = _resample(path, n)
    if len(set(round(p[1], 2) for p in pts)) < 3:
        pts = [(x, y + rng.uniform(-0.8, 0.8)) for x, y in pts]
    x0, y0 = pts[0]
    span = math.hypot(pts[-1][0] - x0, pts[-1][1] - y0)
    duration = int(min(1400, max(520, 480 + span * 3.2)))
    ts = _timeline(n, duration, rng)
    track = []
    for (x, y), t in zip(pts, ts):
        track.append({"x": round(x - x0, 2), "y": round(y - y0, 2), "t": int(round(t))})
    track[0] = {"x": 0.0, "y": 0.0, "t": 0}
    track_abs = [{"x": round(x, 1), "y": round(y, 1), "t": int(round(t))}
                 for (x, y), t in zip(pts, ts)]
    checks = _vendor_checks(track, bg_width)
    return {
        "track": track,
        "track_abs": track_abs,
        "duration_ms": int(track[-1]["t"]),
        "track_checks": checks,
        "track_ok": all(checks.values()),
    }


def _vendor_checks(track, bg_width):
    n = len(track)
    width = float(bg_width or 300)
    c1 = track[-1]["t"] > 300
    c2 = 10 <= n <= width * 5
    c3 = abs(track[0]["x"]) <= 10 and abs(track[0]["y"]) <= 10
    c4 = len(set(round(p["y"], 3) for p in track)) > 1
    c5 = all(abs(track[i]["x"] - track[i - 1]["x"]) <= 50
             and abs(track[i]["y"] - track[i - 1]["y"]) <= 50
             for i in range(1, n))
    split = int(n * 0.7)
    start_avg = track[split - 1]["t"] / float(split) if split else 0.0
    end_avg = track[-1]["t"] / float(n - split) if n > split else 0.0
    c6 = end_avg > start_avg
    c7 = all(p["x"] < width for p in track)
    return {"duration": c1, "length": c2, "origin": c3,
            "yvar": c4, "jump": c5, "decel": c6, "width": c7}
