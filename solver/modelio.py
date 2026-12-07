# -*- coding: utf-8 -*-
"""Local model file resolution.

Release trees split files larger than GitHub's 100 MB per-file limit into
`<name>.part00`, `<name>.part01`, ... .  `ensure()` reassembles them once
into `__cache/models/joined/<name>` and returns a usable path.  When the whole
file is already on disk the path is returned untouched, so behaviour is
identical for a training checkout.
"""
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_JOINED = os.path.join(ROOT, "__cache", "models", "joined")
_CHUNK = 8 << 20


def shards(path):
    out = []
    i = 0
    while True:
        p = "%s.part%02d" % (path, i)
        if not os.path.isfile(p):
            return out
        out.append(p)
        i += 1


def ensure(path):
    if os.path.isfile(path) and os.path.getsize(path) > 0:
        return path
    parts = shards(path)
    if not parts:
        return path
    total = sum(os.path.getsize(s) for s in parts)
    os.makedirs(_JOINED, exist_ok=True)
    target = os.path.join(_JOINED, os.path.basename(path))
    if os.path.isfile(target) and os.path.getsize(target) == total:
        return target
    tmp = target + ".tmp"
    with open(tmp, "wb") as w:
        for s in parts:
            with open(s, "rb") as r:
                shutil.copyfileobj(r, w, _CHUNK)
    os.replace(tmp, target)
    return target
