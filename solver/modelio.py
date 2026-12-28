# -*- coding: utf-8 -*-
"""Local model file resolution.

Release trees split files larger than GitHub's 100 MB per-file limit into
`<name>.part00`, `<name>.part01`, ... .  `ensure()` reassembles them once
into `__cache/models/joined/<name>` and returns a usable path.  When the whole
file is already on disk the path is returned untouched, so behaviour is
identical for a training checkout.
"""
import os
import hashlib
import tempfile
import threading
from functools import lru_cache
from pathlib import Path
from solver.modelcheck import expected_model, file_sha256

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_JOINED = os.path.join(ROOT, "__cache", "models", "joined")
_CHUNK = 8 << 20
_verified = {}


@lru_cache(maxsize=32)
def _model_lock(path):
    return threading.Lock()


def shards(path):
    source = Path(path)
    parts = sorted(source.parent.glob(source.name + ".part[0-9][0-9]"))
    for index, part in enumerate(parts):
        if part.name != source.name + f".part{index:02d}" or part.stat().st_size <= 0:
            raise ValueError("模型分片缺失或为空: " + str(part))
    return [str(part) for part in parts]


def _valid(path, spec):
    if not os.path.isfile(path) or os.path.getsize(path) <= 0:
        return False
    if spec is None:
        return True
    info = os.stat(path)
    if info.st_size != spec["size"]:
        return False
    signature = (info.st_mtime_ns, info.st_size, spec["sha256"])
    if _verified.get(path) == signature:
        return True
    if file_sha256(path) != spec["sha256"]:
        return False
    _verified[path] = signature
    return True


def ensure(path):
    path = os.fspath(path)
    with _model_lock(os.path.abspath(path)):
        spec = expected_model(path)
        if _valid(path, spec):
            return path
        parts = shards(path)
        if not parts:
            raise FileNotFoundError("模型缺失或完整性校验失败: " + path)
        if spec and [os.path.basename(part) for part in parts] != spec["parts"]:
            raise ValueError("模型分片清单不完整: " + path)
        total = sum(os.path.getsize(part) for part in parts)
        if spec and total != spec["size"]:
            raise ValueError("模型分片大小不匹配: " + path)
        os.makedirs(_JOINED, exist_ok=True)
        target = os.path.join(_JOINED, os.path.basename(path))
        if _valid(target, spec) and os.path.getsize(target) == total:
            return target
        descriptor, tmp = tempfile.mkstemp(prefix=os.path.basename(path) + ".", suffix=".tmp", dir=_JOINED)
        digest = hashlib.sha256()
        try:
            with os.fdopen(descriptor, "wb") as output:
                for part in parts:
                    with open(part, "rb") as source:
                        for block in iter(lambda: source.read(_CHUNK), b""):
                            output.write(block)
                            digest.update(block)
            if spec and digest.hexdigest() != spec["sha256"]:
                raise ValueError("模型分片 SHA-256 校验失败: " + path)
            os.replace(tmp, target)
            return target
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
