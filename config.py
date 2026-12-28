# -*- coding: utf-8 -*-
"""Global config - all paths anchored to H drive, no C drive usage.
支持从 .env 文件加载环境变量，便于部署时配置。"""
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "__cache"
MODELS = CACHE / "models"
ARTIFACTS = ROOT / "logs"
ARTIFACTS.mkdir(exist_ok=True)
CACHE.mkdir(exist_ok=True)

try:
    from dotenv import load_dotenv
    env_path = ROOT / ".env"
    if env_path.exists():
        load_dotenv(env_path)
except Exception:
    pass

os.environ.setdefault("PIP_CACHE_DIR", str(CACHE / "pip"))
os.environ.setdefault("XDG_CACHE_HOME", str(CACHE))
os.environ.setdefault("HF_HOME", str(CACHE / "hf"))
os.environ.setdefault("ONNXRUNTIME_CACHE", str(CACHE / "onnx"))


def _file_version():
    """VERSION 文件是版本号的唯一真源；缺文件才回退 D6。"""
    try:
        return (ROOT / "VERSION").read_text(encoding="utf-8").strip() or "D6"
    except Exception:
        return "D6"


HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "15666"))
APP_VERSION = os.getenv("APP_VERSION") or _file_version()
OCR_RETRY = int(os.getenv("OCR_RETRY", "3"))
SLIDE_SCALES = [1.0, 0.9, 0.8]
ADMIN_KEY = os.getenv("ADMIN_KEY", "changeme")
LOG_LEVEL = os.getenv("LOG_LEVEL", "info")
CACHE_LIMIT = int(os.getenv("CACHE_LIMIT", "1000"))
INFER_TIMEOUT = int(os.getenv("INFER_TIMEOUT", "120000"))  # VLM 逐格型（1016/1018 target）单请求 27 次模型调用，30s 不够
RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "120"))
INFER_WORKERS = max(1, int(os.getenv("INFER_WORKERS", "2")))
INFER_QUEUE_LIMIT = max(0, int(os.getenv("INFER_QUEUE_LIMIT", "2")))
CPU_THREADS = max(1, int(os.getenv("CPU_THREADS", "2")))
PRELOAD_MODE = os.getenv("PRELOAD_MODE", "core").lower()

for _thread_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_thread_var] = str(CPU_THREADS)

# 全局偏移补偿（单位：像素）。键为 type_code 或 "default"。
# 例：{"default": [0, 0], "1005": [2, -1]}
COORD_OFFSETS = {
    "default": [0, 0],
    # "1005": [2, -1],
    # "1006": [1, 0],
}
