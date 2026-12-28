# -*- coding: utf-8 -*-
"""FastAPI 服务层 - 验证码识别 API (打码狗风格). v2.2: +/metrics +/batch_solve"""
from __future__ import annotations
import asyncio, time, threading, hashlib, json, math
from collections import defaultdict, deque
from typing import Optional, List
from fastapi import FastAPI, Form, Request, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
import uvicorn
from config import (APP_VERSION, HOST, PORT, RATE_LIMIT_PER_MINUTE, INFER_TIMEOUT,
                    INFER_WORKERS, INFER_QUEUE_LIMIT, CACHE_LIMIT, PRELOAD_MODE)
from solver.runtime import configure_cpu
configure_cpu()
from solver.registry import REGISTRY, solve
from solver.ocr import preload_ocr_models
from solver.click import preload_click_models
from api.response import success, error, ErrorCode
from api.inference import InferencePool, InferenceBusy
from solver.contracts import result_problem

app = FastAPI(title="syandaV8", version=APP_VERSION, docs_url="/docs")


# ---------- 单接口限流 ----------
_rate_lock = threading.Lock()
_rate_buckets = defaultdict(lambda: deque())


def _rate_limit(client_ip: str, cost=1):
    """基于 client_ip 的滑动窗口限流，窗口 60 秒。"""
    if RATE_LIMIT_PER_MINUTE <= 0:
        return True
    now = time.monotonic()
    window = 60.0
    with _rate_lock:
        q = _rate_buckets[client_ip]
        while q and q[0] < now - window:
            q.popleft()
        if len(q) + cost > RATE_LIMIT_PER_MINUTE:
            return False
        q.extend([now] * cost)
        if len(_rate_buckets) > 1024:
            for key in list(_rate_buckets):
                if _rate_buckets[key] and _rate_buckets[key][-1] < now - window:
                    del _rate_buckets[key]
        return True


# ---------- 推理超时 ----------
_inference = InferencePool(INFER_WORKERS, INFER_QUEUE_LIMIT)
_vlm_inference = InferencePool(1, INFER_QUEUE_LIMIT, name="vlm")


async def _solve_with_timeout(type_code, deadline, **params):
    pool = _vlm_inference if params.get("target") and type_code in (1016, 1018, 1019, 1021, 1026) else _inference
    try:
        return await pool.run(solve, type_code, deadline=deadline, **params)
    except InferenceBusy as exc:
        return error(ErrorCode.BUSY, str(exc), type_code)
    except TimeoutError:
        return error(ErrorCode.TIMEOUT, "推理超时", type_code=type_code)
    except Exception as exc:
        return error(ErrorCode.INTERNAL_ERROR, str(exc), type_code)


@app.on_event("startup")
async def _startup():
    if PRELOAD_MODE == "none":
        return
    try:
        await asyncio.to_thread(preload_ocr_models)
        if PRELOAD_MODE == "all":
            await asyncio.to_thread(preload_click_models)
            from solver.engines._1009_clip import preload as _preload_1009
            await asyncio.to_thread(_preload_1009)
    except Exception as e:
        print(f"模型预热失败（不影响运行）: {e}")


@app.on_event("shutdown")
async def _shutdown():
    _inference.close()
    _vlm_inference.close()


# ---------- 结果缓存 ----------
_CACHE_LIMIT = max(0, CACHE_LIMIT)
_cache = {}
_cache_lock = threading.Lock()
_cache_hit = 0
_cache_miss = 0


def _cache_key(req: SolveRequest) -> str:
    """基于题型和图片内容生成缓存键。"""
    extra_json = json.dumps(req.extra, sort_keys=True, default=str) if req.extra else ""
    raw = f"{req.type}:{req.image}:{req.gap_image or ''}:{extra_json}"
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


async def _cached_solve(req: SolveRequest, deadline=None):
    """带缓存的求解，命中直接返回缓存结果。"""
    global _cache_hit, _cache_miss
    started = time.monotonic()
    key = _cache_key(req)
    with _cache_lock:
        if key in _cache:
            _cache_hit += 1
            res = _cache[key].model_copy(update={"cost_ms": round((time.monotonic() - started) * 1000, 1)})
            _record(req.type, res.cost_ms, True)
            return res
        _cache_miss += 1
    res = await _do_solve(req, deadline)
    if res.code == 0 and _CACHE_LIMIT:
        with _cache_lock:
            if len(_cache) >= _CACHE_LIMIT:
                _cache.pop(next(iter(_cache)))
            _cache[key] = res
    return res

# ---------- 监控统计 ----------
_start = time.time()
_lock = threading.Lock()
_stats = {"total": 0, "err": 0, "by_type": {}}  # by_type[code] = {count, cost_sum, ok}

def _record(type_code, cost_ms, ok):
    with _lock:
        _stats["total"] += 1
        if not ok:
            _stats["err"] += 1
        b = _stats["by_type"].setdefault(type_code, {"count": 0, "cost_sum": 0.0, "ok": 0})
        b["count"] += 1
        b["cost_sum"] += cost_ms
        if ok:
            b["ok"] += 1

class SolveRequest(BaseModel):
    type: int
    image: Optional[str] = None
    gap_image: Optional[str] = None
    extra: Optional[dict] = None

class SolveResponse(BaseModel):
    code: int
    message: str = ""
    type: int = 0
    name: str = ""
    data: dict = Field(default_factory=dict)
    conf: float = 0.0
    cost_ms: float = 0.0

def _build_params(type_code, req):
    params = {}
    if type_code in (1001, 1002, 1003, 1009, 1014, 1024, 1025, 1026, 1027) and not (type_code == 1014 and (req.extra or {}).get("ques")):
        params["img"] = req.image
        if type_code == 1026:
            params["icons"] = (req.extra or {}).get("icons", [])
            params["words"] = (req.extra or {}).get("words", [])
            params["pos"] = (req.extra or {}).get("positions")
            _tg = (req.extra or {}).get("target")
            if _tg:
                params["target"] = _tg
                params["vlm"] = (req.extra or {}).get("vlm_url")
            _pi = (req.extra or {}).get("prompt_img") or req.gap_image
            if _pi:
                params["prompt_img"] = _pi
        if type_code == 1025:
            _ex = req.extra or {}
            params["kind"] = _ex.get("kind")
            params["color"] = _ex.get("color")
            _aux = req.gap_image or _ex.get("aux")
            if _aux:
                params["aux"] = _aux
        if type_code == 1009:
            aux = req.gap_image or (req.extra or {}).get("aux")
            if aux:
                params["aux"] = aux
    elif type_code in (1004, 1010, 1011, 1012, 1020):
        params["bg"] = req.image
        if req.gap_image:
            params["gap"] = req.gap_image
    elif type_code in (1005, 1015, 1022):
        params["img"] = req.image
        params["words"] = (req.extra or {}).get("words", [])
        _pi = (req.extra or {}).get("prompt_img")
        if _pi:
            params["prompt_img"] = _pi
    elif type_code in (1006, 1017, 1023):
        params["img"] = req.image
        params["icons"] = (req.extra or {}).get("icons", [])
    elif type_code == 1007:
        params["img"] = req.image
        params["phrase"] = (req.extra or {}).get("phrase")
    elif type_code == 1008:
        params["img"] = req.image
        params["question"] = (req.extra or {}).get("question")
    elif type_code in (1018, 1019):
        params["img"] = req.image
        params["pos"] = (req.extra or {}).get("positions")
        _tg = (req.extra or {}).get("target")
        if _tg:
            params["target"] = _tg
            params["vlm"] = (req.extra or {}).get("vlm_url")
    elif type_code == 1014:
        params["img"] = req.image
        params["ques"] = (req.extra or {}).get("ques")
    elif type_code in (1016, 1021):
        params["img"] = req.image
        params["count"] = (req.extra or {}).get("count", 3)
        _tg = (req.extra or {}).get("target")
        if _tg:
            params["target"] = _tg
            params["vlm"] = (req.extra or {}).get("vlm_url")
            params["grid"] = (req.extra or {}).get("grid", 3)
    return params

def _confidence(data):
    try:
        value = float(data.get("confidence") or data.get("conf") or 0)
        return round(value, 4) if math.isfinite(value) else 0.0
    except (TypeError, ValueError):
        return 0.0


async def _do_solve(req: SolveRequest, deadline=None, attempts=1):
    t0 = time.monotonic()
    deadline = deadline if deadline is not None else t0 + INFER_TIMEOUT / 1000.0
    type_code = req.type
    entry = REGISTRY.get(type_code)
    if not entry:
        _record(type_code, 0.0, False)
        return SolveResponse(code=-1, message="unsupported " + str(type_code), type=type_code)
    params = _build_params(type_code, req)
    for _ in range(attempts):
        result = await _solve_with_timeout(type_code, deadline, **params)
        if not isinstance(result, dict):
            result = error(ErrorCode.INTERNAL_ERROR, "引擎返回格式错误", type_code)
        if result.get("code", 0) not in (-2, ErrorCode.INTERNAL_ERROR):
            break
    cost = round((time.monotonic() - t0) * 1000, 1)
    code = result.get("code", 0)
    data = result.get("data", {})
    if not isinstance(data, dict):
        code, data = ErrorCode.INTERNAL_ERROR, {}
        result["message"] = "引擎返回格式错误"
    if code == 0:
        problem = result_problem(type_code, data, params)
        if problem:
            code = -2
            result["message"] = problem
    ok = code == 0
    _record(type_code, cost, ok)
    return SolveResponse(code=code,
        message="ok" if ok else str(result.get("message") or result.get("error") or "识别失败"),
        type=type_code, name=entry["name"], data=data, conf=_confidence(data), cost_ms=cost)

@app.get("/")
async def root():
     return success({"service": "syandaV8", "version": APP_VERSION, "types": len(REGISTRY), "status": "running"})

@app.get("/health")
async def health():
     return success({"service": "syandaV8", "version": APP_VERSION, "types": len(REGISTRY), "status": "running"})

@app.get("/types")
async def list_types():
     from solver.modelcheck import type_capabilities
     return success({"types": [{"code": k, "name": v["name"], **type_capabilities(k)} for k, v in sorted(REGISTRY.items())]})

@app.get("/metrics")
async def metrics():
    with _lock:
        uptime = round(time.time() - _start, 1)
        by_type = {}
        for k, v in _stats["by_type"].items():
            by_type[str(k)] = {"count": v["count"], "avg_ms": round(v["cost_sum"]/v["count"], 2) if v["count"] else 0,
                               "ok_count": v["ok"], "ok_rate": round(v["ok"]/v["count"], 4) if v["count"] else 0}
        return success({"uptime_s": uptime, "total_requests": _stats["total"],
                 "error_requests": _stats["err"], "by_type": by_type, "ok_rate_means": "api_success_not_accuracy",
                 "cache": {"size": len(_cache), "hit": _cache_hit, "miss": _cache_miss},
                 "inference": {"cpu": _inference.snapshot(), "vlm": _vlm_inference.snapshot()}})


@app.get("/ready")
async def ready():
    """完整离线资源清单检查；外部 VLM 连接状态单独标注。"""
    from solver.modelcheck import verify_models
    ok, detail = await asyncio.to_thread(verify_models)
    return JSONResponse(status_code=200 if ok else 503,
                        content={"ready": ok, "version": APP_VERSION, "problems": detail,
                                 "check": "artifact_size_and_metadata",
                                 "dependencies": {"vlm": {"status": "not_checked",
                                     "optional": True, "required_for": "target semantic selection"}}})


def _limit_error(request, type_code, cost=1):
    client_ip = request.client.host if request.client else "unknown"
    if not _rate_limit(client_ip, cost):
        _record(type_code, 0.0, False)
        return error(ErrorCode.RATE_LIMIT, "请求过于频繁，请稍后再试", type_code)
    return None

@app.post("/solve", response_model=SolveResponse)
async def solve_captcha(req: SolveRequest, request: Request):
     limited = _limit_error(request, req.type)
     if limited:
         return limited
     return await _cached_solve(req)

@app.post("/solve/retry", response_model=SolveResponse)
async def solve_retry(req: SolveRequest, request: Request, attempts: int = Query(3, ge=1, le=10)):
    limited = _limit_error(request, req.type, attempts)
    if limited:
        return limited
    return await _do_solve(req, attempts=attempts)

class BatchRequest(BaseModel):
    items: List[SolveRequest] = Field(min_length=1, max_length=50)

@app.post("/batch_solve")
async def batch_solve(req: BatchRequest, request: Request):
     """批量接口：一次多张图，逐项识别，返回列表。上限 50。"""
     limited = _limit_error(request, 0, len(req.items))
     if limited:
         return limited
     deadline = time.monotonic() + INFER_TIMEOUT / 1000.0
     results = [await _cached_solve(item, deadline) for item in req.items]
     return {"code": 0, "count": len(results), "results": [r.model_dump() for r in results]}

@app.post("/apiv1/ocr")
async def apiv1_ocr(request: Request, image: str = Form(...), type: int = Form(1001)):
     limited = _limit_error(request, type)
     if limited:
         return limited
     result = await _cached_solve(SolveRequest(type=type, image=image))
     return {"code": result.code, "message": result.message, "data": result.data, "type": type}

@app.post("/apiv1/slide")
async def apiv1_slide(request: Request, bg: str = Form(...), gap: Optional[str] = Form(None)):
     limited = _limit_error(request, 1004)
     if limited:
         return limited
     result = await _cached_solve(SolveRequest(type=1004, image=bg, gap_image=gap))
     return {"code": result.code, "message": result.message, "data": result.data, "type": 1004}

if __name__ == "__main__":
    print("captcha solver 2.2 on " + HOST + ":" + str(PORT) + "  types=" + str(len(REGISTRY)))
    uvicorn.run(app, host=HOST, port=PORT, log_level="info")
