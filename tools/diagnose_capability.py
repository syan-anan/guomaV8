"""Bounded follow-ups which observe existing engines without modifying them."""
import argparse
import asyncio
import base64
import json
from pathlib import Path
import os
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from evaluate_capability import BASE, AUDIT, inputs, judge


def emit(label, action):
    start = time.monotonic()
    try:
        result = {"label": label, "result": action()}
    except Exception as exc:
        result = {"label": label, "exception": type(exc).__name__ + ": " + str(exc)[:1200],
                  "traceback": traceback.format_exc(limit=7)}
    result["elapsed_ms"] = round((time.monotonic() - start) * 1000, 1)
    with (AUDIT / "diagnostics.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(result, ensure_ascii=False, default=str) + "\n")
    print(label, "exception" if "exception" in result else "finished", flush=True)


async def transport():
    import httpx
    from api.server import app, _inference, _vlm_inference
    all_cases = json.loads((BASE / "cases.json").read_text(encoding="utf-8"))["cases"]
    ids = ("1005_amort_1", "1005_qingtongbu", "1006_geetest", "1006_bilibili",
           "1023_yidun_panel", "1027_math_10", "1025_gesture")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://evaluation.local") as client:
        for cid in ids:
            case = next(c for c in all_cases if c["id"] == cid)
            payload = inputs(case)
            def prefix(v):
                if isinstance(v, str) and len(v) > 120:
                    return "data:image/png;base64," + v
                if isinstance(v, dict):
                    return {k: prefix(x) for k, x in v.items()}
                if isinstance(v, list):
                    return [prefix(x) for x in v]
                return v
            start = time.monotonic()
            response = await client.post("/solve", json=prefix(payload))
            body = response.json()
            emit(cid + "_data_uri", lambda: {"body": body, "case": case, **judge(case, body),
                  "request_elapsed_ms": round((time.monotonic() - start) * 1000, 1)})
    _inference.close()
    _vlm_inference.close()


def worker(group):
    from solver.runtime import configure_cpu
    configure_cpu()
    if group == "transport":
        asyncio.run(transport())
    elif group == "text":
        from solver.engines._text_select_v8 import get_pipe, solve_text
        emit("text_v8_pipeline_init", lambda: {"class": type(get_pipe()).__name__})
        emit("text_v8_bytes", lambda: solve_text((BASE / "generated/amort_1_scene.png").read_bytes(),
            prompt_img=(BASE / "generated/amort_1_prompt.png").read_bytes()))
    elif group == "yidun":
        from solver.engines._icon_yidun import solve
        case = next(c for c in json.loads((BASE / "cases.json").read_text(encoding="utf-8"))["cases"] if c["id"] == "1023_yidun_panel")
        def call():
            data = solve((ROOT / case["image"]).read_bytes())
            body = {"code": data.get("code", 0), "data": data}
            return {"body": body, **judge(case, body)}
        emit("yidun_engine_bytes", call)
    elif group == "ocr":
        from solver.ocr import _clean_seq_keep, _post_fix
        for code, text in ((1001, "aB7xQ"), (1003, "aBcDe")):
            emit(f"ocr_cleaner_{code}", lambda code=code, text=text: {"input": text,
                "clean_seq": _clean_seq_keep(text, code), "post_fix": _post_fix(_clean_seq_keep(text, code), code)})
    elif group == "vlm":
        import urllib.request
        import urllib.error
        from urllib.parse import urlsplit
        from solver.engines._vlm_grid import DEFAULT_URL, DEFAULT_MODEL
        import cv2
        im = cv2.imread(str(BASE / "recaptcha/grid-independent/001/bg.jpg"))[:100, :100]
        ok, b = cv2.imencode(".png", im)
        payload = {"model": DEFAULT_MODEL, "messages": [{"role": "user", "content": [
            {"type": "text", "text": "图中有公交车吗？只回答有或没有。"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b).decode()}}]}], "max_tokens": 16, "temperature": 0}
        def probe():
            request = urllib.request.Request(DEFAULT_URL, data=json.dumps(payload).encode(), headers={
                "Authorization": "Bearer " + os.getenv("VLM_KEY", "sk-local"), "Content-Type": "application/json"})
            u = urlsplit(DEFAULT_URL)
            out = {"url_host": u.hostname, "port": u.port, "model": DEFAULT_MODEL}
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            try:
                with opener.open(request, timeout=5) as response:
                    out.update(status=response.status, response=response.read(4096).decode("utf-8", errors="replace"))
            except urllib.error.HTTPError as exc:
                out.update(status=exc.code, response=exc.read(4096).decode("utf-8", errors="replace"))
            except urllib.error.URLError as exc:
                out["error"] = str(exc)
            return out
        emit("vlm_bounded_probe", probe)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker")
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return
    from resource_limits import ProcessBudget
    env = dict(os.environ, CPU_THREADS="1", INFER_WORKERS="1", PRELOAD_MODE="none", INFER_TIMEOUT="45000",
        CACHE_LIMIT="0", RATE_LIMIT_PER_MINUTE="0", PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8",
        OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
        CUDA_VISIBLE_DEVICES="-1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    for group in ("text", "transport", "yidun", "ocr", "vlm"):
        meta = AUDIT / f"diag_{group}_process.json"
        if meta.exists():
            continue
        budget = ProcessBudget(1536)
        info = {"group": group, "memory_limit_mb": 1536, "cpu_affinity": 1, "priority": "below-normal"}
        with (AUDIT / f"diag_{group}.log").open("w", encoding="utf-8") as log:
            child = subprocess.Popen([sys.executable, "-B", __file__, "--worker", group], cwd=ROOT, env=env,
                stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            try:
                budget.assign(child)
                try:
                    child.wait(timeout=100)
                    info["exit_code"] = child.returncode
                except subprocess.TimeoutExpired:
                    info["timeout"] = True
            finally:
                budget.close()
                if child.poll() is None:
                    child.terminate()
                child.wait(timeout=5)
                info["peak_job_memory_bytes"] = budget.peak_bytes
                info["process_stopped"] = child.poll() is not None
        meta.write_text(json.dumps(info, indent=2), encoding="utf-8")
        print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
