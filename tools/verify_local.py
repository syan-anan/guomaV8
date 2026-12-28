"""Run a short-lived local server with one CPU and a working-set ceiling."""
import base64
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from smoke import request
from resource_limits import ProcessBudget


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    audit = ROOT / "logs/upgrade_d20_1_20261211"
    audit.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, HOST="127.0.0.1", PORT="15668", CPU_THREADS="1", INFER_WORKERS="1",
               INFER_QUEUE_LIMIT="1", PRELOAD_MODE="none", PYTHONDONTWRITEBYTECODE="1",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    budget = ProcessBudget(memory_mb=1536)
    report = {"base_url": "http://127.0.0.1:15668", "resource_limit": "1 CPU, below-normal priority, 1536 MiB job memory"}
    label = "baseline" if args.baseline else "upgraded"
    command = [sys.executable, "-B", "run.py"]
    if args.baseline:
        before = audit / "before/api/server.py"
        bootstrap = ("import importlib.util,uvicorn,sys; "
            f"spec=importlib.util.spec_from_file_location('baseline_server',{str(before)!r}); "
            "server=importlib.util.module_from_spec(spec); sys.modules['baseline_server']=server; spec.loader.exec_module(server); "
            "server.app.router.on_startup.clear(); "
            "uvicorn.run(server.app,host='127.0.0.1',port=15668,log_level='warning')")
        command = [sys.executable, "-B", "-c", bootstrap]
    with (audit / (label + "_server.log")).open("w", encoding="utf-8") as log:
        child = subprocess.Popen(command, cwd=ROOT, env=env,
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                 creationflags=flags)
        try:
            budget.assign(child)
            started = time.monotonic()
            while True:
                if child.poll() is not None:
                    raise RuntimeError("test server exited during startup")
                try:
                    code, health = request(report["base_url"], "/health", timeout=0.3)
                    if code == 200:
                        break
                except Exception:
                    if time.monotonic() - started > 25:
                        raise RuntimeError("test server startup exceeded 25 seconds")
                    time.sleep(0.2)
            report["health"] = health
            report["ready"] = request(report["base_url"], "/ready")[1]
            report["types"] = len(request(report["base_url"], "/types")[1]["data"]["types"])
            if not report["ready"]["ready"] or report["types"] != 26:
                raise AssertionError("readiness or type count failed")
            base = ROOT / "tests/fixtures/synthetic_ocr"
            manifest = json.loads((base / "cases.json").read_text(encoding="utf-8"))
            outcomes = []
            for case in manifest["cases"]:
                raw = (base / case["image"]).read_bytes()
                start = time.monotonic()
                code, body = request(report["base_url"], "/solve",
                    {"type": case["type"], "image": base64.b64encode(raw).decode()}, timeout=30)
                outcomes.append({"case": case["image"], "expected": case["answer"],
                    "actual": body.get("data", {}).get("text"), "code": body.get("code"),
                    "baseline_match": body.get("data", {}).get("text") == case.get("baseline_text", case["answer"]),
                    "elapsed_ms": round((time.monotonic() - start) * 1000, 1)})
                time.sleep(0.05)
            report["synthetic_ocr"] = {"claim": "smoke only; no real-world accuracy claim", "cases": outcomes,
                "passed": sum(x["expected"] == x["actual"] and x["code"] == 0 for x in outcomes),
                "baseline_matches": sum(x["baseline_match"] and x["code"] == 0 for x in outcomes)}
            report["pass_through"] = request(report["base_url"], "/solve", {"type": 1021})[1]
            report["invalid_image"] = request(report["base_url"], "/solve", {"type": 1002, "image": "invalid"})[1]
            report["metrics"] = request(report["base_url"], "/metrics")[1]
            report["checks_passed"] = (report["synthetic_ocr"]["baseline_matches"] == len(outcomes)
                and report["pass_through"].get("data", {}).get("pass_through") is True
                and report["invalid_image"].get("code") != 0)
        finally:
            budget.close()
            report["peak_job_memory_bytes"] = budget.peak_bytes
            child.terminate()
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=5)
            report["process_stopped"] = child.poll() is not None
    (audit / (label + "_verification.json")).write_text(json.dumps(report, ensure_ascii=False, indent=2) + chr(10), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report.get("checks_passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
