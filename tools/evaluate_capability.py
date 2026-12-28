"""Serial, resource-bounded real API evaluation with independent answer oracles."""
import argparse
import asyncio
import base64
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "tests/fixtures/capability_20261211"
AUDIT = ROOT / "logs/capability_20261211"
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]


def xy(p):
    return [float(p["x"]), float(p["y"])] if isinstance(p, dict) else [float(p[0]), float(p[1])]


def point_segment(p, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    t = max(0, min(1, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / max(dx * dx + dy * dy, 1e-12)))
    return math.dist(p, [a[0] + t * dx, a[1] + t * dy])


def directed_distance(path, reference):
    return max(min(point_segment(p, a, b) for a, b in zip(reference, reference[1:])) for p in path)


def judge(case, body):
    o, d = case["oracle"], body.get("data", {})
    kind = o["kind"]
    code = body.get("code")
    if code != 0:
        return {"status": "dependency-blocked" if code == -502 else "failed",
                "reason": body.get("message") or body.get("error") or f"code={code}"}
    if d.get("error"):
        return {"status": "failed", "reason": "API success contains engine error: " + str(d["error"])}
    measure = {}
    passed = False
    if kind == "text":
        measure = {"actual": str(d.get("text", "")), "expected": o["value"]}
        passed = measure["actual"] == o["value"]
    elif kind in ("slide", "angle", "number"):
        key = o.get("path", "angle" if kind == "angle" else ("total_distance" if case["type"] == 1011 else "distance"))
        actual = d.get(key)
        if isinstance(actual, (float, int)):
            error = abs(actual - o["value"])
            if kind == "angle":
                error = abs((actual - o["value"] + 180) % 360 - 180)
            passed = error <= o["tolerance"]
            measure = {"actual": actual, "expected": o["value"], "error": error, "tolerance": o["tolerance"]}
        else:
            measure = {"missing": key}
        if kind == "slide" and passed:
            track = d.get("trajectory") if case["type"] == 1011 else d.get("track")
            if track:
                measure["track_end"] = xy(track[-1])[0]
                passed = abs(measure["track_end"] - actual) <= 2
            elif actual > 0:
                passed = False
                measure["track_missing"] = True
    elif kind in ("points", "boxes", "grid"):
        pts = [xy(p) for p in d.get("points", [])]
        measure = {"actual": pts, "expected": o["value"]}
        if kind == "grid":
            cells = [min(2, max(0, int(p[1] * 3 / o["height"]))) * 3 + min(2, max(0, int(p[0] * 3 / o["width"]))) + 1 for p in pts]
            measure["actual_cells"] = cells
            passed = len(cells) == len(set(cells)) and sorted(cells) == sorted(o["value"])
        elif len(pts) == len(o["value"]):
            if kind == "boxes":
                margin = o.get("margin", 0)
                good = [b[0] - margin <= p[0] <= b[2] + margin and b[1] - margin <= p[1] <= b[3] + margin for p, b in zip(pts, o["value"])]
                measure["per_target"] = good
                passed = all(good)
            else:
                candidates = [o["value"]] if o.get("ordered", True) else itertools.permutations(o["value"])
                errors = min(([math.dist(a, b) for a, b in zip(pts, q)] for q in candidates), key=max)
                measure["errors"] = errors
                passed = max(errors, default=0) <= o["tolerance"]
    elif kind == "swap":
        swap = d.get("swap", [])
        cells = [(int(p["row"]), int(p["col"])) if isinstance(p, dict) else (int(p[0]), int(p[1])) for p in swap]
        measure = {"swap": cells, "board": o["board"]}
        if len(cells) == 2 and all(0 <= r < 3 and 0 <= c < 3 for r, c in cells):
            (r, c), (s, t) = cells
            board = [row[:] for row in o["board"]]
            board[r][c], board[s][t] = board[s][t], board[r][c]
            passed = abs(r - s) + abs(c - t) == 1 and (any(len(set(row)) == 1 for row in board) or any(len({board[r][c] for r in range(3)}) == 1 for c in range(3)))
            measure["after"] = board
    elif kind in ("path", "endpoints", "avoid"):
        path = [xy(p) for p in d.get("path", [])]
        ends = [xy(d["start"]), xy(d["end"])] if d.get("start") is not None and d.get("end") is not None else ([path[0], path[-1]] if path else [])
        measure = {"endpoints": ends, "path_points": len(path)}
        if kind in ("path", "endpoints") and len(ends) == 2:
            expected = [o["value"][0], o["value"][-1]]
            err = min(max(math.dist(a, b) for a, b in zip(ends, expected)), max(math.dist(a, b) for a, b in zip(ends, reversed(expected))))
            measure["endpoint_error"] = err
            passed = err <= o["tolerance"]
            if kind == "path":
                if len(path) < 2:
                    passed = False
                else:
                    err_path = max(directed_distance(path, o["value"]), directed_distance(o["value"], path))
                    measure["path_hausdorff_px"] = err_path
                    passed = passed and err_path <= o["tolerance"]
        elif kind == "avoid" and len(path) >= 2:
            target_error = math.dist(path[-1], o["target"])
            clearance = float("inf")
            for a, b in zip(path, path[1:]):
                for step in range(max(2, int(math.dist(a, b) * 2)) + 1):
                    f = step / max(2, int(math.dist(a, b) * 2))
                    x, y = a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f
                    for bx, by, w, h in o["obstacles"]:
                        clearance = min(clearance, math.hypot(max(bx - x, 0, x - bx - w), max(by - y, 0, y - by - h)))
            measure.update(target_error=target_error, min_obstacle_clearance_px=clearance)
            passed = target_error <= o["tolerance"] and clearance >= o["radius"]
    elif kind == "passthrough":
        passed = d.get("pass_through") is True and d.get("points") == []
        measure = {"pass_through": d.get("pass_through"), "points": d.get("points")}
    else:
        return {"status": "unverified", "reason": "No independent label"}
    return {"status": "passed" if passed else "failed", "reason": "oracle matched" if passed else "independent truth mismatch", "measure": measure}


def inputs(case):
    def encode(path):
        value = base64.b64encode(Path(path).read_bytes()).decode()
        return ("data:image/png;base64," + value) if case.get("input_encoding") == "data-uri" else value
    def resolve(value):
        if isinstance(value, dict) and set(value) == {"$file"}:
            return encode(ROOT / value["$file"])
        if isinstance(value, list):
            return [resolve(v) for v in value]
        if isinstance(value, dict):
            return {k: resolve(v) for k, v in value.items()}
        return value
    body = {"type": case["type"], "extra": resolve(case["extra"])}
    for key in ("image", "gap_image"):
        if case.get(key):
            body[key] = encode(ROOT / case[key])
    return body


async def worker(code, cases):
    import httpx
    from api.server import app, _inference, _vlm_inference
    output = AUDIT / f"type_{code}.jsonl"
    finished = {json.loads(s)["case"]["id"] for s in output.read_text(encoding="utf-8").splitlines()} if output.exists() else set()
    cases = [case for case in cases if case["id"] not in finished]
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://evaluation.local") as client:
            with output.open("a", encoding="utf-8") as out:
                for case in cases:
                    start = time.monotonic()
                    try:
                        response = await client.post("/solve", json=inputs(case))
                        body = response.json()
                        verdict = judge(case, body)
                        row = {"case": case, "http_status": response.status_code, "body": body, **verdict}
                    except Exception as exc:
                        row = {"case": case, "status": "harness-error", "reason": type(exc).__name__ + ": " + str(exc)}
                    row["elapsed_ms"] = round((time.monotonic() - start) * 1000, 1)
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    out.flush()
                    print(case["id"], row["status"], row["elapsed_ms"], flush=True)
                    await asyncio.sleep(0.05)
    finally:
        _inference.close()
        _vlm_inference.close()


def run(args, cases):
    from resource_limits import ProcessBudget
    types = sorted({c["type"] for c in cases})
    if args.types:
        types = [int(x) for x in args.types.split(",")]
    env = dict(os.environ, CPU_THREADS="1", INFER_WORKERS="1", INFER_QUEUE_LIMIT="1",
        PRELOAD_MODE="none", INFER_TIMEOUT="55000", CACHE_LIMIT="0", RATE_LIMIT_PER_MINUTE="0",
        PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
        CUDA_VISIBLE_DEVICES="-1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    for code in types:
        meta = AUDIT / f"type_{code}_process.json"
        output = AUDIT / f"type_{code}.jsonl"
        finished = {json.loads(s)["case"]["id"] for s in output.read_text(encoding="utf-8").splitlines()} if output.exists() else set()
        pending = [c for c in cases if c["type"] == code and c["id"] not in finished]
        if meta.exists() and not args.redo and not pending:
            print(code, "already evaluated; preserving output", flush=True)
            continue
        previous = json.loads(meta.read_text(encoding="utf-8")) if meta.exists() else None
        if output.exists() and args.redo:
            backup = AUDIT / "before_followup"
            backup.mkdir(exist_ok=True)
            import shutil
            if not (backup / output.name).exists():
                shutil.copy2(output, backup / output.name)
                shutil.copy2(meta, backup / meta.name)
            output.unlink()
        budget = ProcessBudget(memory_mb=args.memory_mb)
        start = time.monotonic()
        info = {"type": code, "memory_limit_mb": args.memory_mb, "timeout_s": args.timeout,
                "cpu_affinity": 1, "priority": "below-normal", "transport": "real /solve via ASGI, no socket listener"}
        if previous and not args.redo:
            info["prior_runs"] = [previous]
        with (AUDIT / f"type_{code}.log").open("w", encoding="utf-8") as log:
            child = subprocess.Popen([sys.executable, "-B", __file__, "--worker", str(code),
                "--output-dir", str(AUDIT)], cwd=ROOT, env=env,
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
            try:
                budget.assign(child)
                try:
                    child.wait(timeout=args.timeout)
                    info["exit_code"] = child.returncode
                except subprocess.TimeoutExpired:
                    info["timeout"] = True
            finally:
                budget.close()
                if child.poll() is None:
                    child.terminate()
                child.wait(timeout=5)
                info["process_stopped"] = child.poll() is not None
                info["peak_job_memory_bytes"] = budget.peak_bytes
                info["elapsed_s"] = round(time.monotonic() - start, 2)
        meta.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
        rows = [json.loads(s) for s in output.read_text(encoding="utf-8").splitlines()] if output.exists() else []
        print(json.dumps({**info, "cases_finished": len(rows), "passed": sum(r["status"] == "passed" for r in rows)}, ensure_ascii=False), flush=True)
    rows, processes = [], []
    for code in sorted({c["type"] for c in cases}):
        p = AUDIT / f"type_{code}.jsonl"
        rows.extend(json.loads(s) for s in p.read_text(encoding="utf-8").splitlines()) if p.exists() else None
        p = AUDIT / f"type_{code}_process.json"
        if p.exists():
            processes.append(json.loads(p.read_text(encoding="utf-8")))
    manifest_cases = {c["id"]: c for c in cases}
    for row in rows:
        row["case"] = manifest_cases[row["case"]["id"]]
        if "body" in row:
            row.update(judge(row["case"], row["body"]))
    done = {r["case"]["id"] for r in rows}
    for c in cases:
        if c["id"] not in done:
            process = next((p for p in processes if p["type"] == c["type"]), {})
            rows.append({"case": c, "status": "resource-blocked" if process else "pending",
                         "reason": "Type process exceeded time/memory budget or exited; see process/log", "process": process})
    report = {"date": "2026-12-11", "version": (ROOT / "VERSION").read_text().strip(),
              "manifest_sha256": hashlib.sha256((BASE / "cases.json").read_bytes()).hexdigest(),
              "processes": processes, "results": rows}
    (AUDIT / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    global AUDIT
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=int)
    parser.add_argument("--types")
    parser.add_argument("--redo", action="store_true")
    parser.add_argument("--memory-mb", type=int, default=1536)
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    AUDIT = args.output_dir.resolve()
    if not AUDIT.is_relative_to(ROOT / "logs"):
        parser.error("output-dir must be inside the project logs folder")
    if AUDIT == ROOT / "logs/capability_20261211":
        parser.error("the original capability baseline is frozen; use a new output-dir")
    AUDIT.mkdir(parents=True, exist_ok=True)
    cases = json.loads((BASE / "cases.json").read_text(encoding="utf-8"))["cases"]
    if args.worker:
        asyncio.run(worker(args.worker, [c for c in cases if c["type"] == args.worker]))
    else:
        run(args, cases)


if __name__ == "__main__":
    main()
