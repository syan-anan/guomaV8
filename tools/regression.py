"""Bounded, serial evaluation with explicit truth and per-vendor results."""
import argparse
import base64
import json
import math
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.smoke import request

MAX_CASES = 200
MAX_BYTES = 50 << 20


def validate_manifest(path):
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("manifest exceeds the 50 MiB corpus budget")
    root = path.resolve().parent
    manifest = json.loads(path.read_text(encoding="utf-8"))
    cases = manifest.get("cases", []) if isinstance(manifest, dict) else []
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1 or not isinstance(cases, list) or not 1 <= len(cases) <= MAX_CASES:
        raise ValueError("manifest must have schema_version=1 and 1..200 cases")
    size, ids, paths = path.stat().st_size, set(), set()
    for case in cases:
        if not isinstance(case, dict) or not isinstance(case.get("id"), str) or not case["id"] or case["id"] in ids:
            raise ValueError("case ids must be present and unique")
        ids.add(case["id"])
        if not case.get("vendor") or not case.get("source") or case.get("truth_verified") is not True:
            raise ValueError("each case needs vendor, source and verified truth")
        if case.get("synthetic") is not True and case.get("synthetic") is not False:
            raise ValueError("each case must explicitly declare synthetic true or false")
        payload, expected = case.get("request"), case.get("expected")
        if not isinstance(payload, dict) or type(payload.get("type")) is not int or payload["type"] not in range(1001, 1028) or payload["type"] in (1013, 1021) or not isinstance(expected, list) or not expected:
            raise ValueError("pass-through and unlabeled cases cannot enter accuracy evaluation")
        files = case.get("files", {})
        if not isinstance(files, dict):
            raise ValueError("files must map request fields to fixture paths")
        for field, spec in files.items():
            if not isinstance(field, str) or not field or not all(field.split(".")) or not isinstance(spec, str):
                raise ValueError("fixture field and path must be nonempty strings")
            candidate = (root / spec).resolve()
            if not candidate.is_relative_to(root) or not candidate.is_file():
                raise ValueError("fixture file is missing or outside the case folder")
            if candidate not in paths:
                paths.add(candidate)
                size += candidate.stat().st_size
        for spec in expected:
            if not isinstance(spec, dict) or not isinstance(spec.get("path"), str) or not spec["path"].startswith("data.") or not all(spec["path"].split(".")) or "value" not in spec:
                raise ValueError("expected results must declare a data path and a ground-truth value")
            tolerance = spec.get("tolerance", 0)
            if type(tolerance) not in (int, float) or not math.isfinite(tolerance) or tolerance < 0:
                raise ValueError("tolerance must be finite and nonnegative")
        if size > MAX_BYTES:
            raise ValueError("fixture files and manifest exceed the 50 MiB corpus budget")
    if size > MAX_BYTES:
        raise ValueError("fixture files exceed the 50 MiB corpus budget")
    return root, cases, size


def matches(actual, expected, tolerance=0):
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        return type(actual) in (int, float) and math.isfinite(actual) and math.isfinite(expected) and abs(actual - expected) <= tolerance
    if isinstance(expected, list):
        return isinstance(actual, list) and len(actual) == len(expected) and all(matches(a, b, tolerance) for a, b in zip(actual, expected))
    if isinstance(expected, dict):
        return isinstance(actual, dict) and all(k in actual and matches(actual[k], v, tolerance) for k, v in expected.items())
    return type(actual) is type(expected) and actual == expected


def extract(value, path):
    for part in path.split("."):
        value = value[int(part)] if isinstance(value, list) else value[part]
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--base-url", default="http://127.0.0.1:15666")
    parser.add_argument("--report", type=Path, default=ROOT / "logs/regression/latest.json")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    root, cases, size = validate_manifest(args.manifest)
    if args.validate_only:
        print(json.dumps({"valid": True, "cases": len(cases), "bytes": size}, ensure_ascii=False))
        return 0
    outcomes = []
    for case in cases:
        payload = json.loads(json.dumps(case["request"]))
        for field, relative in case.get("files", {}).items():
            raw = (root / relative).read_bytes()
            parts, target = field.split("."), payload
            for part in parts[:-1]:
                target = target[int(part)] if isinstance(target, list) else target.setdefault(part, {})
            key = int(parts[-1]) if isinstance(target, list) else parts[-1]
            target[key] = base64.b64encode(raw).decode("ascii")
        started = time.monotonic()
        checks, err, observed = [], None, {}
        try:
            status, body = request(args.base_url, "/solve", payload, timeout=130)
            checks.append(status < 400 and body.get("code") == 0)
            for spec in case["expected"]:
                actual = extract(body, spec["path"])
                observed[spec["path"]] = actual
                checks.append(matches(actual, spec["value"], spec.get("tolerance", 0)))
            if not checks[0]:
                err = str(body.get("message") or body.get("code"))
        except Exception as exc:
            err = str(exc)
            checks.append(False)
        outcomes.append({"id": case["id"], "type": case["request"]["type"], "vendor": case["vendor"],
            "synthetic": case["synthetic"], "passed": all(checks), "error": err,
            "expected": case["expected"], "actual": observed,
            "elapsed_ms": round((time.monotonic() - started) * 1000, 2)})
        time.sleep(0.1)
    grouped = {}
    for outcome in outcomes:
        key = f"{outcome['type']}/{outcome['vendor']}/{'synthetic' if outcome['synthetic'] else 'real'}"
        group = grouped.setdefault(key, {"count": 0, "passed": 0, "elapsed": []})
        group["count"] += 1
        group["passed"] += outcome["passed"]
        group["elapsed"].append(outcome["elapsed_ms"])
    for group in grouped.values():
        times = sorted(group.pop("elapsed"))
        group["rate"] = round(group["passed"] / group["count"], 4)
        group["p50_ms"] = round(statistics.median(times), 2)
        group["p95_ms"] = times[max(0, math.ceil(len(times) * 0.95) - 1)]
    report = {"manifest": str(args.manifest.resolve()), "cases": len(outcomes), "fixture_bytes": size,
              "groups": grouped, "outcomes": outcomes, "passed": sum(item["passed"] for item in outcomes)}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + chr(10), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if all(item["passed"] for item in outcomes) else 1


if __name__ == "__main__":
    raise SystemExit(main())
