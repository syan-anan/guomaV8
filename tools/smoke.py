"""Low-concurrency, HTTP readiness and optional synthetic OCR smoke."""
import argparse
import base64
import json
import sys
import time
from pathlib import Path

import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def request(base, route, payload=None, timeout=5):
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {} if body is None else {"Content-Type": "application/json"}
    req = urllib.request.Request(base.rstrip("/") + route, data=body, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return response.status, json.loads(response.read().decode("utf-8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:15666")
    parser.add_argument("--regression", action="store_true")
    parser.add_argument("--strict-answers", action="store_true")
    args = parser.parse_args()
    deadline = time.monotonic() + 15
    while True:
        try:
            base_url = args.base_url.rstrip("/")
            health_code, health = request(base_url, "/health")
            ready_code, ready_json = request(base_url, "/ready")
            types_code, typed = request(base_url, "/types")
            if max(health_code, ready_code, types_code) >= 400:
                raise AssertionError("health, readiness, or types endpoint returned HTTP error")
            items = typed.get("data", {}).get("types", [])
            codes = [item["code"] for item in items]
            if len(codes) != 26 or len(set(codes)) != 26:
                raise AssertionError(f"expected 26 unique type codes, got {len(codes)}")
            if not ready_json.get("ready"):
                raise AssertionError("model readiness check failed")
            result = {"health": health_code, "ready": ready_json,
                      "types": len(codes), "synthetic_regression": None}
            if args.regression:
                base = ROOT / "tests/fixtures/synthetic_ocr"
                manifest = json.loads((base / "cases.json").read_text(encoding="utf-8"))
                if manifest.get("kind") != "synthetic_smoke_not_real_accuracy":
                    raise AssertionError("refusing to score non-synthetic or undeclared cases")
                outcomes = []
                for case in manifest["cases"]:
                    raw = (base / case["image"]).read_bytes()
                    import hashlib
                    if hashlib.sha256(raw).hexdigest() != case["sha256"]:
                        raise AssertionError(f"fixture hash mismatch: {case['image']}")
                    code, body = request(base_url, "/solve", {"type": case["type"],
                                          "image": base64.b64encode(raw).decode("ascii")}, timeout=130)
                    answer = body.get("data", {}).get("text")
                    passed = code < 400 and body.get("code") == 0 and answer == case["answer"]
                    baseline_match = (code < 400 and body.get("code") == case.get("baseline_code", 0)
                                      and answer == case.get("baseline_text", case["answer"]))
                    outcomes.append({"image": case["image"], "expected": case["answer"],
                                     "actual": answer, "code": body.get("code"), "passed": passed,
                                     "baseline_match": baseline_match})
                result["synthetic_regression"] = {"passed": sum(x["passed"] for x in outcomes),
                    "baseline_matches": sum(x["baseline_match"] for x in outcomes),
                    "total": len(outcomes), "accuracy_claim": False, "cases": outcomes}
                if not all(x["passed"] if args.strict_answers else x["baseline_match"] for x in outcomes):
                    print(json.dumps(result, ensure_ascii=False, indent=2), file=sys.stderr)
                    return 1
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        except (urllib.error.URLError, KeyError, ValueError, TimeoutError) as exc:
            if time.monotonic() >= deadline:
                print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
                return 1
            time.sleep(1)
        except AssertionError as exc:
            print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
            return 1


if __name__ == "__main__":
    raise SystemExit(main())
