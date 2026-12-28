"""Validate installed distribution versions without loading model runtimes."""
import importlib.metadata
import json
import sys
from pathlib import Path


def check(requirements):
    problems = []
    required = []
    for line in Path(requirements).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if "==" not in line or line.startswith("-"):
            continue
        name, version = line.split("==", 1)
        required.append((name.strip(), version.split(";", 1)[0].strip()))
    if not any(name == "rapidocr-onnxruntime" for name, _ in required):
        required.append(("rapidocr-onnxruntime", "1.2.3"))
    for name, expected in required:
        try:
            installed = importlib.metadata.version(name)
            if installed.split("+", 1)[0] != expected.split("+", 1)[0]:
                problems.append({"package": name, "expected": expected, "installed": installed})
        except importlib.metadata.PackageNotFoundError:
            problems.append({"package": name, "state": "missing"})
    return problems


if __name__ == "__main__":
    problems = check(sys.argv[1])
    print(json.dumps({"dependencies_ready": not problems, "problems": problems}, ensure_ascii=False))
    raise SystemExit(bool(problems))
