"""Quick readiness check; --deep also streams SHA-256 for every resource."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solver.modelcheck import verify_models


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--deep", action="store_true")
    args = parser.parse_args()
    ok, problems = verify_models(deep=args.deep)
    print(json.dumps({"ready": ok, "deep": args.deep, "problems": problems}, ensure_ascii=False, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
