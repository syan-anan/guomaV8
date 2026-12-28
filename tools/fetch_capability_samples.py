"""Fetch only a small, fixed set of public evaluation assets."""
import argparse
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "tests/fixtures/capability_20261211"
BASE = "https://raw.githubusercontent.com/jimmy-Smile-ltl/eg_captcha/main/cases/"
COMBOS = ("geetest/slide", "yidun/jigsaw", "qingtongbu/text-click",
    "yidun/word-order", "yidun/spatial", "baidu/rotate", "geetest/icon-crush",
    "yidun/text-click-enhanced", "geetest/icon-click", "bilibili/icon-click",
    "yidun/icon-click", "tianai/curve", "tianai/gesture", "meituan/line-connect",
    "recaptcha/grid-independent", "yidun/avoid")


def fetch(relative, url=None):
    target = DEST / relative
    if target.is_file():
        return True
    total = sum(p.stat().st_size for p in DEST.rglob("*") if p.is_file()) if DEST.exists() else 0
    if total >= 30 << 20:
        raise ValueError("fixed sample budget exhausted")
    try:
        req = urllib.request.Request(url or BASE + relative, headers={"User-Agent": "syandaV8-small-evaluation"})
        with urllib.request.urlopen(req, timeout=8) as response:
            data = response.read((2 << 20) + 1)
        if len(data) > 2 << 20:
            raise ValueError("sample exceeds 2 MiB")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return True
    except (urllib.error.URLError, TimeoutError) as exc:
        print(json.dumps({"file": relative, "error": str(exc)}, ensure_ascii=False), flush=True)
        return False
    finally:
        time.sleep(0.05)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--media", action="store_true")
    args = parser.parse_args()
    for combo in COMBOS:
        folder = combo + "/001/"
        for name in ("meta.json", "result.json", "answer.txt"):
            if not args.media:
                fetch(folder + name)
        path = DEST / folder / "meta.json"
        if path.exists():
            meta = json.loads(path.read_text(encoding="utf-8"))
            if args.media:
                for role, name in meta.get("roles", {}).items():
                    if role in ("bg", "aux", "restored") and isinstance(name, str):
                        fetch(folder + name)
                print(combo, "inputs fetched", flush=True)
            else:
                print(combo, json.dumps(meta, ensure_ascii=False)[:1800], flush=True)
    if args.media:
        for source, filename in (("amort", "amort_rows.json"), ("math", "math_train.json")):
            rows = json.loads((ROOT / "logs/capability_20261211" / filename).read_text(encoding="utf-8"))["rows"]
            for item in rows:
                row = item["row"]
                fetch(f"{source}/{item['row_idx']:03}.png", row["image"]["src"])
                print(source, item["row_idx"], "input fetched", flush=True)


if __name__ == "__main__":
    main()
