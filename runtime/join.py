# -*- coding: utf-8 -*-
"""Rejoin large runtime files that are stored as GitHub-safe shards.

GitHub rejects files over 100 MB, so three binaries inside runtime/site-packages
ship as .partNN siblings listed in runtime/split_manifest.json. On first start
(when the joined file is missing) this script concatenates the parts, checks the
SHA-256, and only then leaves the real file in place.
"""
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))


def main():
    manifest_path = os.path.join(ROOT, "split_manifest.json")
    if not os.path.isfile(manifest_path):
        return 0
    with open(manifest_path, "r", encoding="utf-8") as fh:
        files = json.load(fh).get("files", [])
    for item in files:
        target = os.path.join(ROOT, item["path"])
        if os.path.isfile(target) and os.path.getsize(target) == item["size"]:
            digest = hashlib.sha256()
            with open(target, "rb") as fh:
                for block in iter(lambda: fh.read(1 << 20), b""):
                    digest.update(block)
            if digest.hexdigest() == item["sha256"]:
                continue
        digest = hashlib.sha256()
        tmp = target + ".joining"
        with open(tmp, "wb") as out:
            for part in item["parts"]:
                pp = os.path.join(ROOT, part)
                if not os.path.isfile(pp):
                    print("[join] missing part:", part, file=sys.stderr)
                    try:
                        os.remove(tmp)
                    except OSError:
                        pass
                    return 1
                with open(pp, "rb") as fh:
                    for block in iter(lambda: fh.read(1 << 20), b""):
                        digest.update(block)
                        out.write(block)
        if digest.hexdigest() != item["sha256"]:
            print("[join] sha256 mismatch:", item["path"], file=sys.stderr)
            try:
                os.remove(tmp)
            except OSError:
                pass
            return 1
        os.replace(tmp, target)
        print("[join] restored", item["path"], item["size"], "bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())