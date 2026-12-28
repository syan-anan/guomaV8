"""Build a low-impact model inventory and digests for joinable shards."""
import ctypes
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    if sys.platform == "win32":
        kernel = ctypes.windll.kernel32
        kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x4000)
        kernel.SetThreadPriority(kernel.GetCurrentThread(), -2)
    paths = list((ROOT / "cnn").iterdir())
    paths += list((ROOT / "vendor/text_select/model").iterdir())
    paths += [ROOT / "vendor/text_select/configs/v8.toml", ROOT / "__cache/glyphbank_multi.npz",
              ROOT / "solver/engines/_icon_plates.npz"]
    groups = {}
    artifacts = []
    for path in sorted(paths):
        if not path.is_file() or ".bak" in path.name or (path.name.endswith(".pt") and path.with_name(path.name + ".part00").exists()):
            continue
        relative, size = path.relative_to(ROOT).as_posix(), path.stat().st_size
        artifact, group = {"path": relative, "size": size, "sha256": None}, None
        if path.name.endswith((".part00", ".part01")):
            name = path.name[:-7]
            group = groups.setdefault(name, {"digest": hashlib.sha256(), "size": 0, "parts": []})
            group["parts"].append(path.name)
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
                if group:
                    group["digest"].update(block)
                    group["size"] += len(block)
                time.sleep(0.002)
        artifact["sha256"] = digest.hexdigest()
        artifacts.append(artifact)
    joined = []
    for name, group in groups.items():
        expected = [f"{name}.part{index:02d}" for index in range(len(group["parts"]))]
        if group["parts"] != expected:
            raise ValueError("non-contiguous model shards: " + name)
        joined.append({"path": f"cnn/{name}", "size": group["size"],
                       "sha256": group["digest"].hexdigest(), "parts": group["parts"]})
    manifest = {"schema_version": 1, "version": (ROOT / "VERSION").read_text().strip(),
                "verification": {"readiness": "size_and_metadata", "deep": "all_sha256",
                                    "sha256_for_joined_shards": True},
                "artifacts": artifacts, "joined": joined}
    target = ROOT / "models.manifest.json"
    target.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + chr(10), encoding="utf-8")
    print(f"{target}: {len(artifacts)} resources, {sum(item['size'] for item in artifacts):,} bytes")


if __name__ == "__main__":
    main()
