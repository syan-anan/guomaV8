"""Release resource checks without loading inference sessions."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_KEYS = {"model", "base", "switch_model", "gate_model"}


@lru_cache(maxsize=4)
def _manifest(path, modified):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("schema_version") != 1 or not value.get("artifacts"):
        raise ValueError("invalid model manifest")
    if not isinstance(value["artifacts"], list) or any(
        not isinstance(item, dict) or not isinstance(item.get("path"), str)
        or not isinstance(item.get("size"), int) or item["size"] <= 0
        or not isinstance(item.get("sha256"), str) or len(item["sha256"]) != 64
        or any(char not in "0123456789abcdef" for char in item["sha256"].lower())
        for item in value["artifacts"]
    ):
        raise ValueError("invalid model manifest records")
    return value


def load_manifest(root=None):
    path = Path(root or ROOT) / "models.manifest.json"
    return _manifest(str(path), path.stat().st_mtime_ns)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def expected_model(path):
    try:
        relative = Path(path).resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return None
    manifest = load_manifest()
    return next((item for item in manifest.get("joined", []) if item["path"] == relative), None)


def _references(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if key in MODEL_KEYS and isinstance(item, str) and item.endswith((".onnx", ".npz", ".safetensors")):
                yield item.replace(chr(92), "/")
            else:
                yield from _references(item)
    elif isinstance(value, list):
        for item in value:
            yield from _references(item)


def verify_models(root=None, deep=False):
    root = Path(root or ROOT).resolve()
    try:
        manifest = load_manifest(root)
    except (OSError, ValueError, TypeError):
        return False, [{"file": "models.manifest.json", "state": "missing_or_invalid"}]
    bad = []
    for item in manifest["artifacts"]:
        relative = item["path"]
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            bad.append({"file": relative, "state": "outside_project"})
            continue
        try:
            size = path.stat().st_size
            if size <= 0 or size != item["size"]:
                bad.append({"file": relative, "state": "size_mismatch"})
            elif deep and item.get("sha256") and file_sha256(path) != item["sha256"]:
                bad.append({"file": relative, "state": "sha256_mismatch"})
        except OSError:
            bad.append({"file": relative, "state": "missing"})
    for path in (root / "cnn").glob("*.json"):
        try:
            metadata = json.loads(path.read_text(encoding="utf-8"))
            for relative in set(_references(metadata)):
                model = root / relative if relative.startswith("cnn/") else path.parent / relative
                if not model.is_file() or model.stat().st_size <= 0:
                    bad.append({"file": relative, "state": "metadata_reference_missing",
                                "metadata": path.relative_to(root).as_posix()})
        except (OSError, ValueError, TypeError):
            bad.append({"file": path.relative_to(root).as_posix(), "state": "invalid_metadata"})
    return not bad, bad


def type_capabilities(type_code):
    if type_code == 1021:
        return {"mode": "pass_through", "accuracy_scored": False,
                "vlm_required_when": "image and extra.target"}
    if type_code in (1016, 1018, 1019, 1026):
        return {"mode": "offline_or_vlm", "vlm_required_when": "extra.target",
                "positions_are": "caller_supplied_answers"}
    return {"mode": "offline"}
