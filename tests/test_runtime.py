import asyncio
import hashlib
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from api.inference import InferencePool, InferenceBusy
from solver import modelcheck, modelio
from solver.engines import _vlm_grid as vlm
from solver.runtime import inference_deadline, remaining_time, DependencyUnavailable

ROOT = Path(__file__).resolve().parents[1]


class PoolTests(unittest.IsolatedAsyncioTestCase):
    async def test_timeout_does_not_release_running_work(self):
        pool = InferencePool(1, 0, "test")
        gate, started = threading.Event(), threading.Event()
        def block():
            started.set()
            gate.wait(0.25)
        try:
            with self.assertRaises(TimeoutError):
                await pool.run(block, deadline=time.monotonic() + 0.03)
            self.assertTrue(started.is_set())
            self.assertEqual(pool.snapshot()["pending"], 1)
            with self.assertRaises(InferenceBusy):
                await pool.run(lambda: None, deadline=time.monotonic() + 1)
            gate.set()
            for _ in range(20):
                if pool.snapshot()["pending"] == 0:
                    break
                await asyncio.sleep(0.005)
            self.assertEqual(pool.snapshot()["pending"], 0)
            self.assertEqual(await pool.run(lambda: 7, deadline=time.monotonic() + 1), 7)
        finally:
            gate.set()
            pool.close()

    async def test_cancelled_queued_work_never_runs(self):
        pool = InferencePool(1, 1, "test")
        gate = threading.Event()
        queued_ran = []
        try:
            running = asyncio.create_task(pool.run(lambda: gate.wait(0.5), deadline=time.monotonic() + 1))
            await asyncio.sleep(0.01)
            with self.assertRaises(TimeoutError):
                await pool.run(lambda: queued_ran.append(True), deadline=time.monotonic() + 0.02)
            gate.set()
            await running
            self.assertEqual(queued_ran, [])
            self.assertEqual(pool.snapshot()["pending"], 0)
        finally:
            gate.set()
            pool.close()

    async def test_deadline_reaches_worker(self):
        pool = InferencePool(1, 0)
        try:
            remaining = await pool.run(lambda: remaining_time(5), deadline=time.monotonic() + 0.5)
            self.assertGreater(remaining, 0)
            self.assertLessEqual(remaining, 0.5)
        finally:
            pool.close()


class ModelTests(unittest.TestCase):
    def test_invalid_manifest_returns_not_ready(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "logs") as folder:
            root = Path(folder)
            for value in ([], {"schema_version": 1, "artifacts": [{"path": "a", "size": 1, "sha256": "z" * 64}]}):
                (root / "models.manifest.json").write_text(json.dumps(value), encoding="utf-8")
                modelcheck._manifest.cache_clear()
                self.assertFalse(modelcheck.verify_models(root)[0])

    def test_missing_external_tensor_fails_readiness(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "logs") as folder:
            root = Path(folder)
            (root / "cnn").mkdir()
            (root / "cnn/model.onnx").write_bytes(b"model")
            records = [{"path": "cnn/model.onnx", "size": 5, "sha256": hashlib.sha256(b"model").hexdigest()},
                       {"path": "cnn/model.onnx.data", "size": 10, "sha256": "0" * 64}]
            (root / "models.manifest.json").write_text(json.dumps({"schema_version": 1, "artifacts": records}), encoding="utf-8")
            ok, problems = modelcheck.verify_models(root)
            self.assertFalse(ok)
            self.assertIn({"file": "cnn/model.onnx.data", "state": "missing"}, problems)

    def test_same_size_corruption_detected_by_hash(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "logs") as folder:
            root = Path(folder)
            (root / "model.onnx").write_bytes(b"wrong")
            records = [{"path": "model.onnx", "size": 5, "sha256": hashlib.sha256(b"right").hexdigest()}]
            (root / "models.manifest.json").write_text(json.dumps({"schema_version": 1, "artifacts": records}), encoding="utf-8")
            self.assertTrue(modelcheck.verify_models(root)[0])
            ok, problems = modelcheck.verify_models(root, deep=True)
            self.assertFalse(ok)
            self.assertEqual(problems[0]["state"], "sha256_mismatch")

    def test_shards_join_atomically_and_repair_corrupt_cache(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "logs") as folder:
            root = Path(folder)
            path = root / "model.pt"
            path.with_name("model.pt.part00").write_bytes(b"hello")
            path.with_name("model.pt.part01").write_bytes(b"world")
            spec = {"size": 10, "sha256": hashlib.sha256(b"helloworld").hexdigest(),
                    "parts": ["model.pt.part00", "model.pt.part01"]}
            with patch.object(modelio, "_JOINED", str(root / "joined")), patch.object(modelio, "expected_model", return_value=spec):
                joined = Path(modelio.ensure(path))
                self.assertEqual(joined.read_bytes(), b"helloworld")
                joined.write_bytes(b"wrongwrong")
                self.assertEqual(Path(modelio.ensure(path)).read_bytes(), b"helloworld")
                self.assertEqual(list((root / "joined").glob("*.tmp")), [])

    def test_shards_must_be_contiguous(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "logs") as folder:
            path = Path(folder) / "model.pt"
            path.with_name("model.pt.part00").write_bytes(b"a")
            path.with_name("model.pt.part02").write_bytes(b"b")
            with self.assertRaises(ValueError):
                modelio.shards(path)


class VlmTests(unittest.TestCase):
    def test_real_registry_preserves_vlm_dependency_and_timeout_errors(self):
        import base64
        import importlib
        registry = importlib.import_module("solver.registry")
        image = base64.b64encode((ROOT / "tests/fixtures/synthetic_ocr/ocr_01.png").read_bytes()).decode()
        for exception, code in ((DependencyUnavailable("offline"), -502), (TimeoutError("slow"), -504)):
            with patch.object(vlm, "solve_grid", side_effect=exception):
                for type_code in (1016, 1018, 1019, 1021, 1026):
                    with self.subTest(type=type_code, code=code):
                        result = registry.solve(type_code, img=image, target="test target", vlm="http://127.0.0.1:1")
                        self.assertEqual(result["code"], code)

    def test_empty_or_unreadable_reply_is_an_error(self):
        for reply in ("", "unknown", '{"has":"false"}'):
            with self.subTest(reply=reply), self.assertRaises(DependencyUnavailable):
                vlm._parse_has(reply)

    def test_no_target_is_not_a_dependency_error(self):
        self.assertEqual(vlm._parse_has('{"has": false, "frac": 0}'), (False, 0))
        self.assertEqual(vlm._parse_has('{"has": true, "frac": 70}'), (True, 70))

    def test_expired_deadline_makes_no_network_call(self):
        with patch.object(vlm._OPENER, "open") as opening:
            with self.assertRaises(TimeoutError), inference_deadline(time.monotonic() - 1):
                vlm._post(b"image", "question", "http://127.0.0.1:1", "test", retries=0)
            opening.assert_not_called()

    def test_connection_failure_is_not_no_target(self):
        import urllib.error
        with patch.object(vlm._OPENER, "open", side_effect=urllib.error.URLError("offline")):
            with self.assertRaises(DependencyUnavailable):
                vlm._post(b"image", "question", "http://127.0.0.1:1", "test", retries=0)


if __name__ == "__main__":
    unittest.main()
