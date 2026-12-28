import asyncio
import importlib
import sys
import time
import types
import unittest
from unittest.mock import patch

import httpx


registry = types.ModuleType("solver.registry")
registry.REGISTRY = {code: {"name": str(code)} for code in range(1001, 1028) if code != 1013}
registry.solve = lambda *args, **kwargs: {"code": 0, "data": {"text": "1234"}}
ocr = types.ModuleType("solver.ocr")
ocr.preload_ocr_models = lambda: None
click = types.ModuleType("solver.click")
click.preload_click_models = lambda: None
stubs = {"solver.registry": registry, "solver.ocr": ocr, "solver.click": click}
previous = {name: sys.modules.get(name) for name in stubs}
try:
    sys.modules.update(stubs)
    server = importlib.import_module("api.server")
finally:
    for name, module in previous.items():
        if module is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = module


class ApiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        server._cache.clear()
        server._rate_buckets.clear()
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app), base_url="http://test")

    async def asyncTearDown(self):
        await self.client.aclose()

    async def test_retry_preserves_engine_failure(self):
        with patch.object(server, "solve", return_value={"code": -500, "message": "engine unavailable", "data": {}}):
            response = await self.client.post("/solve/retry", json={"type": 1001, "image": "stub"})
        self.assertEqual(response.json()["code"], -500)
        self.assertEqual(response.json()["message"], "engine unavailable")

    async def test_legacy_ocr_preserves_engine_failure(self):
        with patch.object(server, "solve", return_value={"code": -102, "error": "image decode failed"}):
            response = await self.client.post("/apiv1/ocr", data={"type": 1001, "image": "stub"})
        self.assertEqual(response.json()["code"], -102)
        self.assertEqual(response.json()["message"], "image decode failed")

    async def test_legacy_slide_preserves_engine_failure(self):
        with patch.object(server, "solve", return_value={"code": -102, "error": "image decode failed"}):
            response = await self.client.post("/apiv1/slide", data={"bg": "stub"})
        self.assertEqual(response.json()["code"], -102)

    async def test_retry_recovers_from_transient_failure(self):
        results = [{"code": -500, "error": "transient"}, {"code": 0, "data": {"text": "1234", "confidence": 0.8}}]
        with patch.object(server, "solve", side_effect=results):
            response = await self.client.post("/solve/retry?attempts=2", json={"type": 1001, "image": "stub"})
        self.assertEqual(response.json()["code"], 0)
        self.assertEqual(response.json()["data"]["text"], "1234")

    async def test_health_stays_responsive_during_inference(self):
        def slow(*args, **kwargs):
            time.sleep(0.15)
            return {"code": 0, "data": {"text": "1234"}}
        with patch.object(server, "solve", side_effect=slow):
            started = time.monotonic()
            solving = asyncio.create_task(self.client.post("/solve", json={"type": 1001, "image": "stub"}))
            await asyncio.sleep(0.01)
            health = await self.client.get("/health")
            health_elapsed = time.monotonic() - started
            await solving
        self.assertEqual(health.status_code, 200)
        self.assertLess(health_elapsed, 0.10)

    async def test_timeout_preserves_message(self):
        def slow(*args, **kwargs):
            time.sleep(0.08)
            return {"code": 0, "data": {"text": "late"}}
        with patch.object(server, "INFER_TIMEOUT", 20), patch.object(server, "solve", side_effect=slow):
            response = await self.client.post("/solve", json={"type": 1001, "image": "stub"})
            await asyncio.sleep(0.09)
        self.assertEqual(response.json()["code"], -504)
        self.assertTrue(response.json()["message"])

    async def test_rate_limit_covers_legacy_entry(self):
        with patch.object(server, "RATE_LIMIT_PER_MINUTE", 1):
            await self.client.post("/solve", json={"type": 1001, "image": "stub"})
            response = await self.client.post("/apiv1/ocr", data={"type": 1001, "image": "stub"})
        self.assertEqual(response.json()["code"], -429)

    async def test_cached_calls_are_counted(self):
        before = server._stats["total"]
        for _ in range(2):
            response = await self.client.post("/solve", json={"type": 1001, "image": "stub"})
            self.assertEqual(response.json()["code"], 0)
        self.assertEqual(server._stats["total"] - before, 2)

    async def test_all_registered_types_keep_the_contract(self):
        for code in registry.REGISTRY:
            with self.subTest(type=code):
                if code in (1001, 1002, 1003, 1027):
                    data = {"text": "1234"}
                elif code in (1004, 1010, 1011, 1012, 1020):
                    data = {"distance": 0, "total_distance": 0}
                elif code == 1009:
                    data = {"angle": 0}
                elif code == 1014:
                    data = {"swap": [[0, 0], [0, 1]]}
                elif code in (1024, 1025):
                    data = {"path": [[1, 2], [3, 4]]}
                else:
                    data = {"points": [{"x": n, "y": 2} for n in range(3)], "count": 3}
                with patch.object(server, "solve", return_value={"code": 0, "data": data}):
                    response = await self.client.post("/solve", json={"type": code, "image": "stub"})
                body = response.json()
                self.assertEqual(response.status_code, 200)
                self.assertEqual(body["type"], code)
                self.assertEqual(body["code"], 0)
                self.assertEqual(body["data"], data)

    async def test_empty_points_are_not_successful_or_cached(self):
        data = {"points": [], "count": 0, "engine": "test"}
        with patch.object(server, "solve", return_value={"code": 0, "data": data}) as solve:
            for _ in range(2):
                response = await self.client.post("/solve", json={"type": 1023, "image": "stub"})
                self.assertEqual(response.json()["code"], -2)
                self.assertEqual(response.json()["data"]["engine"], "test")
        self.assertEqual(solve.call_count, 2)

    async def test_batch_returns_each_engine_error(self):
        with patch.object(server, "solve", return_value={"code": -500, "error": "broken"}):
            response = await self.client.post("/batch_solve", json={"items": [{"type": 1001, "image": "stub"}, {"type": 1004, "image": "stub"}]})
        self.assertEqual(response.json()["count"], 2)
        self.assertEqual([item["code"] for item in response.json()["results"]], [-500, -500])

    async def test_batch_is_not_silently_truncated(self):
        response = await self.client.post("/batch_solve", json={"items": [{"type": 1001}] * 51})
        self.assertEqual(response.status_code, 422)

    async def test_retry_stops_after_success(self):
        with patch.object(server, "solve", return_value={"code": 0, "data": {"text": "1234"}}) as solve:
            response = await self.client.post("/solve/retry?attempts=3", json={"type": 1001, "image": "stub"})
        self.assertEqual(response.json()["code"], 0)
        self.assertEqual(solve.call_count, 1)

    async def test_retry_uses_one_deadline(self):
        def fail(*args, **kwargs):
            time.sleep(0.025)
            return {"code": -500, "error": "transient"}
        with patch.object(server, "INFER_TIMEOUT", 40), patch.object(server, "solve", side_effect=fail):
            response = await self.client.post("/solve/retry?attempts=3", json={"type": 1001, "image": "stub"})
            await asyncio.sleep(0.04)
        self.assertEqual(response.json()["code"], -504)

    async def test_vlm_dependency_error_is_not_cached(self):
        with patch.object(server, "solve", return_value={"code": -502, "error": "VLM offline"}) as solve:
            for _ in range(2):
                response = await self.client.post("/solve", json={"type": 1018, "image": "stub", "extra": {"target": "car"}})
                self.assertEqual(response.json()["code"], -502)
        self.assertEqual(solve.call_count, 2)

    async def test_readiness_reports_missing_model(self):
        from solver import modelcheck
        with patch.object(modelcheck, "verify_models", return_value=(False, [{"file": "weights.onnx", "state": "missing"}])):
            response = await self.client.get("/ready")
        self.assertEqual(response.status_code, 503)
        self.assertFalse(response.json()["ready"])

    async def test_same_ip_cannot_bypass_limit_with_forwarded_header(self):
        with patch.object(server, "RATE_LIMIT_PER_MINUTE", 1):
            await self.client.post("/solve", json={"type": 1001}, headers={"X-Forwarded-For": "192.0.2.1"})
            response = await self.client.post("/solve", json={"type": 1001}, headers={"X-Forwarded-For": "192.0.2.2"})
        self.assertEqual(response.json()["code"], -429)


if __name__ == "__main__":
    unittest.main()
