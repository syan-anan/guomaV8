import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import regression

ROOT = Path(__file__).resolve().parents[1]


class RegressionTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(dir=ROOT / "logs")
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        (self.root / "image.png").write_bytes(b"fixture")
        self.case = {"id": "one", "vendor": "synthetic", "source": "test vector",
            "truth_verified": True, "synthetic": True, "request": {"type": 1002},
            "files": {"image": "image.png"}, "expected": [{"path": "data.text", "value": "1234"}]}
        self.manifest = self.root / "cases.json"

    def write(self, cases):
        self.manifest.write_text(json.dumps({"schema_version": 1, "cases": cases}), encoding="utf-8")

    def test_unverified_and_pass_through_samples_cannot_be_scored(self):
        for field, value in (("truth_verified", "yes"), ("synthetic", None), ("request", {"type": 1021})):
            case = dict(self.case, **{field: value})
            self.write([case])
            with self.subTest(field=field), self.assertRaises(ValueError):
                regression.validate_manifest(self.manifest)

    def test_corpus_rejects_escape_duplicate_ids_and_excess_bytes(self):
        bad = copy.deepcopy(self.case)
        bad["files"]["image"] = "../outside.png"
        for cases in ([bad], [self.case, self.case], [self.case] * 201):
            self.write(cases)
            with self.assertRaises(ValueError):
                regression.validate_manifest(self.manifest)
        self.write([self.case])
        with patch.object(regression, "MAX_BYTES", self.manifest.stat().st_size + 1):
            with self.assertRaises(ValueError):
                regression.validate_manifest(self.manifest)

    def test_coordinates_use_tolerance_without_accepting_booleans(self):
        self.assertTrue(regression.matches([{"x": 100, "y": 42}], [{"x": 102, "y": 40}], 2))
        self.assertFalse(regression.matches([{"x": 100}], [{"x": 103}], 2))
        self.assertFalse(regression.matches(True, 1))
        self.assertFalse(regression.matches(1, True))
        self.assertFalse(regression.matches(float("nan"), 1))
        case = copy.deepcopy(self.case)
        case["expected"][0]["tolerance"] = -1
        self.write([case])
        with self.assertRaises(ValueError):
            regression.validate_manifest(self.manifest)

    def test_failed_answer_is_retained_in_per_vendor_report(self):
        other = dict(self.case, id="two", vendor="vendor-b", synthetic=False)
        self.write([self.case, other])
        output = self.root / "report.json"
        replies = [(200, {"code": 0, "data": {"text": "1234"}}),
                   (200, {"code": 0, "data": {"text": "124"}})]
        with patch.object(regression.sys, "argv", ["regression.py", str(self.manifest), "--report", str(output)]), \
                patch.object(regression, "request", side_effect=replies) as request, \
                patch.object(regression.time, "sleep"), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(regression.main(), 1)
        report = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(report["passed"], 1)
        self.assertEqual(report["groups"]["1002/vendor-b/real"]["rate"], 0)
        self.assertEqual(report["outcomes"][1]["actual"]["data.text"], "124")
        self.assertEqual(request.call_args_list[0].args[2]["image"], "Zml4dHVyZQ==")

    def test_validate_only_never_calls_service(self):
        self.write([self.case])
        with patch.object(regression.sys, "argv", ["regression.py", str(self.manifest), "--validate-only"]), \
                patch.object(regression, "request") as request, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(regression.main(), 0)
            request.assert_not_called()
