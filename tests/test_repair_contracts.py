import base64
import importlib
import io
import json
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


class InputTests(unittest.TestCase):
    def test_encoded_formats_preserve_original_bytes(self):
        from solver.preprocess import image_bytes
        path = ROOT / 'tests/fixtures/synthetic_ocr/ocr_01.png'
        raw = path.read_bytes()
        encoded = base64.b64encode(raw).decode('ascii')
        for source in (path, str(path), raw, bytearray(raw), encoded, 'data:image/png;base64,' + encoded):
            with self.subTest(source=type(source).__name__):
                self.assertEqual(image_bytes(source), raw)

    def test_invalid_base64_has_decode_error(self):
        from solver.preprocess import image_bytes
        for source in ('not an image!', 'data:image/png;base64,@@@@', ''):
            with self.subTest(source=source), self.assertRaisesRegex(ValueError, 'decode'):
                image_bytes(source)

    def test_alpha_compositing_matches_all_color_modes(self):
        import cv2
        import numpy as np
        from solver.preprocess import load
        rgba = np.zeros((2, 2, 4), np.uint8)
        rgba[0, 0] = (0, 0, 255, 255)
        encoded = cv2.imencode('.png', rgba)[1].tobytes()
        rgb, bgr, gray = load(encoded, 'rgb'), load(encoded, 'bgr'), load(encoded, 'gray')
        self.assertEqual(rgb[1, 1].tolist(), [255, 255, 255])
        self.assertTrue(np.array_equal(rgb, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        self.assertTrue(np.array_equal(gray, cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)))


class ResultTests(unittest.TestCase):
    def test_empty_partial_duplicate_and_nonfinite_points_fail(self):
        from solver.contracts import result_problem
        for points in ([], [{'x': 1, 'y': 2}], [{'x': 1, 'y': 2}] * 3,
                       [{'x': 1, 'y': float('nan')}]):
            with self.subTest(points=points):
                self.assertTrue(result_problem(1006, {'points': points}, {'icons': [1, 2, 3]}))

    def test_false_count_is_rejected(self):
        from solver.contracts import result_problem
        self.assertTrue(result_problem(1023, {'points': [{'x': 1, 'y': 2}], 'count': 3}, {}))

    def test_pass_through_is_explicit_and_type_specific(self):
        from solver.contracts import result_problem
        data = {'pass_through': True, 'points': [], 'count': 0}
        self.assertIsNone(result_problem(1021, data, {}))
        self.assertTrue(result_problem(1023, data, {}))
        self.assertTrue(result_problem(1021, dict(data, pass_through=False), {}))

    def test_confirmed_semantic_empty_selection_is_valid(self):
        from solver.contracts import result_problem
        data = {'points': [], 'count': 0, 'cells': [{'has': False}] * 9, 'hits': [], 'engine': 'vlm_grid'}
        self.assertIsNone(result_problem(1018, data, {'target': 'bus'}))
        self.assertTrue(result_problem(1018, dict(data, cells=[]), {'target': 'bus'}))

    def test_numeric_zero_is_valid_but_missing_answer_is_not(self):
        from solver.contracts import result_problem
        self.assertIsNone(result_problem(1004, {'distance': 0}, {}))
        self.assertIsNone(result_problem(1009, {'angle': 0}, {}))
        self.assertIsNone(result_problem(1027, {'text': '0'}, {}))
        self.assertTrue(result_problem(1004, {'confidence': 1}, {}))
        self.assertTrue(result_problem(1001, {'text': ''}, {}))


class CaseTests(unittest.TestCase):
    def test_letter_cleaning_and_vote_keep_case(self):
        ocr = importlib.import_module('solver.ocr')
        with patch.object(ocr, '_KEEP_CASE', True):
            self.assertEqual(ocr._clean_seq_keep('aBcDe', 1003), 'aBcDe')
            self.assertEqual(ocr._post_fix('aBcDe', 1003), 'aBcDe')
            self.assertEqual(ocr._char_vote(['aBcDe', 'aBcDe', 'abcde'], type_code=1003)[0], 'aBcDe')
            self.assertEqual(ocr._post_fix('ABCDE', 1003), 'ABCDE')
        with patch.object(ocr, '_KEEP_CASE', False):
            self.assertEqual(ocr._post_fix(ocr._clean_seq_keep('aBcDe', 1003), 1003), 'ABCDE')

    def test_legacy_fusion_does_not_uppercase_recognized_text(self):
        ocr = importlib.import_module('solver.ocr')
        with patch.object(ocr, '_KEEP_CASE', True):
            self.assertEqual(ocr.fuse_crnn('aBcDe', 0.98, 'ABCDE', 0.5)[0], 'aBcDe')


class DispatchTests(unittest.TestCase):
    def test_icon_fallback_reports_the_engine_that_returned_points(self):
        registry = importlib.import_module('solver.registry')
        points = [{'x': index * 20 + 5, 'y': 10} for index in range(3)]
        with patch.object(registry, '_icon_cov', return_value=0.4), \
                patch('solver.engines._icon_plate.solve_icon_plate', return_value={
                    'code': -1, 'error': 'unknown template'}), \
                patch.object(registry, '_v8_tmpl', return_value=None), \
                patch.object(registry, 'solve_click_icon', return_value={'points': points}):
            result = registry._icon_auto(b'image', [b'one', b'two', b'three'])
        self.assertEqual(result['engine'], 'legacy_icon')
        self.assertEqual(result['route'], 'legacy_icon(old-icon)')
        self.assertEqual(result['fallbacks'][0]['error'], 'unknown template')

    def test_registry_normalizes_all_encoded_image_parameters(self):
        registry = importlib.import_module('solver.registry')
        raw = (ROOT / 'tests/fixtures/synthetic_ocr/ocr_01.png').read_bytes()
        encoded = base64.b64encode(raw).decode()
        seen = []
        def capture(**params):
            seen.append(params)
            return {'text': 'aBcDe'}
        with patch.dict(registry.REGISTRY, {1001: {'name': 'test', 'fn': capture}}):
            body = registry.solve(1001, img=encoded, gap='data:image/png;base64,' + encoded,
                                  prompt_img=encoded, icons=[encoded])
        self.assertEqual(body['code'], 0)
        self.assertEqual(seen, [dict(img=raw, gap=raw, prompt_img=raw, icons=[raw])])

    def test_long_slider_requires_gap_and_keeps_detected_zero(self):
        registry = importlib.import_module('solver.registry')
        self.assertEqual(registry._long_slider(b'image')['code'], -101)
        with patch.object(registry, 'detect_gap_multiscale', return_value={
                'method': 'edge', 'confidence': 1, 'distance': 0}):
            self.assertEqual(registry._long_slider(b'image', b'gap')['total_distance'], 0)

    def test_question_uses_spatial_route_and_keeps_gray_target(self):
        import cv2
        import numpy as np
        from solver import logic_v2
        registry = importlib.import_module('solver.registry')
        image = np.full((100, 150, 3), 255, np.uint8)
        cv2.rectangle(image, (20, 40), (40, 65), (100, 100, 100), -1)
        cv2.rectangle(image, (90, 40), (110, 65), (0, 0, 200), -1)
        boxes = [dict(text='4', cx=30, cy=52, conf=1), dict(text='4', cx=100, cy=52, conf=1)]
        regions = [dict(text='4', cx=30, cy=52), dict(text='4', cx=100, cy=52)]
        with patch.object(logic_v2, '_ocr_boxes', return_value=boxes), \
                patch.object(logic_v2, 'detect_text_regions', return_value=regions), \
                patch('solver.engines._1008_order.solve_order') as order:
            result = registry._sr(image, '请点击灰色数字4')
        order.assert_not_called()
        self.assertEqual([(p['x'], p['y']) for p in result['points']], [(30, 52)])


class GeometryTests(unittest.TestCase):
    def test_blank_image_has_no_curve_or_stroke(self):
        import numpy as np
        from solver.engines._1024_curve import _solve_endcaps
        from solver.engines._1015_drawing_canvas import DrawingCanvasSolver
        blank = np.full((100, 180, 3), 255, np.uint8)
        self.assertIsNone(_solve_endcaps(blank))
        self.assertNotEqual(DrawingCanvasSolver().solve(blank)['code'], 0)

    def test_obstacle_planner_keeps_clearance(self):
        import cv2
        import numpy as np
        from solver.engines._1025_track import _avoid_path
        image = np.full((70, 110, 3), 128, np.uint8)
        cv2.rectangle(image, (40, 20), (60, 40), (250, 250, 250), -1)
        path, boxes = _avoid_path(image, (10, 30), (95, 30), radius=4)
        self.assertTrue(boxes)
        self.assertIsNotNone(path)
        self.assertEqual(path[0], [10, 30])
        self.assertEqual(path[-1], [95, 30])
        for x, y in path:
            self.assertGreaterEqual((max(40 - x, 0, x - 60) ** 2 + max(20 - y, 0, y - 40) ** 2) ** 0.5, 4)

    def test_prompt_count_comes_from_pixels(self):
        from solver.engines._text_select_v8 import _split_strip
        from solver.preprocess import load
        for index, expected in enumerate((4, 2, 4, 3)):
            path = ROOT / f'tests/fixtures/capability_20261211/generated/amort_{index}_prompt.png'
            with self.subTest(image=path.name):
                self.assertEqual(len(_split_strip(load(path, 'rgb'), 0)), expected)


class EngineInputEquivalenceTests(unittest.TestCase):
    def test_real_engines_agree_for_path_bytes_and_base64(self):
        from solver.registry import solve
        from tools.evaluate_capability import judge
        cases = json.loads((ROOT / 'tests/fixtures/capability_20261211/cases.json').read_text(encoding='utf-8'))['cases']
        for case_id in ('1014_image', '1024_stroke_control', '1027_math_10'):
            case = next(row for row in cases if row['id'] == case_id)
            path = ROOT / case['image']
            raw = path.read_bytes()
            encoded = base64.b64encode(raw).decode('ascii')
            answers = []
            for source in (path, str(path), raw, bytearray(raw), memoryview(raw),
                           encoded, 'data:image/png;base64,' + encoded):
                with self.subTest(case=case_id, source=type(source).__name__):
                    result = solve(case['type'], img=source)
                    verdict = judge(case, result)
                    self.assertEqual(verdict['status'], 'passed', result)
                    answers.append(verdict['measure'])
            self.assertTrue(all(answer == answers[0] for answer in answers[1:]))


class ProtocolTests(unittest.TestCase):
    def test_disabled_chat_migrates_to_responses_and_parses_message(self):
        from solver.engines import _vlm_grid as vlm
        disabled = urllib.error.HTTPError('http://local/v1/chat/completions', 400, 'disabled', {},
            io.BytesIO(b'{"error":{"code":"chat_completions_disabled"}}'))
        reply = {'status': 'completed', 'output': [{'type': 'message', 'content': [
            {'type': 'output_text', 'text': '{"has":false}'}]}]}
        class Response(io.BytesIO):
            pass
        vlm._RESPONSES_URLS.clear()
        with patch.object(vlm._OPENER, 'open', side_effect=[disabled, Response(json.dumps(reply).encode())]) as opening:
            text = vlm._post(b'png', 'what color?', 'http://local/v1/chat/completions', 'test', retries=0)
        self.assertEqual(text, '{"has":false}')
        request = opening.call_args_list[-1].args[0]
        self.assertEqual(request.full_url, 'http://local/v1/responses')
        payload = json.loads(request.data)
        self.assertEqual(payload['input'][0]['content'][1]['type'], 'input_image')
        self.assertFalse(payload['store'])
        vlm._RESPONSES_URLS.clear()

    def test_incomplete_response_is_not_accepted(self):
        from solver.engines import _vlm_grid as vlm
        from solver.runtime import DependencyUnavailable
        with patch.object(vlm._OPENER, 'open', return_value=io.BytesIO(b'{"status":"incomplete","output":[]}')):
            with self.assertRaises(DependencyUnavailable):
                vlm._post(b'png', 'test', 'http://local/v1/responses', 'test', retries=0)


if __name__ == '__main__':
    unittest.main()
