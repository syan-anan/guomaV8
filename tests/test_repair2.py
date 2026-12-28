import unittest
from unittest.mock import patch

import cv2
import numpy as np


class CleanOCRTests(unittest.TestCase):
    def test_small_caps_without_height_reference_are_not_uppercased(self):
        from solver.clean_ocr import _case_from_height
        boxes = [(i * 15, 10, 10, 15) for i in range(5)]
        self.assertEqual(_case_from_height('cosvx', boxes), 'cosvx')

    def test_lowercase_dots_and_descenders_keep_their_baseline(self):
        from solver.clean_ocr import _case_from_height, _line
        image = np.full((70, 160, 3), 255, np.uint8)
        cv2.rectangle(image, (12, 26), (16, 47), (0, 0, 0), -1)
        cv2.rectangle(image, (12, 15), (16, 19), (0, 0, 0), -1)
        for x in (45, 75, 105):
            cv2.rectangle(image, (x, 15), (x + 12, 47), (0, 0, 0), -1)
        line = _line(cv2.imencode('.png', image)[1].tobytes())
        self.assertIsNotNone(line)
        self.assertEqual(len(line[2]), 4)
        self.assertEqual(line[2][0][1:], (15, 5, 33))
        boxes = [(0, 10, 10, 20), (15, 10, 10, 20), (30, 16, 10, 22)]
        self.assertEqual(_case_from_height('P4G', boxes), 'P4g')

    def test_colors_and_multiple_rows_do_not_activate_plain_text_route(self):
        from solver.clean_ocr import _line
        for multiline in (False, True):
            image = np.full((80, 180, 3), 255, np.uint8)
            for x in range(10, 150, 28):
                cv2.rectangle(image, (x, 5), (x + 10, 28), (0, 0, 255) if not multiline else (0, 0, 0), -1)
                if multiline:
                    cv2.rectangle(image, (x, 48), (x + 10, 72), (0, 0, 0), -1)
            self.assertIsNone(_line(cv2.imencode('.png', image)[1].tobytes()))

    def test_tied_ocr_content_keeps_previous_answer(self):
        from solver.clean_ocr import refine_clean_line
        image = np.full((60, 160, 3), 255, np.uint8)
        for x in range(10, 140, 28):
            cv2.rectangle(image, (x, 10), (x + 10, 40), (0, 0, 0), -1)
        raw = cv2.imencode('.png', image)[1].tobytes()
        previous = {'text': 'OLD', 'code': 0}
        readings = iter([('AbCdE', .99), ('AbXyE', .99)] * 2)
        self.assertIs(refine_clean_line(raw, 1003, previous, lambda *args: next(readings)), previous)


class IdiomTests(unittest.TestCase):
    def test_same_letters_require_a_strong_prior_to_resolve_order(self):
        from solver.idiom import _choose
        ranked = [(3., '甲乙丙丁', [0, 1, 2, 3], [.8] * 4),
                  (3., '丁丙乙甲', [3, 2, 1, 0], [.8] * 4)]
        chosen, _, prior = _choose(ranked, {'甲乙丙丁': 10, '丁丙乙甲': 9})
        self.assertFalse(prior)
        chosen, _, prior = _choose(ranked, {'甲乙丙丁': 1, '丁丙乙甲': 20})
        self.assertTrue(prior)
        self.assertEqual(chosen[1], '丁丙乙甲')

    def test_frequency_cannot_override_different_visible_characters(self):
        from solver.idiom import _choose
        ranked = [(3., '甲乙丙丁', [0, 1, 2, 3], [.8] * 4),
                  (2.99, '戊己庚辛', [0, 1, 2, 3], [.8] * 4)]
        chosen, _, prior = _choose(ranked, {'戊己庚辛': 10000})
        self.assertFalse(prior)
        self.assertEqual(chosen[1], '甲乙丙丁')

    def test_no_phrase_does_not_fall_back_to_spatial_point_order(self):
        from solver.registry import _word_order
        failure = {'points': [], 'error': 'ambiguous idiom'}
        with patch('solver.registry._wo', return_value=failure), patch('solver.registry._v8_text') as visual:
            self.assertIs(_word_order(b'image'), failure)
        visual.assert_not_called()


class GeometryTests(unittest.TestCase):
    def test_overlap_small_regions_are_rejected_without_kmeans(self):
        from solver.engines._text_overlap import _layers
        with patch('solver.engines._text_overlap.cv2.kmeans') as cluster:
            layers, occluded = _layers(np.zeros((3, 2, 3), np.uint8))
        cluster.assert_not_called()
        self.assertEqual(layers, [])
        self.assertEqual(occluded.shape, (3, 2))

    def test_overlap_failure_falls_back_but_deadline_propagates(self):
        from solver.registry import _yidun_word
        with patch('solver.engines._text_overlap.solve_overlap', side_effect=cv2.error('invalid crop')), \
                patch('solver.registry._click_word', return_value={'points': []}) as fallback:
            self.assertEqual(_yidun_word(b'image', ['甲', '乙']), {'points': []})
        fallback.assert_called_once()
        with patch('solver.engines._text_overlap.solve_overlap', side_effect=TimeoutError('deadline')), \
                patch('solver.registry._click_word') as fallback:
            with self.assertRaises(TimeoutError):
                _yidun_word(b'image', ['甲', '乙'])
        fallback.assert_not_called()

    def test_tube_envelope_follows_independent_u_curves(self):
        from scipy.spatial.distance import cdist
        from solver.engines._1025_track import _glow_envelope_path
        for width in (24, 32, 40):
            theta = np.linspace(0, np.pi, 160)
            truth = np.concatenate((np.c_[np.linspace(160, 270, 70), np.full(70, 80)],
                                    np.c_[270 + 110 * np.sin(theta), 150 - 70 * np.cos(theta)],
                                    np.c_[np.linspace(270, 100, 90), np.full(90, 220)]))
            mask = np.zeros((300, 450), np.uint8)
            cv2.polylines(mask, [np.rint(truth).astype(np.int32)], False, 255, width)
            path = _glow_envelope_path(mask, truth[0], truth[-1])
            self.assertIsNotNone(path)
            distances = cdist(path, truth)
            self.assertLess(max(distances.min(0).max(), distances.min(1).max()), width * .5)

    def test_straight_or_blank_mask_is_not_a_u_tube(self):
        from solver.engines._1025_track import _glow_envelope_path
        mask = np.zeros((120, 240), np.uint8)
        self.assertIsNone(_glow_envelope_path(mask, (20, 60), (220, 60)))
        cv2.line(mask, (20, 60), (220, 60), 255, 24)
        self.assertIsNone(_glow_envelope_path(mask, (20, 60), (220, 60)))

    def test_icon_assignment_keeps_reference_order_and_unique_centers(self):
        from solver.engines import _icon_color_shape as icons
        first = [(.85, 120., 40.), (.8, 30., 40.)]
        second = [(.9, 30., 40.), (.5, 120., 40.)]
        with patch.object(icons, '_reference', return_value=np.ones((10, 10), np.uint8)), \
                patch.object(icons, 'load', return_value=np.zeros((100, 180, 3), np.uint8)), \
                patch.object(icons, '_layers', return_value=[]), \
                patch.object(icons, '_peaks', side_effect=[first, second]):
            result = icons.solve_color_shape(b'image', [b'reference-a', b'reference-b'])
        self.assertEqual([(p['x'], p['y']) for p in result['points']], [(120, 40), (30, 40)])
        self.assertGreater(result['assignment_margin'], .12)

    def test_ambiguous_icon_assignment_is_rejected(self):
        from solver.engines import _icon_color_shape as icons
        peaks = [(.8, 30., 40.), (.8, 120., 40.)]
        with patch.object(icons, '_reference', return_value=np.ones((10, 10), np.uint8)), \
                patch.object(icons, 'load', return_value=np.zeros((100, 180, 3), np.uint8)), \
                patch.object(icons, '_layers', return_value=[]), \
                patch.object(icons, '_peaks', return_value=peaks):
            self.assertIsNone(icons.solve_color_shape(b'image', [b'a', b'b']))


if __name__ == '__main__':
    unittest.main()
