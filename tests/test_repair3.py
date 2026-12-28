import unittest
from unittest.mock import patch

import cv2
import numpy as np


class CleanSegmentationTests(unittest.TestCase):
    def test_thin_bridge_between_two_glyphs_can_be_split(self):
        from solver.clean_ocr import _split_boxes
        clean = np.full((50, 110), 255, np.uint8)
        boxes = [(5, 8, 12, 24), (24, 8, 12, 24), (43, 8, 12, 24), (62, 8, 28, 24)]
        for x, y, w, h in boxes[:3]:
            cv2.rectangle(clean, (x, y), (x + w - 1, y + h - 1), 0, -1)
        cv2.rectangle(clean, (62, 15), (73, 31), 0, -1)
        cv2.rectangle(clean, (77, 8), (89, 31), 0, -1)
        cv2.line(clean, (73, 31), (77, 31), 0)
        split = _split_boxes(clean, boxes, 5)
        self.assertEqual(len(split), 5)
        self.assertLess(split[-2][3], split[-1][3])

    def test_solid_wide_stroke_is_not_split_for_ocr_length(self):
        from solver.clean_ocr import _split_boxes
        clean = np.full((50, 100), 255, np.uint8)
        clean[8:32, 5:17] = clean[8:32, 24:36] = clean[8:32, 43:71] = 0
        self.assertIsNone(_split_boxes(clean, [(5, 8, 12, 24), (24, 8, 12, 24), (43, 8, 28, 24)], 4))

    def test_detached_dot_distinguishes_lower_j_from_upper_j(self):
        from solver.clean_ocr import _dot_case
        clean = np.full((50, 70), 255, np.uint8)
        clean[16:40, 10:14] = 0
        clean[8:12, 10:14] = 0
        clean[8:40, 35:39] = 0
        self.assertEqual(_dot_case('JJ', clean, [(10, 8, 4, 32), (35, 8, 4, 32)]), 'jJ')

    def test_raw_lower_l_and_reflow_upper_l_do_not_split_content_votes(self):
        from solver.clean_ocr import refine_clean_line
        clean = np.full((65, 170), 255, np.uint8)
        boxes = [(11, 23, 23, 27), (43, 24, 13, 27), (79, 23, 18, 29),
                 (113, 23, 16, 27), (145, 32, 15, 19)]
        for x, y, w, h in boxes:
            clean[y:y + h, x:x + w] = 0
        reads = iter([('hJkls', .947), ('hjkls', .999), ('HJkLs', .956), ('HJkLs', .958)])
        with patch('solver.clean_ocr._line', return_value=(clean, clean, boxes)), \
                patch('solver.clean_ocr._shape_read_decisions',
                      side_effect=lambda text, *args, **kwargs: (text, set())), \
                patch('solver.clean_ocr._glyph_read',
                      side_effect=lambda text, *args, **kwargs: text):
            result = refine_clean_line(b'image', 1003, {'text': 'HJJkLs'}, lambda *args: next(reads))
        self.assertEqual(result['text'], 'HJkLs')

    def test_missing_spaced_character_uses_agreeing_original_reads(self):
        from solver.clean_ocr import refine_clean_line
        image = np.full((60, 160), 255, np.uint8)
        boxes = [(10 + i * 28, 10, 12, 24) for i in range(5)]
        for x, y, w, h in boxes:
            image[y:y + h, x:x + w] = 0
        reads = iter([('ABCDE', .95), ('ABCDE', .96), ('ABCD', .99), ('ABCD', .99)])
        with patch('solver.clean_ocr._line', return_value=(image, image, boxes)), \
                patch('solver.clean_ocr._shape_read_decisions',
                      side_effect=lambda text, *args, **kwargs: (text, set())), \
                patch('solver.clean_ocr._glyph_read',
                      side_effect=lambda text, *args, **kwargs: text):
            result = refine_clean_line(b'image', 1003, {'text': 'WRONG'}, lambda *args: next(reads))
        self.assertEqual(result['text'], 'ABCDE')

    def test_indistinguishable_glyph_templates_preserve_original_character(self):
        from solver.clean_ocr import _shape_read
        clean = np.full((50, 30), 255, np.uint8)
        clean[10:30, 12:14] = 0
        template = np.ones((20, 2), np.uint8)
        with patch('solver.clean_ocr.Path.is_file', return_value=True), \
                patch('solver.clean_ocr._shape_template', return_value=template):
            self.assertEqual(_shape_read('l', clean, [(12, 10, 2, 20)]), 'l')

    def test_letter_only_route_never_introduces_a_digit_from_template_match(self):
        from solver.clean_ocr import _shape_read
        clean = np.full((50, 30), 255, np.uint8)
        clean[10:30, 12:14] = 0
        seen = []
        def render(path, character, size=64):
            seen.append(character)
            return np.ones((20, 2), np.uint8)
        with patch('solver.clean_ocr.Path.is_file', return_value=True), \
                patch('solver.clean_ocr._shape_template', side_effect=render):
            _shape_read('I', clean, [(12, 10, 2, 20)], allow_digits=False)
        self.assertNotIn('1', seen)

    def test_clear_cap_or_x_height_overrides_shape_case_locks(self):
        from solver.clean_ocr import _case_from_height
        boxes = [(0, 10, 10, 24), (15, 10, 10, 14), (30, 20, 10, 13)]
        self.assertEqual(_case_from_height('nnn', boxes, locked={0, 1, 2}), 'Nnn')
        self.assertEqual(_case_from_height('ooo', [(0, 10, 10, 24), (15, 20, 10, 13),
                                                   (30, 20, 10, 13)], locked={0, 1, 2}), 'Ooo')


class OverlapRegionTests(unittest.TestCase):
    def test_color_regions_rejoin_white_crossings_without_gray_texture(self):
        from solver.engines._text_overlap import _color_regions
        image = np.full((140, 240, 3), 135, np.uint8)
        for x in (25, 110, 190):
            cv2.rectangle(image, (x, 45), (x + 22, 78), (30, 20, 80), -1)
            cv2.line(image, (x, 57), (x + 22, 64), (255, 255, 255), 4)
        regions = _color_regions(image)
        self.assertEqual(len(regions), 3)
        self.assertEqual([r['cx'] for r in regions], [36, 121, 201])

    def test_gray_and_small_colored_noise_are_not_regions(self):
        from solver.engines._text_overlap import _color_regions
        image = np.full((140, 240, 3), 130, np.uint8)
        image[20:23, 30:33] = (0, 0, 90)
        self.assertEqual(_color_regions(image), [])

    def test_overlap_point_projects_off_gray_edge_onto_actual_visible_ink(self):
        from solver.engines._text_overlap import _match
        crop = np.full((24, 24, 3), 130, np.uint8)
        crop[9, 10] = (10, 20, 80)
        layer = np.zeros((24, 24), np.float32)
        layer[8:17, 8:17] = 1
        result = _match([np.ones((9, 9), np.float32)], crop,
                        [(layer, np.zeros_like(layer), layer)], np.zeros_like(layer), (12, 12))
        self.assertIsNotNone(result)
        self.assertEqual(result[1:], (10, 9))

    def test_vlm_two_vote_tiebreak_requires_a_true_majority(self):
        from solver.engines._vlm_grid import _vote_has
        self.assertTrue(_vote_has([1]))
        self.assertTrue(_vote_has([1, 0, 1]))
        self.assertFalse(_vote_has([1, 0, 0]))

    def test_dark_gray_glyph_can_provide_a_missing_region(self):
        from solver.engines._text_overlap import _color_regions
        image = np.full((100, 140, 3), 140, np.uint8)
        image[25:55, 45:65] = 20
        self.assertEqual(len(_color_regions(image)), 1)

    def test_exact_component_count_reading_beats_a_shorter_consensus(self):
        from solver.clean_ocr import refine_clean_line
        image = np.full((60, 170), 255, np.uint8)
        boxes = [(10, 16, 12, 20), (26, 16, 12, 20), (42, 16, 12, 20), (58, 17, 2, 18)]
        for x, y, w, h in boxes:
            image[y:y + h, x:x + w] = 0
        reads = iter([('abc', .95), ('abc', .95), ('abc', .95), ('abc', .95),
                      ('abcd', .92), ('abcd', .92)])
        with patch('solver.clean_ocr._line', return_value=(image, image, boxes)), \
                patch('solver.clean_ocr._shape_read_decisions',
                      side_effect=lambda text, *args, **kwargs: (text, set())), \
                patch('solver.clean_ocr._glyph_read',
                      side_effect=lambda text, *args, **kwargs: text):
            result = refine_clean_line(b'image', 1003, {'text': 'WRONG'}, lambda *args: next(reads))
        self.assertEqual(result['text'].casefold(), 'abcd')


if __name__ == '__main__':
    unittest.main()
