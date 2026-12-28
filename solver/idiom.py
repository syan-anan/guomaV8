"""Infer four-character ordering from OCR, a general lexicon and glyph evidence."""
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from solver.runtime import remaining_time


@lru_cache(maxsize=1)
def _lexicon():
    path = Path(__file__).resolve().parents[1] / 'vendor/idioms/words.txt'
    return tuple(word for word in path.read_text(encoding='utf-8').splitlines()
                 if len(word) == 4 and all('\u4e00' <= c <= '\u9fff' for c in word))


@lru_cache(maxsize=1)
def _frequencies():
    path = Path(__file__).resolve().parents[1] / 'vendor/idioms/frequency.json'
    return json.loads(path.read_text(encoding='utf-8'))


def _choose(ranked, frequencies):
    best = ranked[0]
    margin = best[0] - ranked[1][0] if len(ranked) > 1 else best[0]
    if margin >= .10:
        return best, margin, False
    tied = [row for row in ranked if best[0] - row[0] < .10]
    if any(Counter(row[1]) != Counter(best[1]) for row in tied):
        return best, margin, False
    tied.sort(key=lambda row: frequencies.get(row[1], 0), reverse=True)
    first = frequencies.get(tied[0][1], 0)
    second = frequencies.get(tied[1][1], 0) if len(tied) > 1 else 0
    if first >= 10 and first >= 5 * max(1, second):
        return tied[0], margin, True
    return best, margin, False


def _candidates(words, readings):
    strong = Counter(text for text, confidence, *_ in readings
                     if len(text) == 1 and '\u4e00' <= text <= '\u9fff' and confidence >= .4)
    if len(strong) < 2:
        return []
    required = min(3, sum(strong.values()))
    return [word for word in words if sum((Counter(word) & strong).values()) >= required]


def _rank(words, readings, char_scores):
    ranked = []
    for word in words:
        visual = np.array([char_scores[ch] for ch in word])
        scores = visual.copy()
        for i, ch in enumerate(word):
            for j, reading in enumerate(readings):
                if reading and reading[0] == ch:
                    scores[i, j] += .7 * reading[1]
        rows, columns = linear_sum_assignment(-scores)
        ranked.append((float(scores[rows, columns].sum()), word, columns.tolist(),
                       visual[rows, columns].tolist()))
    return sorted(ranked, reverse=True)


def _plain_regions(rgb):
    background = np.median(rgb.reshape(-1, 3), axis=0)
    foreground = np.linalg.norm(rgb.astype(float) - background, axis=2) > 35
    if foreground.mean() > .18:
        return None
    mask = cv2.dilate(foreground.astype(np.uint8), np.ones((7, 7), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    boxes = []
    for i in range(1, n):
        ys, xs = np.nonzero(foreground & (labels == i))
        if len(xs) < 30:
            continue
        x1, x2, y1, y2 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
        if 12 <= x2 - x1 <= 80 and 3 <= y2 - y1 <= 80:
            boxes.append(dict(x1=x1, y1=y1, x2=x2, y2=y2, cx=(x1 + x2) // 2,
                              cy=(y1 + y2) // 2, score=1.))
    return boxes if len(boxes) == 4 else None


def solve_idiom(source):
    from solver.engines import _text_select_v8 as glyph
    from solver.preprocess import load
    pipe = glyph.get_pipe()
    rgb = load(source, 'rgb')
    dets = _plain_regions(rgb)
    if dets is None:
        dets = glyph._dedupe_dets(glyph.detect(source, conf=.15, cls=0))
        dets = [d for d in dets if d['score'] >= .45]
    if len(dets) < 4:
        dets = glyph._supplement_tiles(source, rgb, dets, 4, limit_extra=0)
        dets = [d for d in dets if d['score'] >= .45]
    if not 4 <= len(dets) <= 8:
        return {'points': [], 'error': 'idiom requires four distinct character regions'}
    crops = [glyph._crop(rgb, (d['x1'], d['y1'], d['x2'], d['y2']), pad=3) for d in dets]
    readings = []
    for crop in crops:
        remaining_time()
        readings.append(glyph.read_glyph(cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)) or ('', 0., 0))
    candidates = _candidates(_lexicon(), readings)
    if not candidates or len(candidates) > 96:
        return {'points': [], 'error': 'insufficient OCR evidence for an unambiguous idiom',
                'candidates': len(candidates)}
    targets = glyph._embed(pipe, crops)
    scores = {}
    for ch in sorted(set(''.join(candidates))):
        remaining_time()
        embeddings = glyph._embed(pipe, glyph._rotations_multi(ch, angles=(-20, 0, 20), fonts=(2, 3, 4)))
        scores[ch] = (embeddings @ targets.T).max(axis=0)
    ranked = _rank(candidates, readings, scores)
    selected, margin, prior = _choose(ranked, _frequencies())
    score, word, assignment, visual = selected
    if min(visual) < .30 or float(np.mean(visual)) < .48 or (margin < .10 and not prior):
        return {'points': [], 'error': 'idiom glyph evidence is ambiguous',
                'candidates': len(ranked), 'margin': round(margin, 4)}
    points = [{'x': dets[j]['cx'], 'y': dets[j]['cy'], 'text': word[i],
               'score': round(visual[i], 4)} for i, j in enumerate(assignment)]
    for character in set(word):
        slots = [i for i, point in enumerate(points) if point['text'] == character]
        ordered = sorted((points[i] for i in slots), key=lambda point: (point['x'], point['y']))
        for i, point in zip(slots, ordered):
            points[i] = point
    return {'points': points, 'count': 4, 'phrase': word, 'engine': 'idiom_lexicon_glyph',
            'candidates': len(ranked), 'assignment_margin': round(margin, 4), 'frequency_prior': prior}
