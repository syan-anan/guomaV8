"""Locate exposed strokes beneath bright overlapping text."""
import math

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment

from solver.runtime import remaining_time


def _layers(crop):
    if min(crop.shape[:2]) < 12 or crop.size < 30:
        return [], np.zeros(crop.shape[:2], np.float32)
    data = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    cv2.setRNGSeed(19)
    _, labels, _ = cv2.kmeans(data, 10, None,
        (cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 25, .5), 2, cv2.KMEANS_PP_CENTERS)
    labels = labels.reshape(crop.shape[:2])
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    occluded = ((hsv[:, :, 1] < 65) & (hsv[:, :, 2] > 205)).astype(np.float32)
    layers = []
    for index in range(10):
        mask = (labels == index).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
        if not 25 < mask.sum() < mask.size * .30:
            continue
        n, components, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        keep = np.zeros_like(mask)
        for j in range(1, n):
            if stats[j, 4] >= 4:
                keep[components == j] = 1
        if keep.sum() < 25:
            continue
        x, y, w, h = cv2.boundingRect(keep)
        if min(w, h) < 12:
            continue
        visible = keep * (1 - occluded.astype(np.uint8))
        distance = np.minimum(cv2.distanceTransform(1 - visible, cv2.DIST_L2, 3), 5) * (1 - occluded)
        layers.append((visible.astype(np.float32), distance, keep))
    return layers, occluded


def _templates(character):
    from solver.engines._text_select_v8 import _font
    for font_index in (2, 3, 4):
        canvas = Image.new('L', (80, 80), 0)
        draw = ImageDraw.Draw(canvas)
        font = _font(48, font_index)
        box = draw.textbbox((0, 0), character, font=font)
        draw.text((10 - box[0], 10 - box[1]), character, font=font, fill=255)
        mask = (np.asarray(canvas) > 100).astype(np.uint8)
        x, y, w, h = cv2.boundingRect(mask)
        if not w or not h:
            continue
        mask = mask[y:y + h, x:x + w]
        side = math.ceil(math.hypot(w, h))
        padded = np.zeros((side, side), np.uint8)
        x, y = (side - w) // 2, (side - h) // 2
        padded[y:y + h, x:x + w] = mask
        for angle in sorted(set(range(-40, 41, 10)) | {-45, 45}):
            remaining_time()
            rotated = cv2.warpAffine(padded, cv2.getRotationMatrix2D((side / 2, side / 2), angle, 1), (side, side))
            x, y, rw, rh = cv2.boundingRect(rotated)
            rotated = rotated[y:y + rh, x:x + rw]
            for size in range(25, 47, 3):
                width, height = max(8, round(rw * size / max(rw, rh))), max(8, round(rh * size / max(rw, rh)))
                yield (cv2.resize(rotated, (width, height)) > 0).astype(np.float32)


def _match(templates, crop, layers, occluded, center):
    best = None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    exposed = ((hsv[:, :, 1] > 65) | (hsv[:, :, 2] < 75)) & (hsv[:, :, 2] < 205)
    for template in templates:
        height, width = template.shape
        if width > crop.shape[1] or height > crop.shape[0]:
            continue
        visible = template.sum() - cv2.matchTemplate(occluded, template, cv2.TM_CCORR)
        yy, xx = np.mgrid[:visible.shape[0], :visible.shape[1]]
        valid = ((xx + width / 2 - center[0]) ** 2 + (yy + height / 2 - center[1]) ** 2 <= 14 ** 2)
        valid &= visible >= template.sum() * .35
        for mask, distance, _ in layers:
            intersection = cv2.matchTemplate(mask, template, cv2.TM_CCORR)
            total = cv2.matchTemplate(mask, np.ones_like(template), cv2.TM_CCORR)
            cost = cv2.matchTemplate(distance, template, cv2.TM_CCORR) / np.maximum(1, visible)
            score = intersection / np.maximum(1, total + visible - intersection) - .035 * cost
            score[~valid] = -1
            _, value, _, position = cv2.minMaxLoc(score)
            if best is None or value > best[0]:
                x, y = position
                ink = (mask[y:y + height, x:x + width] * (template > 0)).astype(np.uint8)
                if not ink.any():
                    continue
                dt = cv2.distanceTransform(ink, cv2.DIST_L2, 5)
                ay, ax = np.unravel_index(int(dt.argmax()), dt.shape)
                if not exposed[y + ay, x + ax]:
                    yy, xx = np.where(ink * exposed[y:y + height, x:x + width])
                    if not len(xx):
                        continue
                    nearest = int(np.argmin((xx - ax) ** 2 + (yy - ay) ** 2))
                    ax, ay = int(xx[nearest]), int(yy[nearest])
                best = (float(value), x + int(ax), y + int(ay))
    return best


def _color_regions(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    ink = (((hsv[:, :, 1] > 85) | (hsv[:, :, 2] < 75)) & (hsv[:, :, 2] < 190)).astype(np.uint8)
    joined = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(joined, 8)
    regions = []
    for index in range(1, n):
        x, y, w, h, _ = (int(v) for v in stats[index])
        remaining_time()
        visible = ink[y:y + h, x:x + w] * (labels[y:y + h, x:x + w] == index)
        xx, yy, ww, hh = cv2.boundingRect(visible)
        if visible.sum() < 45 or not 12 <= min(ww, hh) or max(ww, hh) > min(image.shape[:2]) * .6:
            continue
        x, y = x + xx, y + yy
        regions.append(dict(x1=x, y1=y, x2=x + ww, y2=y + hh,
                            cx=x + ww // 2, cy=y + hh // 2))
    return regions


def solve_overlap(source, words):
    from solver.engines import _text_select_v8 as glyph
    from solver.preprocess import load
    chars = [c for c in words or [] if c and not c.isspace()]
    if not 2 <= len(chars) <= 4 or any(len(c) != 1 for c in chars):
        return None
    glyph.get_pipe()
    image = load(source)
    dets = glyph._dedupe_dets(glyph.detect(source, conf=.15, cls=0))
    if len(dets) < len(chars):
        for candidate in _color_regions(image):
            if not any(math.hypot(candidate['cx'] - det['cx'], candidate['cy'] - det['cy']) < 18 for det in dets):
                dets.append(candidate)
    if not len(chars) <= len(dets) <= 8:
        return None
    regions, bright = [], 0
    reads = []
    for det in dets:
        remaining_time()
        x, y = max(0, det['x1'] - 10), max(0, det['y1'] - 10)
        crop = image[y:min(image.shape[0], det['y2'] + 10), x:min(image.shape[1], det['x2'] + 10)]
        layers, occluded = _layers(crop)
        bright += int(.03 < occluded.mean() < .4)
        regions.append((x, y, crop, layers, occluded, (det['cx'] - x, det['cy'] - y)))
    if bright < 2:
        return None
    recognizer = glyph._get_rec()
    for x, y, crop, layers, occluded, center in regions:
        recognized = {}
        for _, _, mask in layers:
            remaining_time()
            h, w = mask.shape
            interior = mask[8:h - 8, 8:w - 8].astype(np.uint8)
            xx, yy, ww, hh = cv2.boundingRect(interior)
            if min(ww, hh) < 8:
                continue
            line = 255 - interior[yy:yy + hh, xx:xx + ww] * 255
            line = cv2.copyMakeBorder(line, 6, 6, 6, 6, cv2.BORDER_CONSTANT, value=255)
            remaining_time()
            line = cv2.cvtColor(line, cv2.COLOR_GRAY2BGR)
            for angle in (-40, -20, 0, 20, 40):
                remaining_time()
                rotation = cv2.getRotationMatrix2D((line.shape[1] / 2, line.shape[0] / 2), angle, 1)
                rotated = cv2.warpAffine(line, rotation, (line.shape[1], line.shape[0]), borderValue=(255, 255, 255))
                reading = recognizer([rotated])[0][0]
                if reading and reading[0] in chars and reading[1] >= .25:
                    recognized[reading[0]] = max(reading[1], recognized.get(reading[0], 0.))
        reads.append(recognized)
    scores = np.full((len(chars), len(regions)), -1.)
    peaks = {}
    for i, char in enumerate(chars):
        templates = list(_templates(char))
        for j, (x, y, crop, layers, occluded, center) in enumerate(regions):
            remaining_time()
            peak = _match(templates, crop, layers, occluded, center)
            if peak:
                scores[i, j] = peak[0] + .4 * reads[j].get(char, 0.)
                peaks[i, j] = (x + peak[1], y + peak[2], peak[0])
    rows, columns = linear_sum_assignment(-scores)
    selected = scores[rows, columns]
    best, second = float(selected.sum()), -1e9
    for i, j in zip(rows, columns):
        altered = scores.copy()
        altered[i, j] = -1e6
        rr, cc = linear_sum_assignment(-altered)
        second = max(second, float(altered[rr, cc].sum()))
    if min(selected) < .38 or float(selected.mean()) < .45 or best - second < .04:
        return None
    points = [{'x': peaks[i, j][0], 'y': peaks[i, j][1], 'target': chars[i],
               'score': round(peaks[i, j][2], 4)} for i, j in zip(rows, columns)]
    return {'points': points, 'count': len(points), 'engine': 'text_overlap_visible',
            'assignment_margin': round(best - second, 4), 'scores': selected.round(4).tolist()}
