"""Match monochrome reference outlines to complete colored components."""
import math

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from solver.preprocess import load
from solver.runtime import remaining_time


def _reference(source):
    image = load(source, 'unchanged')
    if image.ndim == 3:
        if image.shape[2] == 4 and (image[:, :, 3] < 250).mean() > .05:
            return None
        image = image[:, :, :3]
        if np.quantile(image.max(2).astype(float) - image.min(2), .95) > 20:
            return None
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if (image > 230).mean() < .30:
        return None
    mask = (image < 100).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 8 or x == 0 or y == 0 or x + w == mask.shape[1] or y + h == mask.shape[0]:
            mask[labels == i] = 0
    if mask.sum() < 40:
        return None
    x, y, w, h = cv2.boundingRect(mask)
    return mask[y:y + h, x:x + w]


def _layers(image):
    hsv = cv2.cvtColor(cv2.GaussianBlur(image, (0, 0), 1.2), cv2.COLOR_BGR2HSV)
    layers = []
    for hue in range(0, 180, 10):
        diff = np.abs(hsv[:, :, 0].astype(float) - hue)
        diff = np.minimum(diff, 180 - diff)
        mask = ((diff < 12) & (hsv[:, :, 1] > 55) & (hsv[:, :, 2] > 65)).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        stats = cv2.connectedComponentsWithStats(mask, 8)[2][1:]
        components = [(x + w / 2, y + h / 2, max(w, h)) for x, y, w, h, area in stats
                      if 18 <= w <= 80 and 18 <= h <= 80 and 100 < area < 3000]
        if components:
            layers.append((mask.astype(np.float32), components))
    return layers


def _peaks(reference, layers, shape):
    side = math.ceil(math.hypot(*reference.shape))
    canvas = np.zeros((side, side), np.uint8)
    y, x = (side - reference.shape[0]) // 2, (side - reference.shape[1]) // 2
    canvas[y:y + reference.shape[0], x:x + reference.shape[1]] = reference
    peaks = []
    for angle in range(-60, 61, 15):
        remaining_time()
        rotated = cv2.warpAffine(canvas, cv2.getRotationMatrix2D((side / 2, side / 2), angle, 1), (side, side))
        x, y, w, h = cv2.boundingRect(rotated)
        rotated = rotated[y:y + h, x:x + w]
        for size in range(28, 65, 6):
            width, height = max(8, round(w * size / max(w, h))), max(8, round(h * size / max(w, h)))
            if width > shape[1] or height > shape[0]:
                continue
            template = cv2.resize(rotated, (width, height)).astype(np.float32)
            template = cv2.GaussianBlur(template, (3, 3), .7)
            for layer, components in layers:
                corr = cv2.matchTemplate(layer, template, cv2.TM_CCOEFF_NORMED)
                yy, xx = np.mgrid[:corr.shape[0], :corr.shape[1]]
                valid = np.zeros(corr.shape, bool)
                for cx, cy, extent in components:
                    if size >= .65 * extent:
                        valid |= (xx + width / 2 - cx) ** 2 + (yy + height / 2 - cy) ** 2 < (.2 * extent) ** 2
                corr[~valid | ~np.isfinite(corr)] = -1
                _, score, _, pos = cv2.minMaxLoc(corr)
                if score >= .25:
                    peaks.append((float(score), pos[0] + width / 2, pos[1] + height / 2))
    selected = []
    for peak in sorted(peaks, reverse=True):
        if all(math.hypot(peak[1] - p[1], peak[2] - p[2]) > 20 for p in selected):
            selected.append(peak)
        if len(selected) == 8:
            break
    return selected


def solve_color_shape(source, icons):
    if not icons or not 2 <= len(icons) <= 4:
        return None
    try:
        references = [_reference(icon) for icon in icons]
    except (TypeError, ValueError):
        return None
    if any(ref is None for ref in references):
        return None
    image = load(source)
    layers = _layers(image)
    groups = [_peaks(ref, layers, image.shape) for ref in references]
    if any(not group for group in groups):
        return None
    centers = []
    for score, x, y in sorted((p for group in groups for p in group), reverse=True):
        if all(math.hypot(x - cx, y - cy) > 20 for cx, cy in centers):
            centers.append((x, y))
    if len(centers) < len(groups):
        return None
    scores = np.full((len(groups), len(centers)), -1.)
    positions = {}
    for i, group in enumerate(groups):
        for score, x, y in group:
            j = min(range(len(centers)), key=lambda j: math.hypot(x - centers[j][0], y - centers[j][1]))
            if score > scores[i, j]:
                scores[i, j] = score
                positions[i, j] = (x, y)
    rows, cols = linear_sum_assignment(-scores)
    selected = scores[rows, cols]
    total, second = float(selected.sum()), -1e9
    for i, j in zip(rows, cols):
        altered = scores.copy()
        altered[i, j] = -1e6
        rr, cc = linear_sum_assignment(-altered)
        second = max(second, float(altered[rr, cc].sum()))
    margin = total - second
    if min(selected) < .30 or total / len(groups) < .48 or margin < .12:
        return None
    points = [{'x': round(positions[i, j][0]), 'y': round(positions[i, j][1]),
               'index': int(i), 'score': round(float(scores[i, j]), 4)} for i, j in zip(rows, cols)]
    return {'code': 0, 'points': points, 'count': len(points), 'total': len(icons),
            'engine': 'icon_color_shape', 'scores': [round(float(s), 4) for s in selected],
            'assignment_margin': round(float(margin), 4)}
