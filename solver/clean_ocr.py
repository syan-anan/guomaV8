"""Conservative second read for isolated monochrome text on a plain background."""
from collections import Counter
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from solver.preprocess import image_bytes
from solver.runtime import remaining_time


def _line(raw):
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None or not (20 <= image.shape[0] <= 160):
        return None
    if np.quantile(image.max(2).astype(float) - image.min(2), .98) > 40:
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if (gray > 220).mean() < .75 or np.median(gray) < 240:
        return None
    ink = (gray < 128).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    ids = [i for i in range(1, n) if stats[i, 4] >= 20 and stats[i, 3] >= gray.shape[0] * .16]
    if not 3 <= len(ids) <= 10:
        return None
    ids.sort(key=lambda i: stats[i, 0])
    boxes, satellites = [], []
    for i in ids:
        x, y, w, h = (int(v) for v in stats[i, :4])
        for j in range(1, n):
            if j in ids:
                continue
            dx, dy, dw, dh, area = (int(v) for v in stats[j])
            if (area >= 2 and dh <= h * .4 and 0 < y - dy - dh < h * .6
                    and x - 1 <= dx + dw / 2 <= x + w + 1):
                satellites.append(j)
                y0 = min(y, dy)
                x0 = min(x, dx)
                w, h = max(x + w, dx + dw) - x0, y + h - y0
                x, y = x0, y0
        boxes.append((x, y, w, h))
    heights = [h for x, y, w, h in boxes]
    if min(heights) < .48 * max(heights):
        return None
    if max(y for x, y, w, h in boxes) - min(y for x, y, w, h in boxes) > max(heights) * .65:
        return None
    clean = np.full_like(gray, 255)
    keep = np.isin(labels, ids + satellites)
    if int(keep.sum()) < int(ink.sum()) * .96:
        return None
    clean[keep] = gray[keep]
    return gray, clean, boxes


def _case_from_height(text, boxes, locked=()):
    if len(text) != len(boxes):
        return text
    anchors = [h for (x, y, w, h), ch in zip(boxes, text)
               if ch.isdigit() or ch in 'ABDEFGHIJKLMNRTbdfhkl']
    lower = [h for (x, y, w, h), ch in zip(boxes, text)
             if ch in 'acemnorsuvwxz']
    if lower:
        small = float(np.median(lower))
        anchors += [h for (x, y, w, h), ch in zip(boxes, text)
                    if h > small * 1.25 and ch.lower() not in 'gjpqy']
    if not anchors:
        return text
    cap = float(np.median(anchors))
    if lower and cap < float(np.median(lower)) * .90:
        return text
    baseline = float(np.median([y + h for (x, y, w, h), ch in zip(boxes, text)
                                if ch.lower() not in 'gjpqy']))
    if not np.isfinite(baseline):
        return text
    out = []
    for index, (ch, (x, y, w, h)) in enumerate(zip(text, boxes)):
        if ch.lower() in 'acemnorsuvwxz':
            if h < .82 * cap:
                out.append(ch.lower())
            elif h > .92 * cap:
                out.append(ch.upper())
            else:
                out.append(ch)
            continue
        if index in locked:
            out.append(ch)
            continue
        if ch.lower() in 'gpqy':
            if y + h > baseline + .13 * cap and y > baseline - .85 * cap:
                ch = ch.lower()
            elif h > .92 * cap and y <= baseline - .88 * cap:
                ch = ch.upper()
        out.append(ch)
    return ''.join(out)


def _split_boxes(clean, boxes, count):
    boxes = list(boxes)
    while len(boxes) < count:
        width = float(np.median([w for x, y, w, h in boxes]))
        choices = []
        for index, (x, y, w, h) in enumerate(boxes):
            if w < width * 1.6:
                continue
            ink = (clean[y:y + h, x:x + w] < 128).astype(np.uint8)
            columns = ink.sum(0)
            for cut in range(max(2, round(w * .3)), min(w - 2, round(w * .7))):
                if max(columns[cut - 1:cut + 1]) > max(2, h * .16):
                    continue
                parts = []
                for start, stop in ((0, cut), (cut, w)):
                    xx, yy, ww, hh = cv2.boundingRect(ink[:, start:stop])
                    if ww < width * .35 or hh < h * .48:
                        break
                    parts.append((x + start + xx, y + yy, ww, hh))
                if len(parts) == 2:
                    cost = float(columns[cut - 1:cut + 1].sum()) / h + abs(cut / w - .5) * .1
                    choices.append((cost, index, parts))
        if not choices:
            return None
        _, index, parts = min(choices, key=lambda choice: choice[0])
        boxes[index:index + 1] = parts
    return boxes if len(boxes) == count else None


def _dot_case(text, clean, boxes):
    chars = list(text)
    for index, (ch, (x, y, w, h)) in enumerate(zip(text, boxes)):
        if ch not in 'IJ':
            continue
        n, labels, stats, _ = cv2.connectedComponentsWithStats(
            (clean[y:y + h, x:x + w] < 128).astype(np.uint8), 8)
        stems = [s for s in stats[1:] if s[3] > h * .5]
        dots = [s for s in stats[1:] if 2 <= s[4] and s[3] < h * .3]
        if len(stems) == 1 and any(d[1] + d[3] < stems[0][1] and
                stems[0][0] - 1 <= d[0] + d[2] / 2 <= stems[0][0] + stems[0][2] + 1 for d in dots):
            chars[index] = ch.lower()
    return ''.join(chars)


@lru_cache(maxsize=2048)
def _shape_template(path, character, size=64):
    from PIL import Image, ImageDraw, ImageFont
    canvas = Image.new('L', (120, 120), 0)
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype(path, size)
    box = draw.textbbox((0, 0), character, font=font)
    draw.text((8 - box[0], 8 - box[1]), character, font=font, fill=255)
    mask = (np.asarray(canvas) > 127).astype(np.uint8)
    x, y, w, h = cv2.boundingRect(mask)
    return mask[y:y + h, x:x + w]


def _shape_read_decisions(text, clean, boxes, allow_digits=True, zero_positions=()):
    paths = [Path('C:/Windows/Fonts') / name for name in
             ('arial.ttf', 'times.ttf', 'calibri.ttf', 'consola.ttf', 'cour.ttf',
              'tahoma.ttf', 'verdana.ttf', 'segoeui.ttf', 'georgia.ttf',
              'trebuc.ttf', 'comic.ttf', 'cambria.ttf',
              'arialbd.ttf', 'timesbd.ttf', 'calibrib.ttf', 'segoeuib.ttf',
              'verdanab.ttf', 'tahomabd.ttf', 'consolab.ttf', 'courbd.ttf',
              'georgiab.ttf', 'trebucbd.ttf',
              'constan.ttf', 'corbel.ttf', 'candara.ttf', 'palab.ttf',
              'GOTHIC.TTF', 'FRABK.TTF',
              'ariali.ttf', 'timesi.ttf', 'calibrii.ttf', 'segoeuii.ttf',
              'georgiai.ttf', 'courbi.ttf', 'trebucbi.ttf')]
    paths += [Path('/usr/share/fonts/truetype') / name for name in
              ('dejavu/DejaVuSans.ttf', 'dejavu/DejaVuSerif.ttf',
               'dejavu/DejaVuSansMono.ttf', 'liberation2/LiberationSans-Regular.ttf',
               'liberation2/LiberationSerif-Regular.ttf')]
    paths = [path for path in paths if path.is_file()]
    choices = []
    for index, ch in enumerate(text):
        if ch in 'iIlL1':
            base = 'iIlL1' if allow_digits else 'iIlL'
        elif ch == '0':
            base = 'Oo0' if allow_digits and index in zero_positions else '0'
        elif ch in 'Oo':
            base = 'Oo0' if allow_digits and index in zero_positions else 'Oo'
        else:
            base = ''.join(dict.fromkeys(ch.lower() + ch.upper()))
        choices.append(base)
    if not paths or not text:
        return text, set()
    sizes = Counter()
    anchor = paths[0]
    for ch, (x, y, w, h) in zip(text, boxes):
        template = _shape_template(str(anchor), ch)
        if template.size:
            sizes[round(64 * h / template.shape[0])] += 1
    if not sizes:
        return text, set()
    estimate = sizes.most_common(1)[0][0]
    chars, locked = list(text), set()
    for index, (candidates, (x, y, w, h)) in enumerate(zip(choices, boxes)):
        remaining_time()
        actual = clean[y:y + h, x:x + w] < 128
        best = None
        for path in paths:
            for size in range(max(12, estimate - 3), min(80, estimate + 3) + 1):
                scores = []
                for candidate in candidates:
                    template = _shape_template(str(path), candidate, size)
                    if not template.size:
                        continue
                    ratio = abs(np.log((template.shape[1] / template.shape[0]) / (w / h)))
                    height = abs(np.log(template.shape[0] / h))
                    resized = cv2.resize(template, (w, h), interpolation=cv2.INTER_NEAREST) > 0
                    score = (np.logical_and(actual, resized).sum() /
                             max(1, np.logical_or(actual, resized).sum())
                             - .2 * ratio - .3 * height)
                    scores.append((float(score), candidate))
                if len(scores) > 1 and (best is None or max(scores)[0] > best[0]):
                    best = (max(scores)[0], sorted(scores, reverse=True))
        if best is None:
            continue
        options = best[1]
        if options[0][0] >= .55 and options[0][0] - options[1][0] >= .10:
            chars[index] = options[0][1]
            locked.add(index)
        elif options[0][1] == chars[index] and options[0][0] >= .72 and options[0][0] - options[1][0] >= .04:
            locked.add(index)
    return ''.join(chars), locked


def _shape_read(text, clean, boxes, allow_digits=True, zero_positions=()):
    return _shape_read_decisions(text, clean, boxes, allow_digits, zero_positions)[0]


_FAMILY = {
    '0': '0Oo', '1': '1Il|', '2': '2Zz', '3': '3B', '4': '4A', '5': '5Ss',
    '6': '6Gb', '7': '7T', '8': '8B', '9': '9gq', 'a': 'aA4', 'b': 'bB6',
    'c': 'cCe', 'd': 'dD', 'e': 'eEc', 'f': 'fFt', 'g': 'gG9q', 'h': 'hH',
    'i': 'iIl1', 'j': 'jJ', 'k': 'kK', 'l': 'lI1i', 'm': 'mMnr', 'n': 'nNm',
    'o': 'oO0', 'p': 'pP', 'q': 'qQ9g', 'r': 'rRm', 's': 'sS5', 't': 'tTf',
    'u': 'uUv', 'v': 'vVu', 'w': 'wW', 'x': 'xX', 'y': 'yY', 'z': 'zZ2'}


def _confusable(ch, type_code):
    if int(type_code) == 1002:
        return '0123456789'
    family = set(_FAMILY.get(ch.lower(), ch.lower() + ch.upper()))
    family.add(ch)
    if int(type_code) == 1003:
        family = {c for c in family if c.isalpha()} or {ch}
    return ''.join(sorted(family))


def _glyph_read(text, clean, boxes, type_code, min_margin=.14, min_second=.10):
    if len(text) != len(boxes):
        return text
    paths = [path for path in (Path('C:/Windows/Fonts') / name for name in
             ('arial.ttf', 'times.ttf', 'calibri.ttf', 'consola.ttf', 'cour.ttf',
              'tahoma.ttf', 'verdana.ttf', 'segoeui.ttf', 'georgia.ttf', 'trebuc.ttf',
              'comic.ttf', 'cambria.ttf', 'arialbd.ttf', 'timesbd.ttf', 'calibrib.ttf',
              'segoeuib.ttf', 'verdanab.ttf', 'tahomabd.ttf', 'consolab.ttf',
              'courbd.ttf', 'georgiab.ttf', 'trebucbd.ttf', 'constan.ttf', 'corbel.ttf',
              'candara.ttf', 'palab.ttf', 'GOTHIC.TTF', 'FRABK.TTF', 'ariali.ttf',
              'timesi.ttf', 'calibrii.ttf', 'segoeuii.ttf', 'georgiai.ttf',
              'courbi.ttf', 'trebucbi.ttf')) if path.is_file()]
    if not paths:
        return text
    best = None
    for path in paths:
        remaining_time()
        sizes = Counter()
        for ch, (x, y, w, h) in zip(text, boxes):
            template = _shape_template(str(path), ch)
            if template.size:
                sizes[round(64 * h / template.shape[0])] += 1
        if not sizes:
            continue
        estimate = sizes.most_common(1)[0][0]
        for size in range(max(12, estimate - 2), min(80, estimate + 2) + 1):
            scores = []
            for ch, (x, y, w, h) in zip(text, boxes):
                template = _shape_template(str(path), ch, size)
                if not template.size:
                    break
                actual = clean[y:y + h, x:x + w] < 128
                ratio = abs(np.log((template.shape[1] / template.shape[0]) / (w / h)))
                height = abs(np.log(template.shape[0] / h))
                resized = cv2.resize(template, (w, h), interpolation=cv2.INTER_NEAREST) > 0
                scores.append(np.logical_and(actual, resized).sum() /
                              max(1, np.logical_or(actual, resized).sum())
                              - .2 * ratio - .3 * height)
            if len(scores) == len(text):
                value = float(np.mean(scores))
                if best is None or value > best[0]:
                    best = (value, path, size)
    if best is None or best[0] < .55:
        return text
    _, path, size = best
    chars = list(text)
    for index, (ch, (x, y, w, h)) in enumerate(zip(text, boxes)):
        remaining_time()
        actual = clean[y:y + h, x:x + w] < 128
        scores = []
        for candidate in _confusable(ch, type_code):
            template = _shape_template(str(path), candidate, size)
            if not template.size:
                continue
            ratio = abs(np.log((template.shape[1] / template.shape[0]) / (w / h)))
            height = abs(np.log(template.shape[0] / h))
            resized = cv2.resize(template, (w, h), interpolation=cv2.INTER_NEAREST) > 0
            value = (np.logical_and(actual, resized).sum() /
                     max(1, np.logical_or(actual, resized).sum()) - .2 * ratio - .3 * height)
            scores.append((float(value), candidate))
        scores.sort(reverse=True)
        current = next((s for s in scores if s[1] == ch), (0., ch))
        if (scores[0][0] >= .80 and scores[0][0] - current[0] >= min_margin
                and scores[0][0] - scores[1][0] >= min_second):
            chars[index] = scores[0][1]
    return ''.join(chars)


def _content_key(text):
    return text.casefold().translate(str.maketrans({'i': '|', 'l': '|', '1': '|'}))


def _merge_hypothesis(clean, boxes, type_code, classify):
    if len(boxes) < 4:
        return None
    median = float(np.median([w for x, y, w, h in boxes]))
    found = {}
    for index in range(len(boxes) - 1):
        x, y, w, h = boxes[index]
        nx, ny, nw, nh = boxes[index + 1]
        if nx - (x + w) > 1:
            continue
        merged = (min(x, nx), min(y, ny), max(x + w, nx + nw) - min(x, nx),
                  max(y + h, ny + nh) - min(y, ny))
        if merged[2] > median * 2.2:
            continue
        candidate = boxes[:index] + [merged] + boxes[index + 2:]
        gap = max(4, round(np.median([hh for xx, yy, ww, hh in candidate]) * .32))
        width = sum(ww for xx, yy, ww, hh in candidate) + gap * (len(candidate) - 1) + 8
        spaced = np.full((clean.shape[0], width), 255, np.uint8)
        offset = 4
        for xx, yy, ww, hh in candidate:
            spaced[yy:yy + hh, offset:offset + ww] = clean[yy:yy + hh, xx:xx + ww]
            offset += ww + gap
        png = cv2.imencode('.png', spaced)[1].tobytes()
        readings = []
        for name in ('default', 'beta'):
            remaining_time()
            text, confidence = classify(png, name)
            valid = text.isascii() and (text.isdigit() if int(type_code) == 1002
                                        else text.isalnum())
            if int(type_code) == 1003:
                valid = valid and text.isalpha()
            if not valid or confidence < .92 or len(text) != len(candidate):
                break
            readings.append((text, confidence))
        if len(readings) == 2 and _content_key(readings[0][0]) == _content_key(readings[1][0]):
            text, confidence = max(readings, key=lambda pair: pair[1])
            found.setdefault(_content_key(text), (text, candidate))
    if len(found) == 1:
        return next(iter(found.values()))
    return None


def _clean_image_plausible(raw):
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return False
    height = image.shape[0]
    if not (20 <= height <= 160):
        return False
    if np.quantile(image.max(2).astype(float) - image.min(2), .98) > 40:
        return False
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if (gray > 220).mean() < .55 or np.median(gray) < 200:
        return False
    ink = gray < 128
    if int(ink.sum()) < 12:
        return False
    rows = np.where(ink.any(axis=1))[0]
    if not len(rows) or rows[-1] - rows[0] + 1 > height * .8:
        return False
    active = ink.any(axis=1)
    clusters, gap = 0, 0
    max_gap = max(3, int(round(height * .12)))
    for present in active:
        if present:
            if clusters == 0 or gap > max_gap:
                clusters += 1
            gap = 0
        else:
            gap += 1
    return clusters == 1


def _clean_crnn_override(gray, type_code, previous, clean, boxes, old):
    if not isinstance(previous, dict) or "confidence" not in previous or not previous.get("engine"):
        return None
    codes = int(type_code)
    try:
        from solver.clean_crnn import read_clean_line
        candidate, confidence, minimum = read_clean_line(gray, codes)
    except Exception:
        return None
    candidate = candidate or ""
    if not candidate.isascii() or not (3 <= len(candidate) <= 10) or confidence < .85:
        return None
    if codes == 1002 and not candidate.isdigit():
        return None
    if codes == 1003 and not candidate.isalpha():
        return None
    if codes == 1001 and not candidate.isalnum():
        return None
    if candidate == old:
        return None
    text = candidate
    if codes != 1002:
        candidate_boxes = _split_boxes(clean, boxes, len(candidate))
        if candidate_boxes is None:
            if confidence < .91 or len(candidate) < 4:
                return None
        else:
            remaining_time()
            zero_positions = {i for i, ch in enumerate(candidate) if ch in "0Oo"}
            text, locked = _shape_read_decisions(candidate, clean, candidate_boxes,
                                                 allow_digits=codes != 1003,
                                                 zero_positions=zero_positions)
            text = _glyph_read(text, clean, candidate_boxes, codes)
            text = _glyph_read(text, clean, candidate_boxes, codes, min_margin=.03, min_second=0.0)
            text = _case_from_height(text, candidate_boxes, locked)
            text = _dot_case(text, clean, candidate_boxes)
    if text == old:
        return None
    return dict(previous, code=0, text=text, raw=text, confidence=round(float(confidence), 4),
                engine=str(previous.get("engine") or "ocr") + "+clean_crnn",
                clean_crnn={"conf": round(float(confidence), 4), "min": round(float(minimum), 4),
                            "components": len(boxes), "split": len(text) == len(boxes)})


def _refine_clean_line_legacy(source, type_code, previous, classify):
    try:
        raw = image_bytes(source)
    except TypeError:
        return previous
    line = _line(raw)
    if line is None or int(type_code) not in (1001, 1002, 1003):
        return previous
    gray, clean, boxes = line
    merged = _merge_hypothesis(clean, boxes, type_code, classify)
    trusted_merge = merged is not None
    merge_text = merged[0] if merged is not None else None
    if merged is not None:
        boxes = merged[1]
    reads = []
    spaced_reads = []
    variants = [gray]
    thick = None
    if int(type_code) != 1002:
        gap = max(4, round(np.median([h for x, y, w, h in boxes]) * .32))
        spaced = np.full((gray.shape[0], sum(w for x, y, w, h in boxes) + gap * (len(boxes) - 1) + 8), 255, np.uint8)
        offset = 4
        for x, y, w, h in boxes:
            spaced[y:y + h, offset:offset + w] = clean[y:y + h, x:x + w]
            offset += w + gap
        variants.append(spaced)
        if any(w <= 3 and h >= 12 for x, y, w, h in boxes):
            thick = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            variants.append(thick)
    for variant in variants:
        png = cv2.imencode('.png', variant)[1].tobytes()
        for name in ('default', 'beta'):
            remaining_time()
            text, confidence = classify(png, name)
            valid = text.isascii() and (text.isdigit() if int(type_code) == 1002 else text.isalnum())
            if int(type_code) == 1003:
                valid = valid and text.isalpha()
            if valid and confidence >= .90 and 3 <= len(text) <= 10:
                reads.append((text, confidence))
                if variant is not gray:
                    spaced_reads.append((text, confidence))
    if not reads:
        return previous
    eligible = [(t, c) for t, c in reads if int(type_code) == 1002 or
                _split_boxes(clean, boxes, len(t)) is not None]
    counts = Counter(_content_key(text) for text, conf in eligible)
    if not counts:
        return previous
    folded, votes = counts.most_common(1)[0]
    if votes < 2:
        exact_single = [t for t, c in reads if len(t) == len(boxes) and c >= .95]
        if len(exact_single) != 1:
            return previous
        folded, votes = _content_key(exact_single[0]), 1
    if any(k != folded and v >= votes for k, v in counts.items()):
        return previous
    if int(type_code) != 1002 and len(folded) != len(boxes):
        exact = Counter(_content_key(t) for t, c in eligible if len(t) == len(boxes))
        if exact:
            exact_key, exact_votes = exact.most_common(1)[0]
            rivals = sum(v for k, v in exact.items() if k != exact_key)
            if exact_votes >= 2 and exact_votes > rivals:
                folded, votes = exact_key, exact_votes
    candidates = [(t, c) for t, c in spaced_reads if _content_key(t) == folded and (t, c) in eligible]
    if not candidates:
        candidates = [(t, c) for t, c in eligible if _content_key(t) == folded]
    if not candidates:
        return previous
    text, confidence = max(candidates, key=lambda pair: pair[1])
    old = previous.get('text') or ''
    if int(type_code) == 1002:
        median_width = float(np.median([w for x, y, w, h in boxes]))
        capacity = sum(max(1, round(w / median_width)) for x, y, w, h in boxes)
        if not len(boxes) <= len(text) <= capacity + 1:
            return previous
        text = _glyph_read(text, clean, boxes, type_code)
    else:
        boxes = _split_boxes(clean, boxes, len(text))
        if boxes is None:
            return previous
        exact = Counter(t for t, c in candidates)
        agreed = [(t, c) for t, c in candidates if exact[t] >= 2]
        raw_candidates = [(t, c) for t, c in eligible if _content_key(t) == folded]
        text, confidence = max(agreed or raw_candidates, key=lambda pair: pair[1])
        if old.casefold() == text.casefold():
            text = old
            for i in range(len(text)):
                cases = {t[i] for t, c in raw_candidates}
                if len(cases) == 1 and text[i].lower() in 'abdefhklmnrt':
                    text = text[:i] + cases.pop() + text[i + 1:]
        ambiguity = {}
        for read, _ in eligible:
            for position, char in enumerate(read):
                ambiguity.setdefault(position, set()).add(char.lower())
        zero_positions = {position for position, chars in ambiguity.items()
                          if '0' in chars and 'o' in chars}
        if trusted_merge:
            text = merge_text
        else:
            text, locked = _shape_read_decisions(
                text, clean, boxes, allow_digits=int(type_code) != 1003,
                zero_positions=zero_positions)
            text = _glyph_read(text, clean, boxes, type_code)
            text = _case_from_height(text, boxes, locked)
            text = _dot_case(text, clean, boxes)
    if text == old:
        return previous
    return dict(previous, code=0, text=text, raw=text, confidence=round(float(confidence), 4),
                engine=str(previous.get('engine') or 'ocr') + '+clean_line',
                clean_line={'reads': len(reads), 'agreement': votes, 'components': len(boxes)})


def refine_clean_line(source, type_code, previous, classify):
    result = _refine_clean_line_legacy(source, type_code, previous, classify)
    if not isinstance(previous, dict) or "confidence" not in previous or not previous.get("engine"):
        return result
    try:
        raw = image_bytes(source)
        codes = int(type_code)
        if codes not in (1001, 1002, 1003):
            return result
        line = _line(raw)
        old = (result or {}).get('text') or ''
        if line is None:
            gray = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
            inverted = False
            if not _clean_image_plausible(raw):
                if gray is None:
                    return result
                inv = (255 - gray).astype(np.uint8)
                _, inv_buf = cv2.imencode('.png', inv)
                if not _clean_image_plausible(inv_buf.tobytes()):
                    return result
                gray = inv
                inverted = True
            from solver.clean_crnn import read_clean_line
            candidate, confidence, minimum = read_clean_line(gray, codes)
            valid = bool(candidate and candidate.isascii() and 3 <= len(candidate) <= 10 and confidence >= .95)
            if codes == 1002:
                valid = valid and candidate.isdigit()
            elif codes == 1003:
                valid = valid and candidate.isalpha()
            else:
                valid = valid and candidate.isalnum()
            if valid and candidate != old:
                return dict(result, code=0, text=candidate, raw=candidate,
                            confidence=round(float(confidence), 4),
                            engine=str(result.get('engine') or 'ocr') + '+clean_crnn_loose',
                            clean_crnn={'conf': round(float(confidence), 4), 'min': round(float(minimum), 4),
                                        'components': 0, 'loose': True, 'inverted': inverted})
            return result
        gray, clean, boxes = line
        override = _clean_crnn_override(gray, codes, result, clean, boxes, old)
        return override if override is not None else result
    except Exception:
        return result
