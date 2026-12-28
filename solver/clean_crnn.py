"""Clean-line CRNN models trained in ddddocr (2026-12-16)."""
import pathlib
from collections import Counter

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODEL_PATHS = {
    "default": ROOT / "cnn" / "crnn63_clean_20261216.onnx",
    "1002": ROOT / "cnn" / "crnn63_clean_v2_20261216.onnx",
    "aug": ROOT / "cnn" / "crnn63_clean_aug_20261216.onnx",
    "fonts2": ROOT / "cnn" / "crnn63_clean_fonts2_20261216.onnx",
    "robust": ROOT / "cnn" / "crnn63_clean_robust_20261216.onnx",
    "robust2": ROOT / "cnn" / "crnn63_clean_robust2_20261216.onnx",
    "robust3": ROOT / "cnn" / "crnn63_clean_robust3_20261216.onnx",
    "aug2": ROOT / "cnn" / "crnn63_clean_aug2_20261216.onnx",
    "mix": ROOT / "cnn" / "crnn63_clean_mix_20261216.onnx",
    "open": ROOT / "cnn" / "crnn63_clean_open_20261216.onnx",
    "open2": ROOT / "cnn" / "crnn63_clean_open2_20261216.onnx",
    "open4": ROOT / "cnn" / "crnn63_clean_open4_20261216.onnx",
    "open5": ROOT / "cnn" / "crnn63_clean_open5_20261216.onnx",
    "open6": ROOT / "cnn" / "crnn63_clean_open6_20261216.onnx",
    "open7": ROOT / "cnn" / "crnn63_clean_open7_20261216.onnx",
    "open10": ROOT / "cnn" / "crnn63_clean_open10_20261216.onnx",
    "open11": ROOT / "cnn" / "crnn63_clean_open11_20261216.onnx",
    "open12": ROOT / "cnn" / "crnn63_clean_open12_20261216.onnx",
    "open13": ROOT / "cnn" / "crnn63_clean_open13_20261216.onnx",
    "open14": ROOT / "cnn" / "crnn63_clean_open14_20261216.onnx",
    "open15": ROOT / "cnn" / "crnn63_clean_open15_20261216.onnx",
    "open16": ROOT / "cnn" / "crnn63_clean_open16_20261216.onnx",
    "open17": ROOT / "cnn" / "crnn63_clean_open17_20261216.onnx",
    "open18": ROOT / "cnn" / "crnn63_clean_open18_20261216.onnx",
    "open19": ROOT / "cnn" / "crnn63_clean_open19_20261216.onnx",
    "open20": ROOT / "cnn" / "crnn63_clean_open20_20261216.onnx",
    "open21": ROOT / "cnn" / "crnn63_clean_open21_20261216.onnx",
    "open22": ROOT / "cnn" / "crnn63_clean_open22_20261216.onnx",
    "open23": ROOT / "cnn" / "crnn63_clean_open23_20261216.onnx",
    "open24": ROOT / "cnn" / "crnn63_clean_open24_20261216.onnx",
    "open26": ROOT / "cnn" / "crnn63_clean_open26_20261216.onnx",
    "open31": ROOT / "cnn" / "crnn63_clean_open31_20261216.onnx",
    "open33": ROOT / "cnn" / "crnn63_clean_open33_20261216.onnx",
    "open34": ROOT / "cnn" / "crnn63_clean_open34_20261216.onnx",
    "open35": ROOT / "cnn" / "crnn63_clean_open35_20261216.onnx",
    "open36": ROOT / "cnn" / "crnn63_clean_open36_20261216.onnx",
    "open37": ROOT / "cnn" / "crnn63_clean_open37_20261216.onnx",
    "open38": ROOT / "cnn" / "crnn63_clean_open38_20261216.onnx",
    "open39": ROOT / "cnn" / "crnn63_clean_open39_20261216.onnx",
    "open41": ROOT / "cnn" / "crnn63_clean_open41_20261216.onnx",
    "open42": ROOT / "cnn" / "crnn63_clean_open42_20261216.onnx",
    "open43": ROOT / "cnn" / "crnn63_clean_open43_20261216.onnx",
    "open44": ROOT / "cnn" / "crnn63_clean_open44_20261216.onnx",
    "open45": ROOT / "cnn" / "crnn63_clean_open45_20261216.onnx",
    "open46": ROOT / "cnn" / "crnn63_clean_open46_20261216.onnx",
    "open8": ROOT / "cnn" / "crnn63_clean_open8_20261216.onnx",
    "open9": ROOT / "cnn" / "crnn63_clean_open9_20261216.onnx",
    "open3": ROOT / "cnn" / "crnn63_clean_open3_20261216.onnx",
    "open55": ROOT / "cnn" / "crnn66_w_open55_20261220.onnx",
    "open56": ROOT / "cnn" / "crnn66_w_open56_20261220.onnx",
    "open57": ROOT / "cnn" / "crnn66_w_open57_20261220.onnx",
    "open59": ROOT / "cnn" / "crnn66_w_open59_20261220.onnx",
    "open60": ROOT / "cnn" / "crnn66_w_open60_20261220.onnx",
    "open64": ROOT / "cnn" / "crnn66_w_open64_20261221.onnx",
    "open65": ROOT / "cnn" / "crnn66_w_open65_20261221.onnx",
    "open66": ROOT / "cnn" / "crnn66_w_open66_20261221.onnx",
    "open67": ROOT / "cnn" / "crnn66_w_open67_20261221.onnx",
    "open69": ROOT / "cnn" / "crnn66_w_open69_20261222.onnx",
    "open70": ROOT / "cnn" / "crnn66_w_open70_20261222.onnx",
    "open72": ROOT / "cnn" / "crnn66_w_open72_20261222.onnx",
    "open75": ROOT / "cnn" / "crnn66_w_open75_20261222.onnx",
    "open76": ROOT / "cnn" / "crnn66_w_open76_20261223.onnx",
    "open77": ROOT / "cnn" / "crnn66_w_open77_20261223.onnx",
    "open78": ROOT / "cnn" / "crnn66_w_open78_20261223.onnx",
    "open79": ROOT / "cnn" / "crnn66_w_open79_20261223.onnx",
    "open80": ROOT / "cnn" / "crnn66_w_open80_20261223.onnx",
    "open81": ROOT / "cnn" / "crnn66_w_open81_20261223.onnx",
    "open82": ROOT / "cnn" / "crnn66_w_open82_20261223.onnx",
    "open83": ROOT / "cnn" / "crnn66_w_open83_20261223.onnx",
    "open84": ROOT / "cnn" / "crnn66_w_open84_20261223.onnx",
    "open85": ROOT / "cnn" / "crnn66_w_open85_20261223.onnx",
    "open88": ROOT / "cnn" / "crnn66_w_open88_20261223.onnx",
    "open89": ROOT / "cnn" / "crnn66_w_open89_20261223.onnx",
    "open86": ROOT / "cnn" / "crnn66_w_open86_20261223.onnx",
    "open91": ROOT / "cnn" / "crnn66_w_open91_20261223.onnx",
    "open92": ROOT / "cnn" / "crnn66_w_open92_20261223.onnx",
    "open93": ROOT / "cnn" / "crnn66_w_open93_20261223.onnx",
    "open90": ROOT / "cnn" / "crnn66_w_open90_20261223.onnx",
    "open94": ROOT / "cnn" / "crnn66_w_open94_20261223.onnx",
    "open95": ROOT / "cnn" / "crnn66_w_open95_20261223.onnx",
    "open96": ROOT / "cnn" / "crnn66_w_open96_20261223.onnx",
    "open97": ROOT / "cnn" / "crnn66_w_open97_20261223.onnx",
    "open98": ROOT / "cnn" / "crnn66_w_open98_20261223.onnx",
    "open99": ROOT / "cnn" / "crnn66_w_open99_20261223.onnx",
    "open102": ROOT / "cnn" / "crnn66_w_open102_20261223.onnx",
    "open105": ROOT / "cnn" / "crnn66_w_open105_20261223.onnx",
    "v2": ROOT / "cnn" / "crnn63_clean_v2_20261216.onnx",
    "open103": ROOT / "cnn" / "crnn66_w_open103_20261223.onnx",
    "open104": ROOT / "cnn" / "crnn66_w_open104_20261223.onnx",
    "open101": ROOT / "cnn" / "crnn66_w_open101_20261223.onnx",
    "open106": ROOT / "cnn" / "crnn66_w_open106_20261223.onnx",
    "open107": ROOT / "cnn" / "crnn66_w_open107_20261223.onnx",
    "open108": ROOT / "cnn" / "crnn66_w_open108_20261223.onnx",
    "open110": ROOT / "cnn" / "crnn66_w_open110_20261223.onnx",
    "open112": ROOT / "cnn" / "crnn66_w_open112_20261223.onnx",
    "open111": ROOT / "cnn" / "crnn66_w_open111_20261223.onnx",
    "open115": ROOT / "cnn" / "crnn66_w_open115_20261223.onnx",
    "open117": ROOT / "cnn" / "crnn66_w_open117_20261223.onnx",
    "open118": ROOT / "cnn" / "crnn66_w_open118_20261223.onnx",
    "open114": ROOT / "cnn" / "crnn66_w_open114_20261223.onnx",
    "open113": ROOT / "cnn" / "crnn66_w_open113_20261223.onnx",
    "open87": ROOT / "cnn" / "crnn66_w_open87_20261223.onnx",
}
CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
BLANK = 62
_DIGIT_FIX = str.maketrans({"L": "4", "q": "9", "O": "0", "Q": "9", "E": "8", "g": "9"})
_ALPHA_FIX = str.maketrans({"0": "O"})
_sessions = {}


def _get_session(key):
    if key not in _sessions:
        import onnxruntime as ort
        path = MODEL_PATHS.get(key) or MODEL_PATHS["default"]
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        _sessions[key] = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    return _sessions[key]


def _infer(session, image):
    tensor = (image.astype(np.float32) / 255.0)[None, None, :, :]
    return session.run(None, {"input": tensor})[0][0]


def _infer_tta(session, image, rotations=False):
    height, width = image.shape[:2]
    logits = _infer(session, image).copy()
    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        matrix = np.float32([[1, 0, dx], [0, 1, dy]])
        warped = cv2.warpAffine(image, matrix, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        logits += _infer(session, warped)
    for scale in (0.98, 1.02):
        matrix = cv2.getRotationMatrix2D((width / 2, height / 2), 0, scale)
        warped = cv2.warpAffine(image, matrix, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        logits += _infer(session, warped)
    if rotations:
        for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2)):
            matrix = np.float32([[1, 0, dx], [0, 1, dy]])
            warped = cv2.warpAffine(image, matrix, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            logits += _infer(session, warped)
        for scale in (0.96, 1.04):
            matrix = cv2.getRotationMatrix2D((width / 2, height / 2), 0, scale)
            warped = cv2.warpAffine(image, matrix, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            logits += _infer(session, warped)
        for angle in (-1.5, 1.5):
            matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
            warped = cv2.warpAffine(image, matrix, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            logits += _infer(session, warped)
    return logits


def _infer_rot2(session, image):
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), -2.0, 1.0)
    warped = cv2.warpAffine(image, matrix, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return _infer(session, warped)


def _decode(logits, kind=None):
    if kind is not None:
        logits = logits.copy()
        if kind == "digits":
            logits[:, 10:62] = -1e30
        elif kind == "letters":
            logits[:, :10] = -1e30
    maximum = logits.max(axis=-1, keepdims=True)
    exponent = np.exp(logits - maximum)
    probabilities = exponent / exponent.sum(axis=-1, keepdims=True)
    ids = logits.argmax(axis=-1)
    chars, confidences = [], []
    previous = None
    for token, probability in zip(ids, probabilities):
        token = int(token)
        if token != previous and token != BLANK:
            if 0 <= token < len(CHARS):
                chars.append(CHARS[token])
                confidences.append(float(probability[token]))
        previous = token
    if not chars:
        return "", 0.0, 0.0
    return "".join(chars), float(np.mean(confidences)), float(np.min(confidences))


def read_clean_line(gray, type_code=None):
    if gray is None or getattr(gray, "size", 0) == 0:
        return "", 0.0, 0.0
    raw_key = str(int(type_code)) if type_code is not None else "default"
    session_key = raw_key if raw_key in MODEL_PATHS else "default"
    image = cv2.resize(gray, (160, 48), interpolation=cv2.INTER_AREA)
    if raw_key == "1001":
        votes = [(_decode(_infer_rot2(_get_session(k[:-2]), image)) if k.endswith("r2") else _decode(_infer_tta(_get_session(k), image, rotations=True))) for k in ("open39", "open108", "open117", "open118")]
        top, count = Counter(vote[0] for vote in votes).most_common(1)[0]
        chosen = next(vote for vote in votes if vote[0] == top) if count >= 2 else max(votes, key=lambda v: v[1])
        return chosen
    if raw_key == "1002":
        digits_kw = ("open98", "open81", "open87", "open96")
        votes = [(_decode(_infer_rot2(_get_session(k[:-2]), image), kind="digits") if k.endswith("r2") else _decode(_infer_tta(_get_session(k), image, rotations=True), kind="digits")) for k in digits_kw]
        top, count = Counter(vote[0] for vote in votes).most_common(1)[0]
        if count >= 2:
            chosen = next(vote for vote in votes if vote[0] == top)
        else:
            v2 = _decode(_infer_tta(_get_session("v2"), image, rotations=True), kind="digits")
            robust = _decode(_infer_tta(_get_session("robust"), image, rotations=True), kind="digits")
            chosen = v2 if (v2[0].startswith("0") and len(robust[0]) < len(v2[0])) else robust
        return chosen[0].translate(_DIGIT_FIX), chosen[1], chosen[2]
    if raw_key == "1003":
        votes = [(_decode(_infer_rot2(_get_session(k[:-2]), image), kind="letters") if k.endswith("r2") else _decode(_infer_tta(_get_session(k), image, rotations=True), kind="letters")) for k in ("open113", "open38", "open99", "v2", "open111", "open98", "open41r2", "open108")]
        top, count = Counter(vote[0] for vote in votes).most_common(1)[0]
        chosen = next(vote for vote in votes if vote[0] == top) if count >= 2 else votes[0]
        return chosen[0].translate(_ALPHA_FIX), chosen[1], chosen[2]
    return _decode(_infer(_get_session(session_key), image))
