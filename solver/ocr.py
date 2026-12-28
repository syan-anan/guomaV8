"""OCR engine: char-level voting + 7 high-quality preprocessing variants. (optimized: fast-path + full-vote fallback)"""
import io, os, re, time
import numpy as np
import cv2
import ddddocr
from collections import Counter
from solver.utils import b64_to_bytes as _b64
from solver.cnn import cnn_ocr, merge_engines
from solver.crnn_ocr import crnn_ocr
from solver import crnn63_ocr as crnn63_ocr_module
from solver.crnn63_ocr import crnn63_ocr
CNN_ENABLED = True
# 1001/1003 大小写保留开关（A/B 用，默认由环境变量控制，落定后可改默认值）
_KEEP_CASE = os.getenv("OCR_KEEPCASE", "1") == "1"

_models = {}
def _get_model(name):
    if name not in _models:
        if name == "default":
            _models[name] = ddddocr.DdddOcr(show_ad=False)
        else:
            _models[name] = ddddocr.DdddOcr(beta=True, show_ad=False)
    return _models[name]

def preload_ocr_models():
    """预热 OCR 模型，避免首次请求冷启动。"""
    for name in ("default", "beta"):
        _get_model(name)

# 快速路径置信度阈值：>= 此值直接返回（45 样本实测 0.95 全对）
FAST_CONF = 0.95
# 各题型快速路径首选模型：1002 数字 default即可；1001/1003 用 beta（更强）
_PRIMARY = {1001: "beta", 1002: "default", 1003: "beta"}
# 各题型快速路径首选模型：1002 数字 default 即可；1001/1003 用 beta（更强）
_FAST_MODEL = {1001: "beta", 1002: "default", 1003: "beta"}

def _bytes_to_cv(b):
    arr = np.frombuffer(b, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        from PIL import Image
        img = np.array(Image.open(io.BytesIO(b)).convert("RGB"))
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    if img is None: raise ValueError("bad image")
    return img

def _encode(img):
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes()

def _g2b(gray):
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

def _preprocess(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    v = [("orig", img)]
    up2 = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    v.append(("up2", _g2b(up2)))
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ots2 = cv2.resize(otsu, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    v.append(("otsu2x", _g2b(ots2)))
    a = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 12)
    v.append(("adapt", _g2b(a)))
    c = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)
    v.append(("clahe", _g2b(c)))
    d = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)
    d2 = cv2.resize(d, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    v.append(("den2x", _g2b(d2)))
    inv = cv2.bitwise_not(gray)
    inv2 = cv2.resize(inv, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    v.append(("inv2x", _g2b(inv2)))
    return v

def _classify(img_bytes, model_name):
    try:
        return _get_model(model_name).classification(img_bytes)
    except:
        return ""

def _classify_prob(img_bytes, model_name):
    """一次带概率的分类，返回 (text, confidence)。失败返回 ('', 0.0)"""
    try:
        r = _get_model(model_name).classification(img_bytes, probability=True)
        if isinstance(r, dict):
            return r.get("text", ""), float(r.get("confidence", 0.0) or 0.0)
        return r, 0.0
    except Exception:
        return "", 0.0

def _clean_seq(s):
    return re.sub(r"[^A-Za-z0-9]", "", s).upper()


def _clean_keepcase(s, type_code):
    """1001/1003 的大小写敏感清洗：老链路对全文 upper()，
    任何含小写字母的答案都永远无法 exact 命中（1001 真实集 case-only 错误 8.5%）。
    只在声明了大小写敏感的题型上启用，其余题型保持原样。"""
    if int(type_code) in (1001, 1003):
        return _clean_case_sensitive(s, int(type_code))
    return _clean_seq(s)


def _clean_seq_keep(s, type_code):
    if _KEEP_CASE and int(type_code) in (1001, 1003):
        return re.sub(r"[^A-Za-z0-9]", "", s)
    return _clean_seq(s)


def _clean_case_sensitive(s, type_code):
    """Case-preserving cleaner used for dark-background captchas, whose answers are
    case-sensitive. The legacy pipeline uppercased everything, which makes any answer
    containing lowercase letters impossible to match.

    The digit/letter confusion maps are the same domain priors the legacy _post_fix
    applied (a 1003 answer is always letters, a 1002 answer always digits), but they no
    longer destroy the case of the characters that were already correct."""
    if type_code == 1002:
        return re.sub(r"[^0-9]", "", s.translate(_DIGIT_LETTER_MAP))
    if type_code == 1003:
        return re.sub(r"[^A-Za-z]", "", s.translate(_LETTER_DIGIT_MAP))
    return re.sub(r"[^A-Za-z0-9]", "", s)

def _char_vote(results, min_len=2, type_code=1001):
    valid = []
    for r in results:
        c = _clean_seq_keep(r, type_code)
        if len(c) >= min_len:
            valid.append(c)
    if not valid:
        return "NONE", 0.0, 0
    max_len = max(len(x) for x in valid)
    grp = [x for x in valid if len(x) == max_len]
    chars = []
    agrees = 0
    for pos in range(max_len):
        cols = [x[pos] for x in grp]
        ch, nv = Counter(cols).most_common(1)[0]
        chars.append(ch)
        agrees += nv
    series = "".join(chars)
    ratio = agrees / (max_len * len(grp)) if grp else 0.0
    return series, round(ratio, 4), len(valid)

_LETTER_DIGIT_MAP = str.maketrans({"0":"O","1":"I","2":"Z","5":"S","8":"B"})
_DIGIT_LETTER_MAP = str.maketrans({"O":"0","I":"1","S":"5","Z":"2","B":"8","L":"1","l":"1","o":"0"})
ARITHMETIC_RE = re.compile(r"^\s*(\d+)\s*([+\-x×*/÷])\s*(\d+)\s*(?:=|＝).*$", re.IGNORECASE)

def _post_fix(text, type_code):
    if not text or text == "NONE": return text
    if type_code == 1002:
        return re.sub(r"[^0-9]", "", text.translate(_DIGIT_LETTER_MAP))
    if _KEEP_CASE and int(type_code) in (1001, 1003):
        if int(type_code) == 1003:
            return re.sub(r"[^A-Za-z]", "", text.translate(_LETTER_DIGIT_MAP))
        return re.sub(r"[^A-Za-z0-9]", "", text)
    if type_code == 1003:
        return re.sub(r"[^A-Z]", "", text.translate(_LETTER_DIGIT_MAP))
    return re.sub(r"[^A-Za-z0-9]", "", text).upper()

def _noise_estimate(gray):
    """Immerkaer fast noise estimate (higher = noisier)."""
    m = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    return float(np.abs(cv2.filter2D(gray.astype(np.float32), -1, m)).mean())


def _maybe_denoise(img):
    """Apply a bilateral filter only when the image is visibly noisy.

    Clean 1001 inputs score 28-45 on the noise estimate, sigma-18 noise lands at
    73-86, so a 55 gate keeps clean inputs untouched while recovering ~10pp on
    noisy ones.
    """
    try:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        if _noise_estimate(gray) <= 55.0:
            return img
        denoised = cv2.bilateralFilter(gray, 5, 50, 50)
        if img.ndim == 3:
            return cv2.cvtColor(denoised, cv2.COLOR_GRAY2BGR)
        return denoised
    except Exception:
        return img


def _decode_src(img_src):
    if isinstance(img_src, str):
        if len(img_src) > 200 or "," in img_src:
            b = _b64(img_src)
        else:
            with open(img_src, "rb") as f: b = f.read()
    elif isinstance(img_src, bytes):
        b = img_src
    else:
        b = img_src.read()
    return _bytes_to_cv(b)

def _src_bytes(img_src):
    """原始编码字节，未经 cv2 解码-重编码循环。"""
    if isinstance(img_src, str):
        if len(img_src) > 200 or "," in img_src:
            return _b64(img_src)
        with open(img_src, "rb") as f:
            return f.read()
    if isinstance(img_src, bytes):
        return img_src
    return img_src.read()

def fuse_crnn(dd, dc, ct, cc):
    """融合规则：R_len_conf（最优规则 63.9%）"""
    dd = (dd or "").strip()
    ct = (ct or "").strip()
    if not _KEEP_CASE:
        dd, ct = dd.upper(), ct.upper()
    if not ct:
        return dd, dc, "dd"
    if not dd:
        return ct, cc, "crnn"
    Ld, Lc = len(dd), len(ct)
    if Ld == Lc:
        if cc >= dc + 0.05:
            return ct, cc, "crnn"
        return dd, dc, "dd"
    if Lc > Ld and cc >= 0.5:
        return ct, cc, "crnn"
    if Ld > Lc and dc >= 0.5:
        return dd, dc, "dd"
    return dd, dc, "dd"


def _arithmetic_answer(text):
    """Evaluate simple OCR-visible arithmetic like 9x4=? or 12+3=?."""
    match = ARITHMETIC_RE.match(str(text or "").replace("−", "-").replace("＝", "="))
    if not match:
        return None
    left, operator, right = int(match.group(1)), match.group(2).lower(), int(match.group(3))
    try:
        if operator == "+":
            value = left + right
        elif operator == "-":
            value = left - right
        elif operator in ("x", "×", "*"):
            value = left * right
        elif operator in ("/", "÷"):
            value = left // right if right and left % right == 0 else left / right
        else:
            return None
    except Exception:
        return None
    return str(int(value)) if float(value).is_integer() else str(value)

def _full_vote(img, type_code, extra_results=None):
    """现有全量逻辑：7 变体 x 2 模型投票。extra_results 可追加额外识别串。"""
    versions = _preprocess(img)
    all_results = []
    if extra_results:
        all_results.extend(extra_results)
    for _vname, vimg in versions:
        vbytes = _encode(vimg)
        for mname in ("default", "beta"):
            txt = _classify(vbytes, mname)
            if txt and _clean_seq(txt):
                all_results.append(txt)
    if not all_results:
        return {"code": -3, "error": "recog failed", "text": "", "confidence": 0.0}
    best, conf, votes = _char_vote(all_results, type_code=type_code)
    clean = _post_fix(best, type_code)
    if not clean: clean = best
    return {"code": 0, "text": clean, "raw": best, "confidence": conf, "votes": votes, "agreement": votes}

def _finalize(result, t0, img_bytes):
    if result.get("text") and result.get("engine") != "crnn63":
        _ct, _cc = crnn_ocr(img_bytes)
        if _ct:
            _mt, _mc, _srcn = fuse_crnn(result.get("text"), result.get("confidence", 0.0), _ct, _cc)
            if _srcn == "crnn":
                result["text"] = _mt
                result["confidence"] = round(_mc, 4)
            result["engine"] = "dd+crnn"
    result["cost_ms"] = round((time.perf_counter()-t0)*1000, 1)
    return result

def _apply_char_fix(result, original_bytes, type_code):
    """同形字改判后处理。路由里没有 char_fix_branches 时是纯 no-op。"""
    try:
        text = result.get("text") or ""
        if not text:
            return result
        fixed, changed = crnn63_ocr_module.char_fix(text, original_bytes, type_code)
        if changed and fixed:
            result["char_fix"] = changed
            result["text"] = fixed
            result["raw"] = fixed
            result["engine"] = (str(result.get("engine") or "") + "+char_fix").lstrip("+")
    except Exception:
        pass
    return result

def _apply_case_pattern_heads(result, original_bytes, type_code):
    """大小写模式头后处理。路由里没有 case_pattern_heads 时是纯 no-op。"""
    try:
        text = result.get("text") or ""
        if not text:
            return result
        fixed, changed = crnn63_ocr_module.case_pattern_fix(text, original_bytes, type_code)
        if changed and fixed:
            result["case_pattern_fix"] = changed
            result["text"] = fixed
            result["raw"] = fixed
            result["engine"] = (str(result.get("engine") or "") + "+casepat").lstrip("+")
    except Exception:
        pass
    return result


def _apply_length_arbiter(result, original_bytes, type_code):
    """Length arbitration post step. Pure no-op when the route has no length_arbiters."""
    try:
        text = result.get("text") or ""
        if not text:
            return result
        fixed, changed = crnn63_ocr_module.length_arbitrate(text, original_bytes, type_code)
        if changed and fixed:
            result = dict(result)
            result["length_fix"] = changed
            result["text"] = fixed
            result["raw"] = fixed
            result["engine"] = (str(result.get("engine") or "") + "+lengthfix").lstrip("+")
    except Exception:
        pass
    return result


def _apply_solo_arbiter(result, original_bytes, type_code):
    """Geometry-gated solo reader. Pure no-op when the route has no solo_arbiters."""
    try:
        text = result.get("text") or ""
        if not text:
            return result
        fixed, changed = crnn63_ocr_module.solo_arbitrate(text, original_bytes, type_code)
        if changed and fixed:
            result = dict(result)
            result["solo_fix"] = changed
            result["text"] = fixed
            result["raw"] = fixed
            result["engine"] = (str(result.get("engine") or "") + "+solo").lstrip("+")
    except Exception:
        pass
    return result


def _apply_case_arbiter(result, original_bytes, type_code):
    """casefold 中性大小写仲裁（见 crnn63_ocr._case_arbitrate）。只在路由声明 case_arbiters 时生效。"""
    try:
        return crnn63_ocr_module._case_arbitrate(original_bytes, result, type_code)
    except Exception:
        return result



def _finish_fast(result, t0, img_bytes, original_bytes, type_code, routed):
    """Fast dark path: same answer as the full pipeline, minus the engines that cannot
    change it.  _use_crnn63 already forces the CRNN63 takeover whenever dark_input is
    true, so the ddddocr engines are pure cost on dark images.

    Route keys (absent -> this function is never reached):
      dark_fast_path  enable the path for this type
      fast_skip_case  skip the case-only post heads (casefold-neutral, exact-only)
    """
    result = _apply_char_fix(result, original_bytes, type_code)
    result["cost_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    if not routed.get("fast_skip_case"):
        result = _apply_case_arbiter(result, original_bytes, type_code)
        result = _apply_case_pattern_heads(result, original_bytes, type_code)
    # Style branches were previously skipped on this path, so an exact-geometry
    # specialist (sloth 200x50) could never fire on a confident main read (C734).
    # Only the three exact-geometry specialists are safe here: the model-based
    # family branches cost 11 exact rows on the 2665 set when run on fast reads.
    result = _apply_length_arbiter(result, original_bytes, type_code)
    result = _apply_solo_arbiter(result, original_bytes, type_code)
    return _apply_style_branch(result, original_bytes, type_code,
                               only=("nj", "gib", "sloth", "hansda"))

def _finish(result, t0, img_bytes, original_bytes, type_code):
    result = _apply_case_pattern_heads(_apply_case_arbiter(_finalize(_apply_char_fix(_use_crnn63(result, original_bytes, type_code),
                                     original_bytes, type_code), t0, img_bytes), original_bytes, type_code),
                                   original_bytes, type_code)
    result = _apply_length_arbiter(result, original_bytes, type_code)
    result = _apply_solo_arbiter(result, original_bytes, type_code)
    return _apply_style_branch(result, original_bytes, type_code)


def _apply_style_branch(result, original_bytes, type_code, only=None):
    """外部样式分支：主链路低置信时才启用，避免污染既有高置信样本。"""
    try:
        if os.environ.get("OCR_DISABLE_STYLE_BRANCH"):
            return result
        if result.get("code") != 0:
            return result
        routed = crnn63_ocr_module._metadata.get("type_models", {}).get(str(type_code), {})
        branches = routed.get("style_branches") or {}
        if only is not None:
            branches = {k: v for k, v in branches.items() if k in only}
        picked = None
        branch = branches.get("hansda")
        if picked is None and branch and float(result.get("confidence") or 0.0) < float(branch.get("max_main_confidence", 0.9)):
            # Wide speckled canvas (224-570 x 75-125, bright bg, ink 2-12%) gate
            # lives inside hansda_ocr.style_match (169/200 on the family, 0/3000
            # on d68e / captcha25k / nj / gib / sloth / ocr500k).
            from solver import hansda_ocr
            text, conf = hansda_ocr.read(original_bytes)
            if len(text) >= 4 and conf >= float(branch.get("min_confidence", 0.5)):
                picked = ("hansda_style", text, conf)
        branch = branches.get("ocr500k")
        if branch and float(result.get("confidence") or 0.0) < float(branch.get("max_main_confidence", 0.65)):
            # Narrow geometry gate lives inside ocr500k_ocr.style_match (80x200 +-4).
            # Gated so the c25k 200x80 family keeps the main route on confident reads (C730).
            from solver import ocr500k_ocr
            text, conf = ocr500k_ocr.read(original_bytes)
            if text and len(text) >= 3 and conf >= float(branch.get("min_confidence", 0.8)):
                picked = ("ocr500k_style", text, conf)
        branch = branches.get("nj")
        if picked is None and branch and float(result.get("confidence") or 0.0) < float(branch.get("max_main_confidence", 1.01)):
            # Exact-geometry gate lives inside nj_ocr.style_match (140x50 +-2).
            # No other family in the corpus shares this size (150x50 / 160x50 /
            # 200x60 / 200x80 / 200x50), so the branch cannot hijack a neighbour.
            from solver import nj_ocr
            text, conf = nj_ocr.read(original_bytes)
            if text and len(text) == 6 and conf >= float(branch.get("min_confidence", 0.6)):
                picked = ("nj_style", text, conf)
        branch = branches.get("gib")
        if picked is None and branch and float(result.get("confidence") or 0.0) < float(branch.get("max_main_confidence", 1.01)):
            # Exact-geometry gate inside gib_ocr.style_match (200x100 +-2, bright bg).
            from solver import gib_ocr
            text, conf = gib_ocr.read(original_bytes)
            if text and len(text) == 6 and conf >= float(branch.get("min_confidence", 0.6)):
                picked = ("gib_style", text, conf)
        branch = branches.get("sloth")
        if picked is None and branch and float(result.get("confidence") or 0.0) < float(branch.get("max_main_confidence", 1.01)):
            # Exact 200x50 + noise-dot texture gate inside sloth_ocr.style_match.
            from solver import sloth_ocr
            text, conf = sloth_ocr.read(original_bytes)
            if text and len(text) == 6 and text.isdigit() and conf >= float(branch.get("min_confidence", 0.8)):
                picked = ("sloth_style", text, conf)
        branch = branches.get("mianxu")
        if picked is None and branch:
            if float(result.get("confidence") or 0.0) < float(branch.get("max_main_confidence", 0.6)):
                # Gray-ink gate: the MianXu style is handwritten (monochrome ink, ink
                # saturation ~0.00), while the synthetic real-traffic styles
                # (captcha25k 200x80 etc.) use coloured glyphs (ink saturation p10 0.12,
                # median 0.27).  Without this gate the branch hijacked 107/2665 real 1001
                # rows and cost 102 exact (C563).
                ok = True
                if branch.get("gray_ink_only"):
                    try:
                        _im = cv2.imdecode(np.frombuffer(original_bytes, np.uint8), cv2.IMREAD_COLOR)
                        if _im is None:
                            ok = False
                        else:
                            _hsv = cv2.cvtColor(_im, cv2.COLOR_BGR2HSV)
                            _ink = _hsv[:, :, 2].astype(np.float32) < 128.0
                            if float(_ink.mean()) < 0.005:
                                ok = False
                            else:
                                _ink_sat = float(_hsv[:, :, 1].astype(np.float32)[_ink].mean()) / 255.0
                                if _ink_sat > float(branch.get("max_ink_saturation", 0.06)):
                                    ok = False
                    except Exception:
                        ok = False
                if ok:
                    from solver import mianxu_ocr
                    text, conf = mianxu_ocr.read(original_bytes)
                    if text and conf >= float(branch.get("min_confidence", 0.9)):
                        picked = ("mianxu_style", text, conf)
        if picked is None:
            branch = branches.get("outlined")
            if branch and float(result.get("confidence") or 0.0) < float(branch.get("max_main_confidence", 0.95)):
                # Hollow-glyph gate lives inside outlined_ocr.style_match (ink-bbox fill
                # ratio > 0.50; production styles sit at <=0.34).
                from solver import outlined_ocr
                text, conf = outlined_ocr.read(original_bytes)
                if text and len(text) >= 3 and conf >= float(branch.get("min_confidence", 0.5)):
                    picked = ("outlined_style", text, conf)
        if picked is None:
            branch = branches.get("ormeshein")
            if branch and float(result.get("confidence") or 0.0) < float(branch.get("max_main_confidence", 1.01)):
                # Size gate lives inside ormeshein_ocr.style_match (exactly 160x60; d68e is
                # 150x50, captcha25k/MianXu 200x80, outlined 200x50).
                from solver import ormeshein_ocr
                text, conf = ormeshein_ocr.read(original_bytes)
                if text and len(text) >= 3 and conf >= float(branch.get("min_confidence", 0.5)):
                    picked = ("ormeshein_style", text, conf)
        if picked is None:
            branch = branches.get("family")
            if branch and float(result.get("confidence") or 0.0) < float(branch.get("max_main_confidence", 1.01)):
                # Learned style gate lives inside family_ocr.style_match: fires on the
                # Python captcha 0.7.1 renderer (500/500 held-out) and on nothing else we
                # hold - 0/500 on the lookalike in-repo generator and bank2000, 0/500 on
                # d68e/captcha25k/remiai (C627).
                from solver import family_ocr
                text, conf = family_ocr.read(original_bytes)
                if text and len(text) >= 3 and conf >= float(branch.get("min_confidence", 0.5)):
                    picked = ("family_style", text, conf)
        if picked is None:
            branch = branches.get("kaptcha")
            if branch and float(result.get("confidence") or 0.0) < float(branch.get("max_main_confidence", 1.01)):
                # Learned gate inside kaptcha_ocr.style_match: fires 600/600 on fresh
                # kaptcha and 0/300-500 on every other source we hold (C642).
                from solver import kaptcha_ocr
                text, conf = kaptcha_ocr.read(original_bytes)
                if text and len(text) >= 3 and conf >= float(branch.get("min_confidence", 0.5)):
                    picked = ("kaptcha_style", text, conf)
        if picked is None:
            branch = branches.get("easy")
            if branch and float(result.get("confidence") or 0.0) < float(branch.get("max_main_confidence", 1.01)):
                # Learned gate inside easycaptcha_ocr.style_match: 600/600 on fresh
                # easy-captcha, 0 on every other source we hold (C654).
                from solver import easycaptcha_ocr
                text, conf = easycaptcha_ocr.read(original_bytes)
                if text and len(text) >= 3 and conf >= float(branch.get("min_confidence", 0.5)):
                    picked = ("easy_style", text, conf)
        if picked is None:
            branch = branches.get("pilref")
            if branch and float(result.get("confidence") or 0.0) < float(branch.get("max_main_confidence", 1.01)):
                # Deterministic gate inside pilref_ocr.style_match: h=56, w=40+32*len,
                # bright bg, 2-20% dark. 300/300 on the family, 0 on ten other sources (C717).
                from solver import pilref_ocr
                text, conf = pilref_ocr.read(original_bytes)
                if text and len(text) >= 3 and conf >= float(branch.get("min_confidence", 0.5)):
                    picked = ("pilref_style", text, conf)
        if picked is None:
            return result
        engine, text, conf = picked
        result["pre_style"] = {"text": result.get("text"), "confidence": result.get("confidence"),
                               "engine": result.get("engine")}
        result["raw"] = result.get("raw") or ""
        result["text"] = text
        result["confidence"] = round(float(conf), 4)
        result["engine"] = str(result.get("engine", "dd")) + "+" + engine
    except Exception:
        pass
    return result

def _use_crnn63(result, img_bytes, type_code):
    """给已识别结果叠加 case-sensitive CRNN63。

    该模型在 1001-1003 灰度样本上明显更强；置信度高时直接采用，
    中等置信度仅在主链路较弱时接管，避免低分结果破坏高确定性样本。
    """
    if result.get("code") != 0:
        return result
    try:
        raw, conf = crnn63_ocr(img_bytes, type_code)
        clean = _post_fix(_clean_seq_keep(raw, type_code), type_code)
        if not raw or not clean:
            return result
        cur_conf = float(result.get("confidence") or 0.0)
        routed = crnn63_ocr_module._metadata.get("type_models", {}).get(str(type_code), {})
        prefer_full = bool(routed.get("ocr_prefer_full"))
        # Dark-background captchas: the ddddocr engines are effectively blind here, so once a
        # route declares a dark specialist path the CRNN63 answer must win unconditionally.
        dark_input = False
        if (routed.get("dark_ensemble") or []) and routed.get("dark_threshold") is not None:
            try:
                dark_tensor = crnn63_ocr_module._preprocess(img_bytes)
                dark_input = float(np.asarray(dark_tensor).mean()) * 255.0 < float(routed["dark_threshold"])
            except Exception:
                dark_input = False
        switch_max_length = routed.get("switch_max_length")
        forced_fallback = switch_max_length is not None and len(clean) <= int(switch_max_length)
        # Route-scoped arithmetic guard (type_models.<type>.arithmetic_guard).
        # A CRNN retrained on digit-only corpora can become over-confident on
        # arithmetic captchas that were routed to the same type, which would
        # suppress the ddddocr arithmetic rescue below.  When the route opts in,
        # read the raw image with the beta engine first and prefer a valid
        # arithmetic answer; a plain digit captcha yields no operator, so the
        # guard is a no-op there.
        if routed.get("arithmetic_guard") and int(type_code) == 1002:
            try:
                guard_text = _classify(img_bytes, "beta")
                guard_answer = _arithmetic_answer(guard_text)
            except Exception:
                guard_text, guard_answer = "", None
            if guard_answer is not None:
                result["raw"] = guard_text
                result["text"] = guard_answer
                result["confidence"] = round(float(conf), 4)
                result["engine"] = "crnn63+arithmetic_guard"
                return result
        take = conf >= 0.90 or (conf >= 0.70 and cur_conf < 0.70)
        if dark_input:
            take = True
        if prefer_full:
            take = True
        if forced_fallback:
            take = False
        if not take and len(clean) == len(str(result.get("text") or "")) and conf > cur_conf + 0.05:
            take = True
        # Route-scoped engine-agreement guard (D6.45).  When BOTH ddddocr engines agree on the
        # same string, that mutual agreement outweighs a single CRNN63 takeover: forensics in
        # reports/d645_engine_override_forensics.json found 20+ honest-set images where the
        # default and beta engines were both correct while CRNN63 (conf ~1.0) overrode them.
        # Absent from a route means no change, so every pre-existing route keeps its behaviour.
        if take and routed.get("dd_agreement_guard") and (not dark_input or routed.get("dd_agreement_guard_dark")):
            try:
                guard_text = _classify(img_bytes, "beta")
            except Exception:
                guard_text = ""
            dd_text = str(result.get("text") or result.get("raw") or "")
            if guard_text and dd_text and guard_text.casefold() == dd_text.casefold() \
                    and clean.casefold() != guard_text.casefold():
                if (not routed.get("dd_agreement_guard_len")) or len(clean) == len(dd_text):
                    take = False
        # 三路仲裁（beta_arbiter）：dd_agreement_guard 只能处理「default 与 beta 一致」，
        # 但新 CMS 字体里 default 常读出字母垃圾（如 44e48b），guard 不触发，crnn63 就凭
        # 0.99 的自信把 beta 的正确答案顶掉。这里补上第三路：
        #   beta == crnn63            -> 保持 crnn63
        #   default == beta           -> 用 dd（沿用 guard）
        #   default == crnn63         -> 保持 crnn63
        #   三路各不相同且 beta 是合法数字串 -> 用 beta
        if take and routed.get("beta_arbiter") and (not dark_input or routed.get("beta_arbiter_dark")):
            try:
                arb_text = _classify(img_bytes, "beta")
            except Exception:
                arb_text = ""
            dd_text = str(result.get("text") or result.get("raw") or "")
            b = (arb_text or "").strip()
            d = (dd_text or "").strip()
            c = (clean or "").strip()
            if b and d and c and b.casefold() != c.casefold():
                if d.casefold() == b.casefold():
                    take = False
                elif d.casefold() == c.casefold():
                    pass
                elif b.isdigit() and 4 <= len(b) <= 8:
                    result["text"] = b
                    result["raw"] = arb_text
                    result["confidence"] = round(float(conf), 4)
                    result["engine"] = str(result.get("engine", "")) + "+beta_arbiter"
                    return result
        if take:
            result["raw"] = raw
            if dark_input:
                case_sensitive = _clean_case_sensitive(raw, type_code)
                result["text"] = case_sensitive or clean
            else:
                result["text"] = clean
            result["confidence"] = round(float(conf), 4)
            result["engine"] = "crnn63"
            if type_code == 1002:
                arithmetic = _arithmetic_answer(raw)
                if arithmetic is not None:
                    result["text"] = arithmetic
                    result["engine"] = "crnn63+arithmetic"
            if type_code == 1001 and conf < 0.65 and not dark_input:
                rescued = crnn63_ocr_module._fallback_text(img_bytes, type_code)
                if len(rescued) >= 2:
                    result["text"] = rescued
                    result["raw"] = rescued
                    result["engine"] = "crnn63+ddddocr"
        else:
            result["engine"] = "dd"
            if type_code == 1002:
                evidence = f"{result.get('raw','')}{result.get('text','')}"
                if any(not char.isdigit() for char in evidence):
                    beta_text = _get_model("beta").classification(img_bytes)
                    arithmetic = _arithmetic_answer(beta_text)
                    if arithmetic is not None:
                        result["text"] = arithmetic
                        result["raw"] = beta_text
                        result["engine"] = "ddddocr+arithmetic"
    except Exception:
        pass
    return result

def solve_ocr(img_src, type_code=1001):
    t0 = time.perf_counter()
    try:
        img = _decode_src(img_src)
    except Exception as e:
        return {"code": -2, "error": "pic load fail: " + str(e), "text": "", "confidence": 0.0}

    denoised = False
    if int(type_code) == 1001:
        _before = img
        img = _maybe_denoise(img)
        denoised = img is not _before

    # ---- 渐进式快速路径：1次推理(按题型选模型) -> 不足补 2次 -> 再不足全量投票 ----
    img_bytes = _encode(img)
    try:
        original_bytes = _src_bytes(img_src)
    except Exception:
        original_bytes = img_bytes
    if denoised:
        # downstream specialists read original_bytes; feed them the denoised copy
        original_bytes = img_bytes
    if int(type_code) == 1002:
        try:
            from solver.t2_1002 import read_new_style_tta as _t2c_read
            _t2c_text, _t2c_conf = _t2c_read(original_bytes, crnn63_ocr_module.MODEL_PATH.parent)
            _t2c_clean = "".join(c for c in _t2c_text if c.isdigit())
            if 4 <= len(_t2c_clean) <= 8:
                return {"code": 0, "text": _t2c_clean, "raw": _t2c_text,
                        "confidence": round(float(_t2c_conf), 4), "votes": 1,
                        "agreement": 1, "engine": "t2_1002",
                        "cost_ms": round((time.perf_counter() - t0) * 1000, 1)}
        except Exception:
            pass
    # 1002 primary read (REAL_ACCEPT 20261205): the single d69z_e12 dark1001 head
    # is 159/166 on the real d68e digit set and must not be pre-empted by
    # domain_vote (which costs 10 of 40 rows).  Route-keyed so other types keep
    # their exact ordering.
    _pre_tm = (crnn63_ocr_module._metadata.get("type_models") or {})
    _pre_routed = _pre_tm.get(str(int(type_code))) or {}
    if _pre_routed.get("primary_ocr_first"):
        try:
            _pre_text, _pre_conf = crnn63_ocr_module.crnn63_ocr(original_bytes, int(type_code))
        except Exception:
            _pre_text, _pre_conf = "", 0.0
        _pre_clean = _post_fix(_clean_seq_keep(_pre_text, type_code), type_code) if _pre_text else ""
        if _pre_clean and len(_pre_clean) >= 4:
            _pre_res = {"code": 0, "text": _pre_clean, "raw": _pre_text,
                        "confidence": round(float(_pre_conf), 4),
                        "votes": 1, "agreement": 1, "fast": True, "engine": "crnn63"}
            return _finish(_pre_res, t0, img_bytes, original_bytes, type_code)
    domain = crnn63_ocr_module.domain_vote(original_bytes, type_code)
    if domain:
        dtext, dconf = domain
        domain_result = {"code": 0, "text": dtext, "raw": dtext, "confidence": round(float(dconf), 4),
                         "votes": 1, "agreement": 1, "fast": True, "engine": "domain_vote"}
        _tm = (crnn63_ocr_module._metadata.get("type_models") or {})
        _routed = _tm.get(str(int(type_code))) or {}
        if _routed.get("fast_skip_case"):
            return _apply_style_branch(_finish_fast(domain_result, t0, img_bytes, original_bytes, type_code, _routed),
                                       original_bytes, type_code)
        return _apply_style_branch(_apply_case_pattern_heads(_apply_case_arbiter(_finalize(_apply_char_fix(domain_result, original_bytes, type_code), t0, img_bytes),
                                           original_bytes, type_code), original_bytes, type_code), original_bytes, type_code)
    routed_tm = (crnn63_ocr_module._metadata.get("type_models") or {})
    routed = routed_tm.get(str(int(type_code))) or {}
    if (routed.get("dark_fast_path") and (routed.get("dark_ensemble") or [])
            and routed.get("dark_threshold") is not None
            and not routed.get("switch_max_length") and not routed.get("dd_agreement_guard")
            and not routed.get("arithmetic_guard")):
        try:
            _probe = crnn63_ocr_module._preprocess(original_bytes)
            _dark = float(np.asarray(_probe).mean()) * 255.0 < float(routed["dark_threshold"])
        except Exception:
            _dark = False
        if _dark:
            try:
                _raw, _conf = crnn63_ocr_module.crnn63_ocr(original_bytes, int(type_code))
            except Exception:
                _raw, _conf = "", 0.0
            _clean = _post_fix(_clean_seq_keep(_raw, type_code), type_code) if _raw else ""
            if _raw and _clean:
                _cs = _clean_case_sensitive(_raw, type_code)
                if routed.get("fast_skip_case") and int(type_code) == 1003:
                    _cs = ""  # case head skipped: report the uppercase form
                _res = {"code": 0, "text": _cs or _clean, "raw": _raw,
                        "confidence": round(float(_conf), 4),
                        "votes": 1, "agreement": 1, "fast": True, "engine": "crnn63"}
                return _finish_fast(_res, t0, img_bytes, original_bytes, type_code, routed)
    first = _PRIMARY.get(type_code, "beta")
    second = "beta" if first == "default" else "default"

    txt1, conf1 = _classify_prob(img_bytes, first)
    if txt1 and conf1 > 0.0:
        clean = _post_fix(_clean_seq_keep(txt1, type_code), type_code) if txt1 else ""
        if clean and len(clean) >= 2 and conf1 >= FAST_CONF:
            if len(clean) >= 5 and CNN_ENABLED:
                _ct, _cc = cnn_ocr(img_bytes)
                if _ct:
                    clean, _src, conf1 = merge_engines(clean, conf1, _ct, _cc, type_code)
            result = {"code": 0, "text": clean, "raw": txt1, "confidence": round(conf1, 4),
                    "votes": 1, "agreement": 1, "fast": True}
            return _finish(result, t0, img_bytes, original_bytes, type_code)

    txt2, conf2 = _classify_prob(img_bytes, second)
    cands = [(conf1, first, txt1), (conf2, second, txt2)]
    cands = [x for x in cands if x[2] and x[0] > 0.0]
    if cands:
        cands.sort(key=lambda x: x[0], reverse=True)
        conf, mname, txt = cands[0]
        clean = _post_fix(_clean_seq_keep(txt, type_code), type_code) if txt else ""
        if clean and len(clean) >= 2 and conf >= FAST_CONF:
            if len(clean) >= 5 and CNN_ENABLED:
                _ct, _cc = cnn_ocr(img_bytes)
                if _ct:
                    clean, _src2, conf = merge_engines(clean, conf, _ct, _cc, type_code)
            result = {"code": 0, "text": clean, "raw": txt, "confidence": round(conf, 4),
                    "votes": 2, "agreement": 2, "fast": True}
            return _finish(result, t0, img_bytes, original_bytes, type_code)

    # ---- 兜底：全量投票（保留原逻辑），fast 两次结果一并参与投票 ----
    extra = [t for _, _, t in cands]


    result = _full_vote(img, type_code, extra_results=(extra or None))
    result["fast"] = False
    result["cost_ms"] = round((time.perf_counter()-t0)*1000, 1)
    return _finish(result, t0, img_bytes, original_bytes, type_code)



# --- R177: 1003 answers are letters-only (verified on captcha2000/holdout900/realval400) ---
_solve_ocr_impl_r177 = solve_ocr


def solve_ocr(img_src, type_code=1001):
    result = _solve_ocr_impl_r177(img_src, type_code)
    try:
        if int(type_code) == 1003 and isinstance(result, dict) and result.get("text"):
            mapped = result["text"].translate(_LETTER_DIGIT_MAP)
            mapped = re.sub(r"[^A-Za-z]", "", mapped)
            if mapped and mapped != result["text"]:
                result = dict(result)
                result["raw"] = result.get("raw") or mapped
                result["text"] = mapped
                result["engine"] = (str(result.get("engine") or "") + "+lmap").lstrip("+")
    except Exception:
        pass
    if int(type_code) in (1001, 1002, 1003):
        from solver.clean_ocr import refine_clean_line
        start = time.perf_counter()
        result = refine_clean_line(img_src, type_code, result, _classify_prob)
        result['cost_ms'] = round(float(result.get('cost_ms') or 0) + (time.perf_counter() - start) * 1000, 1)
    return result
