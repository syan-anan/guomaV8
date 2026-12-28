"""Build a small auditable, offline truth set without using solver predictions."""
import json
import random
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "tests/fixtures/capability_20261211"
CASES = []


def read(name):
    return json.loads((BASE / name).read_text(encoding="utf-8"))


def rel(path):
    return str(Path(path).relative_to(ROOT)).replace("\\", "/")


def add(code, key, image=None, extra=None, gap=None, oracle=None, domain="public-real", note=""):
    CASES.append({"id": f"{code}_{key}", "type": code,
        "image": rel(BASE / image) if image else None,
        "gap_image": rel(BASE / gap) if gap else None, "extra": extra or {},
        "oracle": oracle or {"kind": "unlabeled"}, "domain": domain, "note": note})


def path_image(path):
    return {"$file": rel(BASE / path)}


def points(values, tolerance=16, ordered=True):
    return {"kind": "points", "value": values, "tolerance": tolerance, "ordered": ordered}


def main():
    generated = BASE / "generated"
    generated.mkdir(parents=True, exist_ok=True)
    random.seed(20261211)
    fonts = ["C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/segoeuib.ttf"]
    for code, texts in ((1001, ["aB7xQ", "K9m2Z", "4pN8r", "H6sT3", "q5D2w", "R8v3E"]),
                        (1003, ["aBcDe", "KmnPQ", "xYzRt", "HJkLs", "pqDnw", "RvEbF"])):
        for i, text in enumerate(texts):
            im = Image.new("RGB", (190, 68), (248, 248, 248))
            d = ImageDraw.Draw(im)
            font = ImageFont.truetype(fonts[i % 2], 38)
            for j, ch in enumerate(text):
                d.text((8 + j * 34, 9 + (i + j) % 3), ch, fill=(20, 32, 45), font=font)
            if i >= 3:
                for _ in range(45):
                    x, y = random.randrange(190), random.randrange(68)
                    d.point((x, y), fill=(100, 110, 120))
            name = f"generated/{code}_{i}.png"
            im.save(BASE / name)
            add(code, f"synthetic_{i}", name, oracle={"kind": "text", "value": text}, domain="synthetic",
                note="Fixed Windows-font smoke; case-sensitive truth; no real-world accuracy claim.")
    old = ROOT / "tests/fixtures/synthetic_ocr"
    for item in json.loads((old / "cases.json").read_text(encoding="utf-8"))["cases"]:
        add(1002, item["image"].removesuffix(".png"), oracle={"kind": "text", "value": item["answer"]}, domain="synthetic")
        CASES[-1]["image"] = rel(old / item["image"])
    for i, text in enumerate(["ABCDE", "KMNPQ", "XYZRT"]):
        im = Image.new("RGB", (190, 68), (248, 248, 248))
        d = ImageDraw.Draw(im)
        font = ImageFont.truetype(fonts[i % 2], 38)
        for j, ch in enumerate(text):
            d.text((8 + j * 34, 9), ch, fill=(20, 32, 45), font=font)
        name = f"generated/1003_upper_{i}.png"
        im.save(BASE / name)
        add(1003, f"upper_control_{i}", name, oracle={"kind": "text", "value": text}, domain="synthetic-control",
            note="Uppercase native control, separate from case-sensitive mixed-letter cohort.")

    for code in (1004, 1010, 1011, 1012, 1020):
        for vendor in ("geetest/slide", "yidun/jigsaw"):
            folder = vendor + "/001/"
            a = read(folder + "result.json")["answer"]
            add(code, vendor.replace("/", "_"), folder + ("bg.png" if vendor.startswith("geetest") else "bg.jpg"),
                gap=folder + "aux-01.png", oracle={"kind": "slide", "value": a["gap_x"], "tolerance": 5},
                note="Shared two real inputs across slide aliases; source pixels, no display-scale conversion.")
    add(1011, "no_gap_boundary", "geetest/slide/001/bg.png",
        oracle={"kind": "slide", "value": 118, "tolerance": 5}, domain="diagnostic-real",
        note="Missing optional gap must infer visible distance or reject; silent 10px is wrong.")

    amort = json.loads((ROOT / "logs/capability_20261211/amort_rows.json").read_text(encoding="utf-8"))["rows"]
    for row in amort:
        idx, obj = row["row_idx"], row["row"]["objects"]
        boxes = list(zip(obj["bbox"], obj["categories"]))
        scene = {cat: box for box, cat in boxes if box[1] < 340}
        prompts = sorted([(box, cat) for box, cat in boxes if box[1] >= 340], key=lambda v: v[0][0])
        ordered_boxes = [scene[cat] for box, cat in prompts]
        src = Image.open(BASE / f"amort/{idx:03}.png").convert("RGB")
        src.crop((0, 0, src.width, 340)).save(generated / f"amort_{idx}_scene.png")
        src.crop((0, 340, max(b[2] for b, _ in prompts) + 2, src.height)).save(generated / f"amort_{idx}_prompt.png")
        for code in (1005, 1015, 1022, 1026):
            add(code, f"amort_{idx}", f"generated/amort_{idx}_scene.png",
                extra={"prompt_img": path_image(f"generated/amort_{idx}_prompt.png")},
                oracle={"kind": "boxes", "value": ordered_boxes, "margin": 2},
                note="Amort labels pair equal category IDs; prompt left-to-right. Same-domain shared samples, provider cross-domain.")
    folder = "qingtongbu/text-click/001/"
    ans = read(folder + "result.json")["answer"]["points"]
    xy = [[p["x"], p["y"]] for p in ans]
    for code in (1005, 1015, 1022, 1026):
        add(code, "qingtongbu", folder + "bg.jpg", extra={"prompt_img": path_image(folder + "aux-01.png")}, oracle=points(xy, 23))
    folder = "yidun/text-click-enhanced/001/"
    ans = read(folder + "result.json")["answer"]
    add(1022, "yidun_overlap", folder + "bg.jpg", extra={"words": ans["chars"]}, oracle=points(ans["points"], 12),
        note="Overlapping glyphs: source exposed-stroke anchors; center proximity is only an offline proxy.")

    order = read("yidun/word-order/001/result.json")["order"]
    oracle = {"kind": "boxes", "value": [p["box"] for p in order], "margin": 2}
    add(1007, "infer_phrase", "yidun/word-order/001/bg.jpg", oracle=oracle, note="No phrase supplied: must recognize idiom and order.")
    add(1007, "supplied_phrase", "yidun/word-order/001/bg.jpg", extra={"phrase": "四平八稳"}, oracle=oracle,
        domain="diagnostic-real", note="Diagnostic with known phrase supplied; not independent phrase inference.")
    add(1008, "gray_four", "yidun/spatial/001/bg.jpg", extra={"question": "请点击灰色数字4"},
        oracle={"kind": "boxes", "value": [[24, 95, 57, 139]], "margin": 0})
    add(1009, "baidu", "baidu/rotate/001/bg.png", oracle={"kind": "angle", "value": 60, "tolerance": 6},
        note="Source manual angle, review pending; PIL positive rotation convention.")

    for vendor, bounds, truth in (
        ("geetest", [(3, 2, 59, 56), (61, 2, 117, 56), (119, 2, 175, 56)], [[133, 58], [215, 124], [53, 121]]),
        ("bilibili", [(8, 8, 132, 130), (148, 8, 270, 130), (288, 8, 412, 130)], [[98, 65], [254, 45], [114, 153]])):
        folder = f"{vendor}/icon-click/001/"
        src = Image.open(BASE / folder / "aux-01.png").convert("RGB")
        icons = []
        for i, box in enumerate(bounds):
            name = f"generated/{vendor}_icon_{i}.png"
            src.crop(box).save(BASE / name)
            icons.append(path_image(name))
        for code in (1006, 1017, 1023, 1026):
            add(code, vendor, folder + "bg.jpg", extra={"icons": icons}, oracle=points(truth, 18),
                note="Reference crops exclude caption digits; ordered points manually checked against source.")
    add(1023, "yidun_panel", "yidun/icon-click/001/bg.jpg",
        oracle={"kind": "boxes", "value": [[230, 70, 265, 105], [55, 82, 99, 124], [116, 88, 159, 128]], "margin": 0},
        note="Manual boxes from input, prompt row0: wheel, USB drive, television.")

    board = read("geetest/icon-crush/001/result.json")["solution"]["board"]
    for mode in ("image", "matrix"):
        add(1014, mode, "geetest/icon-crush/001/bg.png", extra={"ques": board} if mode == "matrix" else {},
            oracle={"kind": "swap", "board": board}, domain="diagnostic-real" if mode == "matrix" else "public-real",
            note="Any adjacent swap creating a triple is accepted; matrix route does not validate perception.")
    grid = "recaptcha/grid-independent/001/bg.jpg"
    for code in (1016, 1018, 1019, 1026):
        add(code, "semantic_bus", grid, extra={"target": "公交车"},
            oracle={"kind": "grid", "value": [3, 4, 5], "width": 308, "height": 308},
            note="Manual input review: buses in cells3,4,5. Semantic route requires external VLM.")
    for code in (1018, 1019, 1026):
        add(code, "positions_only", grid, extra={"positions": [3, 4, 5]},
            oracle={"kind": "grid", "value": [3, 4, 5], "width": 308, "height": 308}, domain="conversion-only",
            note="Answers supplied; validates coordinate conversion only.")
    add(1021, "invisible", oracle={"kind": "passthrough"}, domain="protocol-only")
    add(1024, "tianai_curve", "tianai/curve/001/restored.jpg",
        oracle={"kind": "number", "path": "moveX", "value": 159, "tolerance": 6},
        note="Reviewed image-fit reference; missing server randomX prevents independent online acceptance.")
    stroke = [[35, 35], [220, 35], [220, 155], [60, 155]]
    im = Image.new("RGB", (300, 200), "white")
    ImageDraw.Draw(im).line(stroke, fill="black", width=5)
    im.save(generated / "stroke.png")
    add(1024, "stroke_control", "generated/stroke.png", oracle={"kind": "path", "value": stroke, "tolerance": 10},
        domain="synthetic-control", note="Known polyline drawing; output needs a path, not a contour-center click.")
    gesture = read("tianai/gesture/001/result.json")["answer"]
    add(1025, "gesture", "tianai/gesture/001/restored.jpg", extra={"kind": "gesture"},
        oracle={"kind": "path", "value": gesture["points"], "tolerance": 15},
        note="Restored 600x360 input, manual reference path; both endpoint orientations accepted.")
    add(1025, "line", "meituan/line-connect/001/bg.png", extra={"kind": "line", "color": "蓝"},
        oracle={"kind": "endpoints", "value": [[90, 410], [410, 410]], "tolerance": 15},
        note="Manual input correction: source labels blue but its first coordinate270,410 is green. Actual blue dots90,410 and410,410; source retained unmodified.")
    if (BASE / "yidun/avoid/001/bg.jpg").exists():
        r = read("yidun/avoid/001/result.json")
        obstacles = [o["bbox"] for o in r["field_icons"] if o.get("role") == "obstacle"]
        add(1025, "avoid", "yidun/avoid/001/bg.jpg", extra={"kind": "avoid"}, gap="yidun/avoid/001/aux-01.png",
            oracle={"kind": "avoid", "target": r["target_icon"]["center"], "obstacles": obstacles, "tolerance": 15, "radius": 10},
            note="Must match target AND keep dragged-ball center >=10px from obstacle bounding boxes.")
    math = json.loads((ROOT / "logs/capability_20261211/math_train.json").read_text(encoding="utf-8"))["rows"]
    for row in math:
        add(1027, f"math_{row['row_idx']}", f"math/{row['row_idx']:03}.png",
            oracle={"kind": "text", "value": str(row["row"]["result"])}, domain="public-synthetic-train-split",
            note="MathCaptcha10k labeled train split; potential prior training overlap, not held-out accuracy.")
    initial = list(CASES)
    for code, ids in ((1017, ("geetest", "bilibili")), (1023, ("geetest", "bilibili")),
                      (1026, ("geetest", "bilibili"))):
        for key in ids:
            source = next(c for c in initial if c["id"] == f"{code}_{key}")
            c = json.loads(json.dumps(source))
            c["id"] += "_data_uri"
            c["input_encoding"] = "data-uri"
            c["domain"] = "diagnostic-real"
            c["note"] += " Data URI transport control; same pixels, no retraining."
            CASES.append(c)
    (BASE / "cases.json").write_text(json.dumps({"schema_version": 1, "cases": CASES}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"cases": len(CASES), "types": sorted({c["type"] for c in CASES})}))


if __name__ == "__main__":
    main()
