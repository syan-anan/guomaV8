"""Create deterministic labeled OCR smoke images, not an accuracy benchmark."""
import argparse
import hashlib
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tests/fixtures/synthetic_ocr"
FONT_CANDIDATES = (
    Path("C:/Windows/Fonts/arialbd.ttf"), Path("C:/Windows/Fonts/segoeuib.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf"),
)


def font(size, bold):
    paths = FONT_CANDIDATES if bold else tuple(reversed(FONT_CANDIDATES))
    for path in paths:
        if path.is_file():
            try:
                return ImageFont.truetype(str(path), size)
            except OSError:
                pass
    return ImageFont.load_default(size=size)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.count <= 20:
        parser.error("--count must be between 1 and 20")
    if (OUT / "cases.json").exists() and not args.replace:
        parser.error("fixed cases already exist; --replace regenerates images and removes baseline annotations")
    randomizer = random.Random(args.seed)
    fonts = [font(40 + index % 4 * 3, index % 2 == 0) for index in range(args.count)]
    cases = []
    OUT.mkdir(parents=True, exist_ok=True)
    for index in range(args.count):
        answer = f"{(args.seed + index * 7919) % 1_000_000:06d}"
        image = Image.new("RGB", (224, 80), (249, 249, 249))
        draw = ImageDraw.Draw(image)
        chosen = fonts[index]
        box = draw.textbbox((0, 0), answer, font=chosen, stroke_width=1)
        x = (image.width - (box[2] - box[0])) // 2 - box[0]
        y = (image.height - (box[3] - box[1])) // 2 - box[1]
        draw.text((x, y), answer, font=chosen, fill=(20 + index % 12, 24, 32),
                  stroke_width=1, stroke_fill=(20 + index % 12, 24, 32))
        if index % 2:
            for _ in range(5):
                x1, y1 = randomizer.randrange(224), randomizer.randrange(80)
                x2 = min(223, x1 + randomizer.randrange(6, 28))
                y2 = min(79, max(0, y1 + randomizer.randrange(-3, 4)))
                draw.line((x1, y1, x2, y2), fill=(226, 228, 231), width=1)
        target = OUT / f"ocr_{index + 1:02d}.png"
        image.save(target, optimize=True)
        cases.append({"type": 1002, "image": target.name, "answer": answer,
                      "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                      "generated": True, "accuracy_claim": False})
    manifest = {"schema_version": 1, "kind": "synthetic_smoke_not_real_accuracy",
                "seed": args.seed,
                "font_families": sorted({str(path) for path in FONT_CANDIDATES if path.is_file()}),
                "cases": cases}
    (OUT / "cases.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + chr(10), encoding="utf-8")
    print(json.dumps({"root": str(OUT), "cases": len(cases),
                      "claim": "synthetic smoke only"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
