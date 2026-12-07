"""Side-by-side sheets: for each sample, the same crop from the original (plain bilinear
enlargement) and from every run, at 2x."""
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).parent
CROP = 360  # output pixels shown per panel
BG = (85, 85, 85)


def panels(sample, runs):
    src = Image.open(ROOT / "samples" / sample).convert("RGBA")
    w, h = src.size
    size = min(CROP, w * 2, h * 2)
    # the middle, or a busier spot for ground blocks (their seams meet in the middle)
    cx, cy = (w, h) if not sample.startswith("ground-") else (int(w * 0.7), int(h * 0.7))
    box = (max(0, cx - size // 2), max(0, cy - size // 2))
    box = (min(box[0], w * 2 - size), min(box[1], h * 2 - size))
    box = (*box, box[0] + size, box[1] + size)
    out = [("original", src.resize((w * 2, h * 2), Image.BILINEAR).crop(box))]
    for run in runs:
        p = ROOT / "out" / run / sample
        if p.exists():
            out.append((run, Image.open(p).convert("RGBA").crop(box)))
    return out


def sheet(sample, runs, scale):
    ps = panels(sample, runs)
    size = ps[0][1].size[0] * scale
    font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 15)
    cols = min(len(ps), 4)
    rows = (len(ps) + cols - 1) // cols
    img = Image.new("RGB", (cols * (size + 8) + 8, rows * (size + 30) + 8), BG)
    d = ImageDraw.Draw(img)
    for i, (name, p) in enumerate(ps):
        x, y = 8 + (i % cols) * (size + 8), 8 + (i // cols) * (size + 30)
        tile = Image.new("RGBA", p.size, BG + (255,))
        tile.alpha_composite(p)
        img.paste(tile.convert("RGB").resize((size, size), Image.NEAREST), (x, y + 22))
        d.text((x, y + 2), name, fill=(240, 240, 240), font=font)
    return img


if __name__ == "__main__":
    runs = sys.argv[1:]
    dest = ROOT / "sheets"
    dest.mkdir(exist_ok=True)
    for path in sorted((ROOT / "samples").glob("*.png")):
        small = Image.open(path).size[0] <= 128
        sheet(path.name, runs, 3 if small else 1).save(dest / path.name)
