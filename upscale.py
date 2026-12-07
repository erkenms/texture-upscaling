"""Runs each candidate over samples/ and writes out/<run>/<image>.png at twice the
original size, with how long each run took."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import spandrel
import torch
from PIL import Image

ROOT = Path(__file__).parent
DEVICE = torch.device("mps")
TILE, OVERLAP = 256, 24

# name: (upscaler, optional 1x clean-up run first)
RUNS = {
    "x4plus": ("RealESRGAN_x4plus.pth", None),
    "x2plus": ("RealESRGAN_x2plus.pth", None),
    "ultrasharp-v2": ("4x-UltraSharpV2.safetensors", None),
    "texture-dat2": ("4xTextureDAT2_otf.safetensors", None),
    "nomos2-dat2": ("4xNomos2_hq_dat2.pth", None),
    "nomos2-plksr": ("4xNomos2_realplksr_dysample.pth", None),
    "gameai2": ("4x-GameAI-2-0.pth", None),
    "gameai2+bc1": ("4x-GameAI-2-0.pth", "1x-BC1-smooth2.pth"),
    "gameai2+dxt": ("4x-GameAI-2-0.pth", "1x-DXTDecompressor-Source-V3.pth"),
    "nomos2-dat2+bc1": ("4xNomos2_hq_dat2.pth", "1x-BC1-smooth2.pth"),
    "nomos2-plksr+bc1": ("4xNomos2_realplksr_dysample.pth", "1x-BC1-smooth2.pth"),
}


def load(name):
    m = spandrel.ModelLoader(device=DEVICE).load_from_file(str(ROOT / "models" / name))
    m.model.eval()
    if m.supports_half:
        m.model.half()
    return m


def bleed(rgba):
    """Fills transparent texels with their visible neighbours' colour, so the model never sees the black behind cut-outs."""
    rgb = rgba[..., :3].astype(np.float32)
    known = rgba[..., 3] > 0
    for _ in range(8):
        if known.all():
            break
        acc = np.zeros_like(rgb)
        n = np.zeros(known.shape, np.float32)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                k = np.roll(np.roll(known, dy, 0), dx, 1)
                c = np.roll(np.roll(rgb, dy, 0), dx, 1)
                acc += c * k[..., None]
                n += k
        fill = (~known) & (n > 0)
        rgb[fill] = acc[fill] / n[fill][:, None]
        known = known | fill
    return rgb


@torch.inference_mode()
def run(model, rgb):
    """rgb: HxWx3 float 0..255 -> (H*s)x(W*s)x3, in overlapping tiles blended linearly."""
    s = model.scale
    h, w, _ = rgb.shape
    x = torch.from_numpy(rgb / 255.0).permute(2, 0, 1)[None].float().to(DEVICE)
    out = torch.zeros(1, 3, h * s, w * s, device=DEVICE)
    weight = torch.zeros(1, 1, h * s, w * s, device=DEVICE)
    step = TILE - OVERLAP
    ys = list(range(0, max(h - TILE, 0) + 1, step)) or [0]
    xs = list(range(0, max(w - TILE, 0) + 1, step)) or [0]
    if ys[-1] + TILE < h:
        ys.append(h - TILE)
    if xs[-1] + TILE < w:
        xs.append(w - TILE)
    for y0 in ys:
        for x0 in xs:
            th, tw = min(TILE, h), min(TILE, w)
            tile = x[..., y0:y0 + th, x0:x0 + tw]
            half = next(model.model.parameters()).dtype == torch.float16
            r = model(tile.half() if half else tile).float().clamp(0, 1)
            ramp_y = torch.ones(th * s, device=DEVICE)
            ramp_x = torch.ones(tw * s, device=DEVICE)
            o = OVERLAP * s
            if th == TILE and h > TILE:
                ramp_y[:o] = torch.linspace(0, 1, o, device=DEVICE) if y0 > 0 else 1
                ramp_y[-o:] = torch.linspace(1, 0, o, device=DEVICE) if y0 + th < h else 1
            if tw == TILE and w > TILE:
                ramp_x[:o] = torch.linspace(0, 1, o, device=DEVICE) if x0 > 0 else 1
                ramp_x[-o:] = torch.linspace(1, 0, o, device=DEVICE) if x0 + tw < w else 1
            wgt = (ramp_y[:, None] * ramp_x[None, :]).clamp(min=1e-4)[None, None]
            out[..., y0 * s:(y0 + th) * s, x0 * s:(x0 + tw) * s] += r * wgt
            weight[..., y0 * s:(y0 + th) * s, x0 * s:(x0 + tw) * s] += wgt
    out = out / weight
    torch.mps.synchronize()
    return (out[0].permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255)


def main():
    names = sys.argv[1:] or list(RUNS)
    images = sorted((ROOT / "samples").glob("*.png"))
    times = json.loads((ROOT / "times.json").read_text()) if (ROOT / "times.json").exists() else {}
    for name in names:
        upscaler, cleanup = RUNS[name]
        up = load(upscaler)
        pre = load(cleanup) if cleanup else None
        dest = ROOT / "out" / name
        dest.mkdir(parents=True, exist_ok=True)
        run(up, np.zeros((64, 64, 3), np.float32))  # warm-up
        spent = 0.0
        for path in images:
            src = np.array(Image.open(path).convert("RGBA"))
            h, w = src.shape[:2]
            rgb = bleed(src)
            t = time.time()
            if pre:
                rgb = run(pre, rgb)
            big = run(up, rgb)
            spent += time.time() - t
            img = Image.fromarray(big.round().astype(np.uint8)).resize((w * 2, h * 2), Image.LANCZOS)
            alpha = Image.fromarray(src[..., 3]).resize((w * 2, h * 2), Image.BICUBIC)
            img.putalpha(alpha)
            img.save(dest / path.name)
        times[name] = round(spent, 1)
        print(f"{name}: {spent:.1f} s for {len(images)} images", flush=True)
        (ROOT / "times.json").write_text(json.dumps(times, indent=1))


if __name__ == "__main__":
    main()
