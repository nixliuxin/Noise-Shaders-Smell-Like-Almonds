"""Render the README images, each in a dark and a light version, from this repo's code.

    python tools/readme_art.py [--fonts DIR] [--out docs]

banner-*.jpg   the title over a field of Sema, 1280 x 640 (also the GitHub social preview size)
types-*.jpg    every Almond type and the three Fractal types, one tile each

The type uses PP Editorial New, PP Model Sans and PP Model Mono, which are not part of the repo; pass the folder
that holds them.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from almonds import almond, fractal  # noqa: E402
from almonds.names import TITLES  # noqa: E402

# ------------------------------------------------------------------ tokens
# bg is GitHub's own page colour in each theme, so the images sit on the README page without a visible edge
THEMES = {
    "dark": {"bg": (13, 17, 23), "fg": (232, 230, 225), "dim": (139, 143, 150)},
    "light": {"bg": (255, 255, 255), "fg": (24, 24, 24), "dim": (110, 114, 120)},
}
FONTS = {"display": "PPEditorialNew-Ultralight.otf", "display_italic": "PPEditorialNew-UltralightItalic.otf",
         "sans": "PPModelSans-Light.otf", "label": "PPModelSans-Medium.otf", "mono": "PPModelMono-Light.otf"}
WIDTH = 1340
MARGIN = 40
GAP = 12                          # between gallery tiles
LABEL = 34                        # height of the label row under a tile
LABEL_SIZE = 16
SEED = 7

# noise units across a tile, where a type reads better wider than the default 2.5
SPAN = {"box": 7, "cell": 8, "mod": 8, "noise": 5, "vl": 4, "cell_voronoi": 3.5, "sparse": 7}
FRACTAL = [("fractal", "Fractal", 4), ("turbulence", "Fractal Turbulence", 4), ("cell", "Fractal Cell", 6)]


def font(fonts, role, size):
    return ImageFont.truetype(str(Path(fonts) / FONTS[role]), size)


def plane(w, h, span, z=0.37, ss=1):
    """Points of an image w x h (supersampled ss x ss) spanning `span` noise units across."""
    u = (np.arange(w * ss) + 0.5) / (w * ss) * span
    v = (np.arange(h * ss) + 0.5) / (w * ss) * span
    x, y = np.meshgrid(u, v[::-1])
    return np.stack([x.ravel(), y.ravel(), np.full(x.size, z)], axis=1)


def stretch(v):
    lo, hi = np.percentile(v, (1, 99))
    return np.clip((v - lo) / max(hi - lo, 1e-6), 0.0, 1.0)


def gray(v):
    return Image.fromarray((np.clip(v, 0.0, 1.0) * 255 + 0.5).astype(np.uint8))


def mix(theme, a):
    """bg where a = 0, fg where a = 1."""
    bg, fg = np.array(theme["bg"], float), np.array(theme["fg"], float)
    return Image.fromarray((bg + (fg - bg) * a[..., None] + 0.5).astype(np.uint8))


def save(img, path):
    img.convert("RGB").save(path, quality=90, optimize=True, progressive=True)
    print(path, img.size)


# ------------------------------------------------------------------ banner
def banner_field(w, h, ss=2):
    v = almond.evaluate(plane(w, h, 7.0, ss=ss), type="sema", seed=11, octaves=3).reshape(h * ss, w * ss)
    v = np.asarray(gray(stretch(v)).resize((w, h), Image.LANCZOS), float) / 255
    x = np.linspace(0.0, 1.0, w)[None, :]
    t = np.clip((x - 0.57) / (0.92 - 0.57), 0.0, 1.0)
    return v * (t * t * (3 - 2 * t)) * 0.92


def banner(theme, fonts, field):
    """The repo's title as a two-tier lockup, "Noise Shaders" over "Smells Like Almonds", the description under it and
    the footer on the bottom margin."""
    w, h = field.shape[1], field.shape[0]
    img = mix(theme, field)
    d = ImageDraw.Draw(img)
    m, big, second, sub = 72, 120, 72, 27
    d.text((m - 6, 252), "Noise Shaders", fill=theme["fg"], font=font(fonts, "display", big), anchor="ls")
    d.text((m - 2, 252 + 90), "Smells Like Almonds", fill=theme["fg"], font=font(fonts, "display_italic", second),
           anchor="ls")
    d.text((m, 446), "A complete set of procedural noise shaders,", fill=theme["fg"], font=font(fonts, "sans", sub),
           anchor="ls")
    d.text((m, 446 + 37), "inspired by Cinema 4D and Redshift.", fill=theme["fg"], font=font(fonts, "sans", sub),
           anchor="ls")
    d.text((m, h - m), "Buya / Hama / Ober / Poxo / Sema / Zada / and 30 more", fill=theme["dim"],
           font=font(fonts, "mono", 17), anchor="ls")
    return img


# ------------------------------------------------------------------ gallery
def gallery_tiles(size):
    for key in almond.KEYS:
        v = almond.evaluate(plane(size, size, SPAN.get(key, 2.5)), type=key, seed=SEED, octaves=5)
        yield TITLES[key], stretch(v.reshape(size, size))
    for key, title, span in FRACTAL:
        v = fractal.evaluate(plane(size, size, span), type=key, octaves=5).reshape(size, size)
        yield title, stretch(v)


def gallery(theme, fonts, tiles, cols=6):
    size = tiles[0][1].shape[0]
    rows = -(-len(tiles) // cols)
    h = MARGIN * 2 + rows * (size + LABEL) + (rows - 1) * GAP
    img = Image.new("RGB", (WIDTH, h), theme["bg"])
    d = ImageDraw.Draw(img)
    f = font(fonts, "label", LABEL_SIZE)
    for i, (name, v) in enumerate(tiles):
        r, c = divmod(i, cols)
        x0, y0 = MARGIN + c * (size + GAP), MARGIN + r * (size + LABEL + GAP)
        img.paste(gray(v), (x0, y0))
        d.text((x0, y0 + size + 10), name, fill=theme["dim"], font=f)
    return img


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fonts", default=str(Path.home() / "AppData/Local/Microsoft/Windows/Fonts/FontBase"))
    ap.add_argument("--out", default=str(ROOT / "docs"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(exist_ok=True)

    field = banner_field(1280, 640)
    size = (WIDTH - 2 * MARGIN - 5 * GAP) // 6
    tiles = list(gallery_tiles(size))
    for name, theme in THEMES.items():
        save(banner(theme, a.fonts, field), out / f"banner-{name}.jpg")
        save(gallery(theme, a.fonts, tiles), out / f"types-{name}.jpg")


if __name__ == "__main__":
    main(sys.argv[1:])
