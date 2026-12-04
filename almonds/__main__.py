"""Render a plane slice of a noise as an image.

    python -m almonds hama.png --type hama --seed 3 --size 1024 --span 4
    python -m almonds slice.npy --set fractal --type turbulence --octaves 5 --distort 1.5 --distort_scale 0.4

Any other --name value pair is a setting of the set. A PNG is 16-bit grey; an .npy holds the float values.
"""
import argparse
import sys

import numpy as np

from . import SETS


def plane(size, span, z):
    """Pixel centres of a size x size image covering span noise units on the plane z (row 0 at the top)."""
    j, i = np.mgrid[:size, :size]
    x = -span / 2 + (i + 0.5) * span / size
    y = span / 2 - (j + 0.5) * span / size
    return np.stack([x.ravel(), y.ravel(), np.full(size * size, z)], 1)


def value(s):
    if s.lower() in ("true", "false"):
        return s.lower() == "true"
    for cast in (int, float):
        try:
            return cast(s)
        except ValueError:
            pass
    return s


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m almonds", description="Render a plane slice of a noise.")
    ap.add_argument("out", help="a .png (16-bit grey) or .npy file")
    ap.add_argument("--set", default="almond", choices=list(SETS))
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--span", type=float, default=2.5, help="noise units across the image")
    ap.add_argument("--z", type=float, default=0.0, help="the plane's position on the third axis")
    a, rest = ap.parse_known_args(argv)
    settings, k = {}, 0
    while k < len(rest):
        if not rest[k].startswith("--"):
            ap.error("unexpected argument %r" % rest[k])
        name = rest[k][2:].replace("-", "_")
        if k + 1 < len(rest) and not rest[k + 1].startswith("--"):
            settings[name], k = value(rest[k + 1]), k + 2
        else:
            settings[name], k = True, k + 1
    v = SETS[a.set].evaluate(plane(a.size, a.span, a.z), settings).reshape(a.size, a.size)
    if a.out.endswith(".npy"):
        np.save(a.out, v.astype(np.float32))
    else:
        from PIL import Image
        Image.fromarray((np.clip(v, 0.0, 1.0) * 65535 + 0.5).astype(np.uint16)).save(a.out)
    print("%s: %d x %d, range %.4f..%.4f" % (a.out, a.size, a.size, v.min(), v.max()))


if __name__ == "__main__":
    main(sys.argv[1:])
