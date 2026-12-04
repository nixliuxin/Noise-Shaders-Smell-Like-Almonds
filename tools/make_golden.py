"""Write the reference values tests/test_golden.py checks: every type of every set under a few settings, at 256
fixed points. Run it after a deliberate change to the noise, and review the change before committing the data.

    python tools/make_golden.py [out dir, default tests/data]
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from almonds import almond, classic, fractal  # noqa: E402

POINTS = np.random.default_rng(2026).random((256, 3)) * 6.0 - 3.0

ALMOND = {
    "r1": {"profile": "render", "seed": 7, "octaves": 5.0},
    "r2": {"profile": "render", "seed": 123, "octaves": 3.3, "lacunarity": 2.3, "gain": 0.4, "exponent": 1.5,
           "absolute": True, "time": 0.6, "cycles": 3.0, "low_clip": 0.1, "high_clip": 0.9, "brightness": 0.1,
           "contrast": 0.2},
    "s1": {"profile": "shader", "seed": 7, "octaves": 4.0, "time": 0.37},
    "s2": {"profile": "shader", "seed": 7, "octaves": 4.0, "dims": 2, "radius": 0.2},
    "s3": {"profile": "shader", "seed": 5, "octaves": 6.5, "radius": 0.1, "absolute": True, "lacunarity": 2.2,
           "gain": 0.45, "exponent": 3.0, "time": 1.7},
}
FRACTAL = {
    "f1": {},
    "f2": {"octaves": 5, "gain": 1.5, "lacunarity": 2.5, "distort": 1.5, "distort_scale": 0.4, "low": 0.1,
           "high": 0.9, "bias": 0.3, "invert": True, "time": 0.4},
}
CLASSIC = {
    "c1": {"octaves": 3.0, "radius": 0.0, "time": 0.37},
    "c2": {"octaves": 5.5, "radius": 0.25, "absolute": True, "lacunarity": 2.3, "gain": 0.6, "time": 1.2},
}


def save(out, name, cases, values, points):
    arrays = {"points": points, "cases": np.array(json.dumps(cases))}
    arrays.update({c["name"]: v for c, v in zip(cases, values)})
    np.savez_compressed(out / f"{name}.npz", **arrays)
    print(name, len(cases), "cases")


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    pts32 = POINTS.astype(np.float32)

    cases, values = [], []
    for key in almond.KEYS:
        for sname, s in ALMOND.items():
            prm = dict(s, type=key)
            if not almond.supported(almond.params(prm)):
                continue
            output = "factor" if s["profile"] == "render" else "noise"
            cases.append({"name": f"{key}/{sname}", "params": prm, "output": output})
            values.append(almond.evaluate(pts32, prm, output=output).astype(np.float32))
    save(out, "almond", cases, values, pts32)

    cases, values = [], []
    for key in fractal.KEYS:
        for sname, s in FRACTAL.items():
            prm = dict(s, type=key)
            cases.append({"name": f"{key}/{sname}", "params": prm, "output": "factor"})
            values.append(fractal.evaluate(pts32, prm).astype(np.float32))
    save(out, "fractal", cases, values, pts32)

    cases, values = [], []
    for key in classic.KEYS:
        for seed in (665, 7):
            for dims in (3, 2):
                for sname, s in CLASSIC.items():
                    prm = dict(s, type=key, seed=seed, dims=dims)
                    cases.append({"name": f"{key}/{seed}/{dims}d/{sname}", "params": prm})
                    values.append(classic.evaluate(POINTS, prm))
    save(out, "classic", cases, values, POINTS)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "tests" / "data")
