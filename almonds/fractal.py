"""The Fractal set: Fractal, Turbulence and Cell noise, with distortion, a remap (low, high, bias) and invert.

Same backends as almonds.almond: the numpy one below and the Blender nodes in almonds.blender.

    from almonds import fractal
    v = fractal.evaluate(points, type="turbulence", octaves=5, distort=1.5, distort_scale=0.4)

How it works:

- Gradient noise: 4D, a 512-entry permutation and 512 4D unit gradients, both drawn from the C library rand()
  LCG (s = 214013 s + 2531011) seeded with 548485: rand() % 1024 mapped to [-1, 1) with rejection, normalised and
  stored as int16, read back as (2g + 1) / 65535. Hash perm[perm[perm[X] + Y] + Z] + W, smoothstep fade,
  coordinates folded into [0, 2048].
- Fractal: sum of n(p l^i) / g^i over the octaves (l = lacunarity, g = gain; time scales with the octave too),
  0.5 + 0.5 sum. Turbulence: the same with |n|, not remapped. Distortion: before each octave the point moves by
  distort x (n(q), n(q + 3.33), n(q + 7.77)), q = (p + 0.5) x distort_scale.
- Cell: Worley F1 (Euclidean distance) over the 27 cells around the point, one feature per cell at cell + 0.5 - u,
  u from the integer hash 1619 X + 31337 Y + 6971 Z (+ 1013 per axis), the libnoise value-noise hash. Octaves,
  gain and distortion do not apply.
- The output: the value remapped (low, high, then Schlick's bias), clamped to [0, 1] and inverted if asked.
"""
import numpy as np

from . import almond as AL

KEY = "fractal"                         # the table key (node backend: one table image for the whole set)
CELLS = 128                             # node backend: the Cell hash as a lookup over 128^3 cells around the origin
TYPES = {"cell": 0, "fractal": 2, "turbulence": 3}
KEYS = list(TYPES)
f32 = np.float32


# ------------------------------------------------------------------ tables
class _Rand:
    """The C library rand() sequence."""

    def __init__(self, seed):
        self.s = seed & 0xFFFFFFFF

    def __call__(self):
        self.s = (self.s * 214013 + 2531011) & 0xFFFFFFFF
        return (self.s >> 16) & 0x7FFF


class Tables:
    """The set's noise tables, laid out like almond.Tables so the node backend can pack them: perm and grad4
    repeated to 2048 entries (indexed modulo 512)."""
    _cache = None

    def __init__(self):
        r = _Rand(548485)
        perm = list(range(512))
        grad = np.zeros((512, 4), np.float32)
        for i in range(512):
            while True:
                v = np.array([(r() % 1024) - 512 for _ in range(4)], np.float32) * f32(0.001953125)
                l2 = f32(np.sum(v * v, dtype=np.float32))
                if not l2 > 1.0:
                    break
            grad[i] = np.trunc(f32(32767.5) * (v / np.sqrt(l2)))
        for k in range(511, 0, -1):
            j = r() % 512
            perm[k], perm[j] = perm[j], perm[k]
        self.perm = np.tile(np.array(perm, np.float32), 4)
        g = grad * f32(0.000030518044) + f32(0.000015258789)
        self.grad4 = np.tile(g.astype(np.float32), (4, 1))
        self.grad3 = np.zeros((2048, 3), np.float32)
        self.rand = np.zeros((1, 4), np.float32)
        self.sparse = np.zeros((1, 5), np.float32)
        self.seed = KEY

    @classmethod
    def of(cls, key=KEY):
        if cls._cache is None:
            cls._cache = cls()
        return cls._cache


def cell_hash(n):
    """The libnoise integer value-noise hash, on int64 arrays: a value in [0, 2^31)."""
    n = np.asarray(n, np.int64) & 0x7FFFFFFF
    n = (n ^ (n >> 13)) & 0xFFFFFFFF
    return ((n * ((60493 * n * n + 19990303) & 0xFFFFFFFF) + 1376312589) & 0x7FFFFFFF).astype(np.float32)


def cell_offsets(X, Y, Z):
    """u (three float32 values in [0, 1)) of the feature of the cell (X, Y, Z), integer arrays."""
    n = (1619 * np.asarray(X, np.int64) + 31337 * np.asarray(Y, np.int64) + 6971 * np.asarray(Z, np.int64)) & 0xFFFFFFFF
    k = f32(4.656613e-10)
    return cell_hash(n) * k, cell_hash(n + 1013) * k, cell_hash(n + 2026) * k


def cell_image_rows():
    """Node backend: (CELLS^3 / 2048, 2048, 4) float32, the feature offsets of the cells X, Y, Z in
    [-CELLS/2, CELLS/2), index (X + CELLS/2) + CELLS (Y + CELLS/2) + CELLS^2 (Z + CELLS/2)."""
    h = CELLS // 2
    i = np.arange(CELLS ** 3)
    X, Y, Z = i % CELLS - h, (i // CELLS) % CELLS - h, i // (CELLS * CELLS) - h
    ux, uy, uz = cell_offsets(X, Y, Z)
    rows = np.zeros((CELLS ** 3, 4), np.float32)
    rows[:, 0], rows[:, 1], rows[:, 2] = ux, uy, uz
    return rows.reshape(-1, 2048, 4)


# ------------------------------------------------------------------ noise
def fold(B, v):
    """Coordinate folding: values above 2048 lose whole 2048s, negative ones gain whole 512s."""
    if AL.const(v):
        v = f32(v)
        if v < 0.0:
            return float(f32(512.0) + (f32(512.0) * f32(np.floor(v * f32(-0.001953125))) + v))
        if v > 2048.0:
            return float(v - f32(np.floor(v * f32(0.00048828125))) * f32(2048.0))
        return float(v)
    neg = 512.0 + (512.0 * B.floor(v * -0.001953125) + v)
    big = v - B.floor(v * 0.00048828125) * 2048.0
    return B.where(B.lt(v, 0.0), neg, B.where(B.gt(v, 2048.0), big, v))


def smooth(t):
    return (t * t) * (3.0 - (t + t))


def gnoise(B, T, x, y, z, w):
    """The 4D gradient noise (a shared node group in the node backend)."""
    return B.group("fractal_gnoise", T, _gnoise, x, y, z, w)


def _gnoise(B, T, x, y, z, w):
    p = [fold(B, c) for c in (x, y, z, w)]
    I = [B.floor(c) if not AL.const(c) else float(np.floor(c)) for c in p]
    f = [c - i for c, i in zip(p, I)]
    s = [smooth(t) for t in f]
    X, Y, Z, W = I
    c = {}
    for dx in (0, 1):
        a = B.perm(T, B.mod(X + dx, 512.0) if not AL.const(X) else float((int(X) + dx) % 512))
        for dy in (0, 1):
            b = B.perm(T, B.mod(a + Y + dy, 512.0))
            for dz in (0, 1):
                h = B.perm(T, B.mod(b + Z + dz, 512.0))
                for dw in (0, 1):
                    g = B.grad4(T, B.mod(h + W + dw, 512.0))
                    c[dx, dy, dz, dw] = ((g[0] * (f[0] - dx) + g[1] * (f[1] - dy))
                                         + (g[2] * (f[2] - dz) + g[3] * (f[3] - dw)))

    def lerp(a, b, t):
        return a + t * (b - a)

    def zw(dx, dy):
        return lerp(lerp(c[dx, dy, 0, 0], c[dx, dy, 1, 0], s[2]), lerp(c[dx, dy, 0, 1], c[dx, dy, 1, 1], s[2]), s[3])
    return lerp(lerp(zw(0, 0), zw(1, 0), s[0]), lerp(zw(0, 1), zw(1, 1), s[0]), s[1])


def _cell(B, T, x, y, z, X, Y, Z):
    """Squared distance to the feature of cell (X, Y, Z)."""
    if hasattr(B, "fractal_cell"):
        ux, uy, uz = B.fractal_cell(T, X, Y, Z)
    else:
        ux, uy, uz = cell_offsets(np.asarray(X).astype(np.int64), np.asarray(Y).astype(np.int64),
                                  np.asarray(Z).astype(np.int64))
    dx, dy, dz = (X + 0.5) - (ux + x), (Y + 0.5) - (uy + y), (Z + 0.5) - (uz + z)
    return (dz * dz + dx * dx) + dy * dy


def cell(B, T, x, y, z):
    """Cell: the distance to the nearest feature (F1)."""
    C = [B.floor(c + 0.5) if not AL.const(c) else float(np.floor(c + 0.5)) for c in (x, y, z)]
    best = None
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                d = B.group("fractal_cell", T, _cell, x, y, z, C[0] + dx, C[1] + dy, C[2] + dz)
                best = d if best is None else B.min(best, d)
    return B.sqrt(best)


def fractal(B, T, x, y, z, w, prm, absolute):
    """Fractal (absolute False) or Turbulence (True), with distortion."""
    octaves = int(prm["octaves"])
    freq, gain = AL.number(prm["lacunarity"]), AL.number(prm["gain"])
    distort, dscale = AL.number(prm["distort"]), AL.number(prm["distort_scale"])
    amp, s = 1.0, 0.0
    for _ in range(octaves):
        px, py, pz = x, y, z
        if not (AL.const(distort) and distort == 0.0):
            q = [(c + 0.5) * dscale for c in (x, y, z)]
            n1 = gnoise(B, T, q[0], q[1], q[2], w)
            n2 = gnoise(B, T, q[0] + 3.33, q[1] + 3.33, q[2] + 3.33, w)
            n3 = gnoise(B, T, q[0] + 7.77, q[1] + 7.77, q[2] + 7.77, w)
            px, py, pz = x + distort * n1, y + distort * n2, z + distort * n3
        n = gnoise(B, T, px, py, pz, w)
        s = s + (B.abs(n) if absolute else n) / amp
        x, y, z, w = x * freq, y * freq, z * freq, w * freq
        amp = amp * gain
    return s if absolute else s * 0.5 + 0.5


def noise(B, x, y, z, prm, t=0.0):
    """The raw value before the remap, at noise-space (x, y, z) and time t (the fourth axis)."""
    T = B.tables(KEY) if hasattr(B, "tables") else Tables.of()
    kind = int(prm["type"])
    if kind == 0:
        return cell(B, T, x, y, z)
    return fractal(B, T, x, y, z, t, prm, kind == 3)


def post(B, v, prm):
    """Remap (low, high, Schlick's bias), clamp to [0, 1], invert: the output factor."""
    lo, hi, bias = AL.number(prm["low"]), AL.number(prm["high"]), AL.number(prm["bias"])
    span = hi - lo
    if AL.const(span):
        if span != 0.0:
            v = (v - lo) / span
    else:
        v = B.where(B.gt(B.abs(span), 0.0), (v - lo) / span, v)
    inside = B.and_(B.ge(v, 0.0), B.le(v, 1.0))
    v = B.where(inside, v / ((1.0 - v) * (1.0 / bias - 2.0) + 1.0), v)
    v = B.min(1.0, B.max(v, 0.0))
    return 1.0 - v if prm.get("invert") else v


def node(B, x, y, z, prm, t=0.0):
    return post(B, noise(B, x, y, z, prm, t), prm)


# ------------------------------------------------------------------ settings
DEFAULTS = {"type": "fractal", "octaves": 3, "gain": 2.0, "lacunarity": 2.0, "distort": 0.0, "distort_scale": 0.0,
            "low": 0.0, "high": 1.0, "bias": 0.5, "invert": False, "time": 0.0}
STRUCTURAL = ("type", "octaves", "invert")


def params(prm=None, **kw):
    """Every setting, complete, from a dict and / or keywords (keywords win). The type becomes its internal number."""
    given = dict(prm or {}, **kw)
    unknown = sorted(k for k in given if k not in DEFAULTS and not k.startswith("_"))
    if unknown:
        raise ValueError("unknown settings: %s; known: %s" % (", ".join(unknown), ", ".join(DEFAULTS)))
    p = dict(DEFAULTS, **given)
    t = p["type"]
    if isinstance(t, str):
        if t.strip().lower() not in TYPES:
            raise ValueError("unknown fractal type %r; known: %s" % (t, ", ".join(KEYS)))
        p["type"] = TYPES[t.strip().lower()]
    elif int(t) not in TYPES.values():
        raise ValueError("unknown fractal type number %r" % t)
    p["type"] = int(p["type"])
    p["octaves"] = int(round(float(p["octaves"])))
    p["invert"] = bool(p["invert"])
    return p


def evaluate(points, prm=None, output="factor", **kw):
    """The noise at N points with numpy (points: N x 3 noise-space positions); output "factor" (after the remap and
    invert) or "noise" (before)."""
    prm = params(prm, **kw)
    q = np.asarray(points, np.float32)
    B = AL.Numpy()
    with np.errstate(all="ignore"):
        x, y, z = q[:, 0], q[:, 1], q[:, 2]
        raw = np.asarray(noise(B, x, y, z, prm, float(prm["time"])), np.float64) + 0 * x
        if output == "noise":
            return raw
        return np.asarray(post(B, raw.astype(np.float32), prm), np.float64) + 0 * x
