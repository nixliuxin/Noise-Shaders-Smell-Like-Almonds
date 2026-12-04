"""The Almond set: 33 noise types (Buya, Hama, Ober, Poxo, Sema, Zada and the rest), written once against a small
backend interface, so the same code runs on numpy arrays and builds Blender shader nodes (almonds.blender).

    from almonds import almond
    values = almond.evaluate(points, type="ober", seed=123, octaves=3)      # N x 3 noise-space points -> N values
    values = almond.evaluate(points, type="sema", profile="shader", dims=2)

Two profiles: "render" (default) has every type, with time as the fourth axis; "shader" has every type but Sparse
Convolution and Fire, adds 2D entries and a sample radius, and differs in a few constants (Sema, Pezo, Voronoi 3,
Ober).

Points are in noise space; time is the fourth axis (0 for a still noise).

The backend B provides: arithmetic on its values with Python operators, floor, abs, min, max, sqrt, pow
(non-negative base), sin, cos, mod (floored), comparisons returning masks (lt, le, gt, ge), and_, or_,
not_, where(mask, a, b), table lookups (perm, grad3, grad4, rand, impulse) and group(name, tables, fn, *args),
which evaluates fn(B, tables, *args) (the node backend shares one node group per name, seed and constant
arguments). Loop counts depend on octaves, which are constants; lacunarity, gain, cycles, clip, brightness and
contrast may be backend values (wired inputs).
"""
import numpy as np

from .names import NAMES, type_id

OFFSET = 0.3718413          # added to x, y, z (not time) before the lattice
MASK = 1023                 # 2^10 - 1: tables of 1024 entries, perm and gradients repeated to 2048
BIG = 3.4028235e38

# The fixed gradient sets the per-seed tables pick from with perm & 15 / perm & 31.
G16 = ((1, 1, 0), (-1, 1, 0), (1, -1, 0), (-1, -1, 0), (1, 0, 1), (-1, 0, 1), (1, 0, -1), (-1, 0, -1),
       (0, 1, 1), (0, -1, 1), (0, 1, -1), (0, -1, -1), (1, 1, 0), (0, -1, 1), (-1, 1, 0), (0, -1, -1))
G32 = ((1, 1, 1, 0), (-1, 1, 1, 0), (1, -1, 1, 0), (-1, -1, 1, 0), (1, 1, -1, 0), (-1, 1, -1, 0), (1, -1, -1, 0),
       (-1, -1, -1, 0), (1, 1, 0, 1), (-1, 1, 0, 1), (1, -1, 0, 1), (-1, -1, 0, 1), (1, 1, 0, -1), (-1, 1, 0, -1),
       (1, -1, 0, -1), (-1, -1, 0, -1), (1, 0, 1, 1), (-1, 0, 1, 1), (1, 0, -1, 1), (-1, 0, -1, 1), (1, 0, 1, -1),
       (-1, 0, 1, -1), (1, 0, -1, -1), (-1, 0, -1, -1), (0, 1, 1, 1), (0, -1, 1, 1), (0, 1, -1, 1), (0, -1, -1, 1),
       (0, 1, 1, -1), (0, -1, 1, -1), (0, 1, -1, -1), (0, -1, -1, -1))


# ------------------------------------------------------------------ tables from a seed
def gen_perm(seed, power=10):
    """LCG s = (69069 s + 69069) & 0x7FFFFFFF, Fisher-Yates from the top, k = int(float(s * 2^-31) * N) & (N - 1);
    then repeated once."""
    n = 1 << power
    perm = np.arange(n, dtype=np.int64)
    s = (69069 * (seed & 0xFFFFFFFF) + 69069) & 0x7FFFFFFF
    f31, nn = np.float32(4.656613e-10), np.float32(n)
    for j in range(n - 1, 0, -1):
        s = (69069 * s + 69069) & 0x7FFFFFFF
        k = int(np.float32(np.float32(np.float32(s) * f31) * nn)) & (n - 1)
        perm[j], perm[k] = perm[k], perm[j]
    return np.concatenate([perm, perm])


def gen_rand(seed, power=10):
    """LCG s = 69069 s + 1 (uint32), N + 2 entries of 4 floats s * 2^-32; entries N and N + 1 copy 0 and 1."""
    n = (1 << power) + 2
    out = np.empty((n, 4), np.float32)
    s = (69069 * (seed & 0xFFFFFFFF) + 1) & 0xFFFFFFFF
    f32 = np.float32(2.3283064e-10)
    for i in range(n):
        for c in range(4):
            s = (69069 * s + 1) & 0xFFFFFFFF
            out[i, c] = np.float32(np.float32(s) * f32)
    out[n - 2] = out[0]
    out[n - 1] = out[1]
    return out


def gen_sparse(seed, n=1024):
    """Sparse Convolution impulses: from s = 69069 seed + 1, five LCG steps
    s = 69069 s + 1 per impulse; position (s4, s3, s2, s1) * 2^-32, weight s5 * 2^-31 - 1. n x 5 (x, y, z, w,
    weight)."""
    f32_, f31_ = np.float32(2.3283064e-10), np.float32(4.656613e-10)
    s = (69069 * (seed & 0xFFFFFFFF) + 1) & 0xFFFFFFFF
    out = np.empty((n, 5), np.float32)
    for i in range(n):
        st = []
        for _ in range(5):
            s = (69069 * s + 1) & 0xFFFFFFFF
            st.append(s)
        out[i, :4] = [np.float32(np.float32(v) * f32_) for v in (st[3], st[2], st[1], st[0])]
        out[i, 4] = np.float32(np.float32(np.float32(st[4]) * f31_) - np.float32(1.0))
    return out


class Tables:
    """The noise tables of one seed: perm (2048), grad3 (2048 x 3), grad4 (2048 x 4), rand (1026 x 4), and the
    Sparse Convolution impulses (1024 x 5, made on first use)."""
    _cache = {}

    def __init__(self, seed):
        self.seed = int(seed)
        self.perm = gen_perm(self.seed)
        self.grad3 = np.asarray(G16, np.float32)[self.perm & 15]
        self.grad4 = np.asarray(G32, np.float32)[self.perm & 31]
        self.rand = gen_rand(self.seed)
        self._sparse = None

    @property
    def sparse(self):
        if self._sparse is None:
            self._sparse = gen_sparse(self.seed)
        return self._sparse

    @classmethod
    def of(cls, seed):
        seed = int(seed)
        if seed not in cls._cache:
            cls._cache[seed] = cls(seed)
        return cls._cache[seed]


# ------------------------------------------------------------------ numpy backend
class Numpy:
    """Values are float32 arrays (one entry per point) or Python numbers; masks are bool arrays."""

    @staticmethod
    def _i(i):
        return np.asarray(i).astype(np.int64)

    floor = staticmethod(np.floor)
    abs = staticmethod(np.abs)
    sqrt = staticmethod(np.sqrt)
    sin = staticmethod(np.sin)
    cos = staticmethod(np.cos)
    lt = staticmethod(np.less)
    le = staticmethod(np.less_equal)
    gt = staticmethod(np.greater)
    ge = staticmethod(np.greater_equal)

    @staticmethod
    def min(a, b):
        return np.minimum(a, b)

    @staticmethod
    def max(a, b):
        return np.maximum(a, b)

    @staticmethod
    def pow(a, e):
        return np.power(a, e)

    @staticmethod
    def mod(x, n):
        return x - n * np.floor(x / n)

    @staticmethod
    def and_(a, b):
        return np.logical_and(a, b)

    @staticmethod
    def or_(a, b):
        return np.logical_or(a, b)

    @staticmethod
    def not_(a):
        return np.logical_not(a)

    @staticmethod
    def where(m, a, b):
        return np.where(m, a, b).astype(np.float32)

    def perm(self, T, i):
        return T.perm[self._i(i)].astype(np.float32)

    def grad3(self, T, i):
        g = T.grad3[self._i(i)]
        return g[..., 0], g[..., 1], g[..., 2]

    def grad4(self, T, i):
        g = T.grad4[self._i(i)]
        return g[..., 0], g[..., 1], g[..., 2], g[..., 3]

    def rand(self, T, i):
        g = T.rand[self._i(i)]
        return g[..., 0], g[..., 1], g[..., 2], g[..., 3]

    def impulse(self, T, i):
        g = T.sparse[self._i(i)]
        return g[..., 0], g[..., 1], g[..., 2], g[..., 3], g[..., 4]

    def group(self, name, T, fn, *args):
        return fn(self, T, *args)


def const(x):
    return isinstance(x, (int, float, np.floating, np.integer))


# ------------------------------------------------------------------ helpers
def fade(t):
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def lerp(a, b, t):
    return a + t * (b - a)


def clamp01(B, v):
    return B.min(B.max(v, 0.0), 1.0)


def smooth(s):
    return s * s * (3.0 - (s + s))


def ramp(B, x, lo, hi, width):
    """0 below lo, smoothstep of (x - lo) / width up to hi, 1 above."""
    s = (x - lo) / width
    return B.where(B.gt(x, lo), B.where(B.lt(x, hi), smooth(s), 1.0), 0.0)


def finish(B, v, prm):
    """The absolute setting: |2v - 1|."""
    return B.abs(v * 2.0 - 1.0) if prm.get("absolute") else v


def f32(x):
    return float(np.float32(x))


# A point q is [x, y, z, t] (3D entries) or [u, v, t] (2D entries): the spatial axes, then time.
def shift(q, d):
    """q with d added to the spatial axes (d a number, a value, or a tuple of at least that many)."""
    k = len(q) - 1
    d = d if isinstance(d, (tuple, list)) else (d,) * k
    return [q[a] + d[a] for a in range(k)] + [q[-1]]


def scale(q, s):
    return [c * s for c in q[:-1]] + [q[-1]]


def as3d(q, z):
    """A 2D point as the 3D entry some 2D classes call: (u, v, z) with time as the fourth axis."""
    return [q[0], q[1], z, q[2]]


Z2D = float(np.frombuffer(np.int32(1067316150).tobytes(), np.float32)[0])     # 1.234, z of some 2D entries


def radius(prm):
    return float(prm.get("radius", 0.0) or 0.0)


def atten(v, prm):
    """The shader profile's sample radius: the value pulled towards 0.5 when the radius passes 0.5 (the render
    profile has none)."""
    r = radius(prm)
    return min(1.0, 0.5 / r) * (v - 0.5) + 0.5 if r > 0 else v


def lim(octaves, prm, per=0.5):
    """Octaves capped by the sample radius: min(octaves, per / radius)."""
    r = radius(prm)
    return min(octaves, per / r) if r > 0 else octaves


def octave_limit(octaves, prm):
    r = radius(prm)
    cap = 0.5 / r if r > 0 else 20.0
    return min(20.0, max(0.0, cap)) if octaves > cap else octaves


def shader(prm):
    """Whether the settings use the shader profile."""
    return prm.get("profile", "render") == "shader"


def base(B, T, q):
    """The base noise of a point: 4D Improved Perlin for [x, y, z, t], 3D for [u, v, t]."""
    return snoise4(B, T, q) if len(q) == 4 else snoise3(B, T, q[0], q[1], q[2])


# ------------------------------------------------------------------ base noises
def _snoise4(B, T, x, y, z, w):
    """Improved Perlin on 4 axes: x, y, z offset by 0.3718413, w not; gradient
    grad4[W + perm[Z + perm[Y + perm[X + dx] + dy] + dz] + dw], quintic fade, interpolated x, y, z, w."""
    p = (x + OFFSET, y + OFFSET, z + OFFSET, w)
    I = [B.floor(v) if not const(v) else float(np.floor(np.float32(v))) for v in p]
    f = [v - i for v, i in zip(p, I)]
    I = [B.mod(i, 1024.0) if not const(i) else float(int(i) & MASK) for i in I]
    u = [fade(t) for t in f]
    skip_w = const(f[3]) and f[3] == 0.0       # a still noise: the w + 1 layer has weight 0
    layers = {}
    for dx in (0, 1):
        a = B.perm(T, I[0] + dx)
        for dy in (0, 1):
            b = B.perm(T, I[1] + a + dy)
            for dz in (0, 1):
                c = B.perm(T, I[2] + b + dz)
                for dw in ((0,) if skip_w else (0, 1)):
                    g = B.grad4(T, I[3] + c + dw)
                    d = (f[0] - dx, f[1] - dy, f[2] - dz, f[3] - dw)
                    dot = g[0] * d[0] + g[1] * d[1] + g[2] * d[2]
                    if not (const(d[3]) and d[3] == 0.0):
                        dot = dot + g[3] * d[3]
                    layers[dx, dy, dz, dw] = dot

    def at(dy, dz, dw):
        return lerp(layers[0, dy, dz, dw], layers[1, dy, dz, dw], u[0])

    def plane(dz, dw):
        return lerp(at(0, dz, dw), at(1, dz, dw), u[1])

    def vol(dw):
        return lerp(plane(0, dw), plane(1, dw), u[2])
    return vol(0) if skip_w else lerp(vol(0), vol(1), u[3])


def snoise4(B, T, q):
    return B.group("snoise4", T, _snoise4, *q)


def _snoise3(B, T, x, y, z):
    """Improved Perlin on 3 axes: grad3[Z + perm[Y + perm[X + dx] + dy] + dz]."""
    p = (x + OFFSET, y + OFFSET, z + OFFSET)
    I = [B.floor(v) for v in p]
    f = [v - i for v, i in zip(p, I)]
    I = [B.mod(i, 1024.0) for i in I]
    u = [fade(t) for t in f]
    c = {}
    for dx in (0, 1):
        a = B.perm(T, I[0] + dx)
        for dy in (0, 1):
            h = B.perm(T, I[1] + a + dy)
            for dz in (0, 1):
                g = B.grad3(T, I[2] + h + dz)
                c[dx, dy, dz] = g[0] * (f[0] - dx) + g[1] * (f[1] - dy) + g[2] * (f[2] - dz)

    def at(dy, dz):
        return lerp(c[0, dy, dz], c[1, dy, dz], u[0])
    return lerp(lerp(at(0, 0), at(1, 0), u[1]), lerp(at(0, 1), at(1, 1), u[1]), u[2])


def snoise3(B, T, x, y, z):
    return B.group("snoise3", T, _snoise3, x, y, z)


def turb(B, T, q, octaves, absolute):
    """Sum of noise (or |noise|), amplitude halving, every axis (time too) doubling."""
    n = int(octaves)
    amp, s = 1.0, 0.0
    for _ in range(max(n, 0)):
        v = base(B, T, q)
        s = s + amp * (B.abs(v) if absolute else v)
        amp *= 0.5
        q = [c + c for c in q]
    fr = f32(np.float32(octaves) - np.float32(n))
    if fr > 0.0001:
        v = base(B, T, q)
        s = s + fr * amp * (B.abs(v) if absolute else v)
    return s


def number(v):
    """A setting as the noise reads it: a float32 constant, or a backend value (a wired input) as it is."""
    return f32(v) if const(v) else v


def weight(prm, i):
    """FBM / ridged octave weight lacunarity^(-gain * i); lacunarity and gain may be values (wired)."""
    lac, gain = number(prm.get("lacunarity", 2.1)), number(prm.get("gain", 0.5))
    if i == 0:
        return 1.0
    if const(lac) and const(gain):
        return f32(lac ** (-gain * i))
    return prm["_B"].pow(lac, gain * float(-i))


def fbm(B, T, q, octaves, prm):
    """Weighted noise octaves, every axis scaled by the lacunarity, at most 15."""
    lac = number(prm.get("lacunarity", 2.1))
    o = min(15.0, octaves)
    n = int(o)
    s = 0.0
    for i in range(max(n, 0)):
        s = s + base(B, T, q) * weight(prm, i)
        q = [c * lac for c in q]
    fr = f32(np.float32(o) - np.float32(n))
    if fr > 0.0001:
        s = s + fr * base(B, T, q) * weight(prm, n if n > 0 else 0)
    return s


def ridged(B, T, q, octaves, prm, noise):
    """Musgrave ridged multifractal, offset 0.25, threshold 1; noise(B, T, q) is
    the base noise of the points it scales."""
    lac = number(prm.get("lacunarity", 2.1))
    o = min(octaves, 15.0)
    sig = _sq(0.25 - B.abs(noise(B, T, q)))
    s = o * sig if o < 1.0 else sig
    rem, k = o - 1.0, 1
    while rem > 0.0:
        q = [c * lac for c in q]
        w = clamp01(B, sig)
        sig = w * _sq(0.25 - B.abs(noise(B, T, q)))
        if rem < 1.0:
            sig = rem * sig
        s = s + sig * weight(prm, k - 1)
        rem -= 1.0
        k += 1
    return s


def _sq(v):
    return v * v


def base3(B, T, q):
    """The 3D base noise of three components, no time (the ridged parts of Zada and of Ober in the shader profile)."""
    return snoise3(B, T, q[0], q[1], q[2])


# ------------------------------------------------------------------ noise types
# Each takes the point q ([x, y, z, t] or [u, v, t]) and the settings; profile "render" (default) or "shader"
# (with 2D entries and a sample radius).
def perlin(B, T, q, prm):
    """Noise: one octave."""
    return finish(B, atten(base(B, T, q) * 0.5 + 0.5, prm), prm)


def fbm_class(B, T, q, prm):
    """FBM."""
    v = (fbm(B, T, q, octave_limit(prm["octaves"], prm), prm) + 1.75) / 3.5
    return finish(B, clamp01(B, v), prm)


def turbulence(B, T, q, prm):
    """Turbulence: the Absolute switch also goes into the sum."""
    v = (turb(B, T, q, octave_limit(prm["octaves"], prm), prm.get("absolute")) + 1.75) / 3.5
    return finish(B, clamp01(B, v), prm)


def buya(B, T, q, prm):
    """Buya."""
    v = fbm(B, T, q, lim(prm["octaves"], prm), prm) * 0.5
    return finish(B, B.min(1.0, v * v / 0.35), prm)


def box(B, T, q, prm):
    """Box Noise: every spatial axis displaced by noise sampled on that axis alone."""
    k = len(q) - 1
    w = list(q)
    for a in range(k):
        axis = [q[a] if j == a else 0.0 for j in range(k)] + [q[-1]]
        w[a] = q[a] + base(B, T, axis)
    return finish(B, atten(base(B, T, w) * 0.5 + 0.5, prm), prm)


def cranal(B, T, q, prm):
    """Cranal: mean of |noise|^(1/3) over octaves, each shifted by 3; the 2D entry is the 3D one at z = 0."""
    if len(q) == 3:
        q = as3d(q, 0.0)
    o = lim(prm["octaves"], prm)
    n = int(o)
    s = 0.0
    for _ in range(max(n, 0)):
        s = s + B.pow(B.abs(base(B, T, q)), 1.0 / 3.0)
        q = shift(q, 3.0)
    fr = f32(np.float32(o) - np.float32(n))
    if fr > 0.001:
        s = s + fr * B.pow(B.abs(base(B, T, q)), 1.0 / 3.0)
    return finish(B, s * (1.0 / o if o != 0 else 0.0), prm)


def dents(B, T, q, prm):
    """Dents: max over octaves of min(1, |noise(p + i)| / 0.65), then a soft threshold; the 2D entry is the 3D
    one at z = 1.234."""
    if len(q) == 3:
        q = as3d(q, Z2D)
    o = prm["octaves"]
    n = int(o)
    m = 0.0
    for i in range(1, n + 1):
        m = B.max(B.min(1.0, B.abs(base(B, T, shift(q, float(i)))) / 0.65), m)
    fr = f32(np.float32(o) - np.float32(n))
    if fr > 0.001:
        m = B.max(m, fr * B.min(1.0, B.abs(base(B, T, shift(q, float(n + 1)))) / 0.65))
    w = (m - 0.25) / 0.75
    w = B.where(B.lt(w, 0.0), 0.0, B.min(1.0, w))
    return finish(B, m * w, prm)


def mod(B, T, q, prm):  # noqa: A001 - the type's name
    """Mod Noise: noise at the floored spatial position; Absolute is ignored."""
    return atten(base(B, T, [B.floor(c) for c in q[:-1]] + [q[-1]]) * 0.5 + 0.5, prm)


def vl(B, T, q, prm):
    """VL Noise: position warped by three offset noises."""
    n = [base(B, T, shift(q, o)) for o in ((17.0, 8.0, -4.0), (13.0, -1.0, 4.0), (-2.0, 7.0, 8.0))]
    w = list(q)
    w[0], w[1] = q[0] + n[2], q[1] + n[1]
    if len(q) == 4:
        w[2] = q[2] + n[0]
    return finish(B, atten(base(B, T, w) * 0.5 + 0.5, prm), prm)


def displacedturbulence(B, T, q, prm):
    """Displaced Turbulence."""
    o = lim(prm["octaves"], prm)
    n = int(o)

    def one(q):
        d = base(B, T, q) + 0.5 * base(B, T, [c + c for c in q])
        return 0.5 * base(B, T, shift(q, d)) + 0.5
    s = 0.0
    for _ in range(max(n, 0)):
        s = s + one(q)
        q = shift(q, 5.0)
    fr = f32(np.float32(o) - np.float32(n))
    if fr > 0.001:
        s = s + fr * one(q)
    r = s / o if o >= 1.0 else (s - fr * 0.5) + 0.5
    return finish(B, r, prm)


def hama(B, T, q, prm):
    """Hama."""
    o = prm["octaves"]
    n = int(o)

    def rp(v):
        return ramp(B, 1.0 - B.abs(v), 0.65, 1.0, 0.35000002)
    m = 0.0
    for i in range(1, n + 1):
        m = B.max(rp(base(B, T, shift(q, 10.0 * i))), m)
    fr = f32(np.float32(o) - np.float32(n))
    if fr > 0.001:
        m = B.max(m, fr * rp(base(B, T, shift(q, (n + 1) * 10.0))))
    return finish(B, 1.0 - m, prm)


def ratio(B, c, a):
    """(c - (0.5 - a)) / (2a) clamped, or a step when a == 0."""
    lo, span = 0.5 - a, (a + 0.5) - (0.5 - a)
    return B.where(B.le(span, 0.0), B.where(B.ge(c, lo), 1.0, 0.0), clamp01(B, (c - lo) / span))


def blisteredturbulence(B, T, q, prm):
    """Blistered Turbulence."""
    o = lim(prm["octaves"], prm)
    a = clamp01(B, (turb(B, T, scale(q, 0.4), o, False) + 1.5) / 3.0)
    b = clamp01(B, (turb(B, T, q, o, prm.get("absolute")) + 1.5) / 3.0)
    return finish(B, ratio(B, b, a), prm)


def luka(B, T, q, prm):
    """Luka."""
    o = lim(prm["octaves"], prm)
    a = turb(B, T, q, o, True)
    b = turb(B, T, shift(q, 0.5 * base(B, T, q)), o, True)
    r = ratio(B, clamp01(B, (b + 2.0) * 0.25), a)
    return finish(B, B.max(0.0, clamp01(B, (r - 0.5) / 0.3)), prm)


def naki(B, T, q, prm):
    """Naki."""
    h = 0.5 * turb(B, T, q, lim(prm["octaves"], prm), True)
    nz = base(B, T, shift(q, h))
    v = h * 0.25 + 0.5
    s = (v - 0.4) / 0.20000002
    v18 = B.where(B.gt(v, 0.4), B.where(B.ge(v, 0.6), 1.0, smooth(s)), 0.0)
    v20 = (0.5 * nz + 0.5) + v18
    return finish(B, clamp01(B, (0.5 * v20 - 0.4) / 0.6), prm)


def nutous(B, T, q, prm):
    """Nutous: Absolute only goes into the second turbulence."""
    o = lim(prm["octaves"], prm)
    a = turb(B, T, q, o, False)
    b = turb(B, T, shift(q, 0.5 * a), o, prm.get("absolute"))
    return clamp01(B, B.abs(b))


def stupl(B, T, q, prm):
    """Stupl."""
    o = lim(prm["octaves"], prm)
    a = turb(B, T, q, o, True)
    b = turb(B, T, shift(q, base(B, T, q)), o, False)
    c = clamp01(B, (b + 2.0) * 0.25)
    lo, span = 0.5 - a, (a + 0.5) - (0.5 - a)
    r = (c - lo) / span
    rr = B.min(1.0, r)
    sm = B.where(B.gt(rr, 0.0), B.where(B.lt(rr, 1.0), smooth(rr), 1.0), 0.0)
    out = B.where(B.le(span, 0.0), B.where(B.le(lo, c), 1.0, 0.0), B.where(B.lt(r, 0.0), 0.0, sm))
    return finish(B, out, prm)


def poxo(B, T, q, prm):
    """Poxo: the inner turbulences take 3 octaves."""
    o = min(6.0, prm["octaves"])
    if radius(prm) > 0:
        o = min(o, 0.5 / radius(prm))
    inner = 3.0
    sc, acc, i = 1.0, 0.0, 2
    if o >= 1.0:
        while True:
            a = turb(B, T, scale(q, sc), inner, True)
            acc = acc + 0.5 * B.abs(a - acc)
            sc += sc
            if not o >= float(i):
                break
            i += 1
    a = turb(B, T, scale(q, sc), inner, True)
    v = acc + f32(o - np.floor(np.float32(o))) * (B.abs(a - acc) * 0.5)
    if o != 0:
        v = v / o
    v = clamp01(B, B.pow(B.max(v, 0.0), 0.7369656))
    v4 = (v * v + v * v) + (v * v + v * v)
    return finish(B, clamp01(B, v4), prm)


def sema(B, T, q, prm):
    """Sema: per-octave offsets (21, 11, 13) in the shader profile; the render profile steps by
    (20.8584099, 11.2817202, 13.23607)."""
    o = prm["octaves"]
    off = (21.0, 11.0, 13.0) if shader(prm) else (f32(20.8584099), f32(11.2817202), f32(13.23607))
    m, i = 0.0, 1
    if o >= 1.0:
        while True:
            r = shift(q, tuple(f32(np.float32(c) * np.float32(i)) for c in off))
            m = B.max(ramp(B, 1.0 - B.abs(base(B, T, r)), 0.875, 0.999, 0.12400001), m)
            i += 1
            if not o >= float(i):
                break
    fr = f32(np.float32(o) - np.floor(np.float32(o)))
    if fr > 0.0:
        r = shift(q, tuple(f32(np.float32(c) * np.float32(i)) for c in off))
        m = B.max(m, ramp(B, fr * (1.0 - B.abs(base(B, T, r))), 0.875, 0.999, 0.12400001))
    v40 = clamp01(B, (m - 0.95) / 0.050000012)
    b = turb(B, T, q, 1.0, prm.get("absolute"))
    return v40 + (b * 0.25 + 0.5) * 0.05


def wavyturbulence(B, T, q, prm):
    """Wavy Turbulence."""
    nz = base(B, T, q) * 0.3
    w = shift(q, nz)
    w[-1] = q[-1] * 0.2
    a = turb(B, T, w, lim(prm["octaves"], prm), True)
    return finish(B, atten(0.5 * base(B, T, shift(q, a)) + 0.5, prm), prm)


def pezo(B, T, q, prm):
    """Pezo: per-octave steps of 20 in the shader profile (octaves capped by 0.5 / radius, the 10x turbulence by
    0.05 / radius); the render profile steps by (19.8584099, 20.2817192, 20.23607), octaves at most 20."""
    if shader(prm):
        step, o, tur = (20.0, 20.0, 20.0), lim(prm["octaves"], prm), lim(prm["octaves"], prm, 0.05)
    else:
        step = (f32(19.8584099), f32(20.2817192), f32(20.23607))
        o = min(prm["octaves"], 20.0)
        tur = o
    n = int(o)

    def at(i):
        return shift(q, tuple(f32(np.float32(c) * np.float32(i)) for c in step))

    def rp(i):
        return ramp(B, 1.0 - B.abs(base(B, T, at(i))), 0.6, 1.0, 0.39999998)
    prod = 1.0
    for i in range(1, n + 1):
        prod = prod * rp(i)
    fr = f32(np.float32(o) - np.float32(n))
    v39 = prod + fr * (prod * rp(n + 1) - prod) if fr > 0.0 else prod
    b = turb(B, T, scale(q, 10.0), tur, True)
    v41 = ramp(B, b, -1.5, 1.5, 3.0) * (v39 * 0.75 + 0.25)
    s = v41 / 0.8
    return finish(B, B.where(B.gt(v41, 0.0), B.where(B.lt(v41, 0.8), smooth(s), 1.0), 0.0), prm)


def ridgedmultifractal(B, T, q, prm):
    """Ridged Multifractal."""
    o = octave_limit(prm["octaves"], prm)
    return finish(B, clamp01(B, ridged(B, T, q, o, prm, base) / 0.6), prm)


def zada(B, T, q, prm):
    """Zada: ridged (3D base noise, no time) at p + noise, x stepping by 5 per octave."""
    o = prm["octaves"]
    nz = base(B, T, q)

    def level(x):
        r = ridged(B, T, [nz + x, q[1] + nz, q[2] + nz if len(q) == 4 else 0.0], o, prm, base3)
        a = B.abs(r)
        s = a * 4.0
        v = B.where(B.gt(r, 0.0), B.where(B.lt(a, 0.25), smooth(s), 1.0), 0.0)
        return clamp01(B, (B.pow(v, 0.0740006) - 0.6) / 0.39999998)
    x, m = q[0], 0.0
    if o >= 1.0:
        i = 2
        while True:
            m = B.max(level(x), m)
            x = x + 5.0
            if not o >= float(i):
                break
            i += 1
    fr = f32(np.float32(o) - np.floor(np.float32(o)))
    if fr > 0.0:
        m = B.max(fr * level(x), m)
    return finish(B, m, prm)


def cell(B, T, q, prm):
    """Cell Noise: random-table value of the lattice cell (time as the last index)."""
    c = [B.mod(B.floor(v + 0.000001), 1024.0) for v in q[:-1]]
    t = q[-1]
    c.append(B.mod(B.floor(t), 1024.0) if not const(t) else float(int(np.floor(t)) & MASK))
    h = B.perm(T, c[-1])
    for v in reversed(c[:-1]):
        h = B.perm(T, v + h)
    return atten(B.rand(T, h)[0], prm)


def gaseous(B, T, q, prm):
    """Gaseous: closed-form trigonometric turbulence, no lattice noise; the 2D entry is the 3D one at z = 1.234."""
    if len(q) == 3:
        q = as3d(q, Z2D)
    x, y, z, t = q
    r = B.sqrt(x * x + y * y + z * z)
    tt = t * 0.1
    H = 1.5707964
    b0 = r + t

    def term(x, y, z):
        c = B.cos(b0 + H * B.cos(tt + x) + H * B.cos(tt + z))
        s = B.sin(b0 + H * B.sin(tt + y) + H * B.sin(tt + z))
        return B.abs(c * B.sin((tt + y) + c * H) + s * B.cos((x - tt) + s * H))
    amp, wsum, acc, o = 1.0, 0.0, 0.0, prm["octaves"]
    if o >= 1.0:
        while True:
            wsum += amp
            acc = acc + amp * term(x, y, z)
            amp *= 0.5
            x, y, z = x + x, y + y, z + z
            o -= 1.0
            if not o >= 1.0:
                break
    if o > 0.0:
        acc = acc + amp * o * term(x, y, z)
        wsum += amp * o
    return acc / (wsum + wsum) if wsum > 0 else acc


def electric(B, T, q, prm):
    """Electric: closed-form trigonometric, the radius doubles too; the 2D entry is the 3D one at z = 1.234."""
    if len(q) == 3:
        q = as3d(q, Z2D)
    x, y, z, t = q
    r = B.sqrt(x * x + y * y + z * z)
    tt = t * 0.1
    PI_ = 3.1415927

    def term(x, y, z, r):
        a = r - t
        v22 = B.sin(tt + ((y + B.sin(tt + x)) + B.sin(a) * B.cos(tt + x) * PI_ * B.cos(tt + z)))
        v26 = (B.cos(y - tt) + x) + (B.cos(a) * B.sin(y - tt) * PI_) * B.sin(z - tt)
        return B.abs(v22 + B.cos(v26 - tt))
    amp, wsum, acc, o = 1.0, 0.0, 0.0, prm["octaves"]
    while o >= 1.0:
        wsum += amp
        acc = acc + amp * term(x, y, z, r)
        x, y, z, r = x + x, y + y, z + z, r + r
        amp *= 0.5
        o -= 1.0
    if o > 0.0:
        acc = acc + o * amp * term(x, y, z, r)
        wsum += o * amp
    return acc / (wsum + wsum) if wsum > 0 else acc


def fire(B, T, q, prm):
    """Fire, render profile only: signed fBm, lacunarity 2, amplitude
    1 / frequency, clamped to [0, 1]."""
    o = prm["octaves"]
    n = int(o)
    s, fq = 0.0, 1.0
    for _ in range(max(n, 0)):
        s = s + base(B, T, scale(q, fq)) / fq
        fq *= 2.0
    fr = f32(np.float32(o) - np.float32(n))
    if fr > 0.0:
        s = s + fr * base(B, T, scale(q, fq)) / fq
    return finish(B, clamp01(B, s), prm)


# ------------------------------------------------------------------ Voronoi
def vmode(exponent, lowest=1.0):
    """Setup: exponent clamped to [lowest, 10]; 1 -> Manhattan, 2 -> squared Euclidean (square
    root after), 4 -> sum d^4 (^0.25 after), 10 -> Chebyshev, else sum |d|^e (^(1/e) after)."""
    e = min(10.0, max(lowest, float(exponent)))
    return {1.0: "l1", 2.0: "l2sq", 4.0: "l4", 10.0: "linf"}.get(e, e)


def vfinish(B, d, metric):
    if metric == "l2sq":
        return B.sqrt(d)
    if metric == "l4":
        return B.pow(d, 0.25)
    if metric in ("l1", "linf"):
        return d
    return B.pow(d, 1.0 / metric)


def vdist(B, d, metric):
    if metric == "l1":
        return sum((B.abs(v) for v in d[1:]), B.abs(d[0]))
    if metric == "l2sq":
        return sum((v * v for v in d[1:]), d[0] * d[0])
    if metric == "linf":
        m = B.abs(d[0])
        for v in d[1:]:
            m = B.max(m, B.abs(v))
        return m
    if metric == "l4":
        s = [v * v for v in d]
        return sum((v * v for v in s[1:]), s[0] * s[0])
    return sum((B.pow(B.abs(v), metric) for v in d[1:]), B.pow(B.abs(d[0]), metric))


def _visit(B, T, metric, *a):
    """One cell of the Voronoi search, for n axes (a = point, cell, ok, F1, F2, hash F1, hash F2): its feature point
    is the cell corner plus rand[hash]; 4 axes hash (W + perm[X + perm[Y + perm[Z]]]) & mask, 3 axes (the 2D entries,
    time last) (Z + perm[X + perm[Y]]) & mask. Returns the updated (F1, F2, hash F1, hash F2), unchanged where ok is 0."""
    n = (len(a) - 5) // 2
    p, cell, (ok, b0, b1, h0, h1) = a[:n], a[n:2 * n], a[2 * n:]
    I = [B.mod(v, 1024.0) if not const(v) else float(int(v) & MASK) for v in cell]
    if n == 4:
        h = B.mod(I[3] + B.perm(T, I[0] + B.perm(T, I[1] + B.perm(T, I[2]))), 1024.0)
    else:
        h = B.mod(I[2] + B.perm(T, I[0] + B.perm(T, I[1])), 1024.0)
    r = B.rand(T, h)
    dd = vdist(B, [p[k] - (cell[k] + r[k]) for k in range(n)], metric)
    first = B.lt(dd, b0)
    second = B.lt(dd, b1)
    if not (const(ok) and ok):
        first, second = B.and_(ok, first), B.and_(ok, second)
    second = B.and_(B.not_(first), second)
    return (B.where(first, dd, b0), B.where(first, b0, B.where(second, dd, b1)),
            B.where(first, h, h0), B.where(first, h0, B.where(second, h, h1)))


def _voronoi(B, T, q, metric, order):
    """F1, F2 and the nearest cell's hash, searched in a fixed order with pruning: bounds are
    squared distances to the cell faces whatever the metric, compared with the current F1 (order 1) or F2 (order 2)."""
    n = len(q)
    c = [B.floor(v) if not const(v) else float(np.floor(v)) for v in q]
    fr = [v - i for v, i in zip(q, c)]
    best = [BIG, BIG, 0.0, 0.0]
    key = "visit%d_%s" % (n, metric if isinstance(metric, str) else "e%g" % metric)

    def visit(fn_B, fn_T, *a):
        return _visit(fn_B, fn_T, metric, *a)

    def face(f, k):
        return f * f if k < 0 else ((1.0 - f) * (1.0 - f) if k > 0 else 0.0)

    def ref():
        return best[order - 1]
    unrolled = n - 2                    # the axis pruned by its own bound before the last (consecutive) one
    for kx in (-1, 0, 1):
        bx = face(fr[0], kx)
        okx = B.lt(bx, ref()) if kx != 0 else B.gt(ref(), 0.0)
        for ky in ((-1, 0, 1) if n == 4 else (None,)):
            if n == 4:
                by = bx + face(fr[1], ky)
                oky = B.and_(okx, B.lt(by, ref()))
            else:
                by, oky = bx, okx
            for ku in (-1, 0, 1):
                bu = by + face(fr[unrolled], ku)
                oku = B.and_(oky, B.gt(ref(), bu)) if ku != 0 else oky
                for kl in (-1, 0, 1):
                    off = [kx, ky, ku, kl] if n == 4 else [kx, ku, kl]
                    cell = [c[k] + off[k] for k in range(n)]
                    best = list(B.group(key, T, visit, *(list(q) + cell + [oku] + best)))
    return best[0], best[1], best[2]


def voronoi(B, T, q, metric, order):
    key = "voronoi%d_%s_%d" % (len(q), metric if isinstance(metric, str) else "e%g" % metric, order)
    return B.group(key, T, lambda B, T, *p: _voronoi(B, T, list(p), metric, order), *q)


def blend(d, prm, centre):
    r = radius(prm)
    return min(1.0, 0.5 / r) * (d - centre) + centre if r > 0 else d


def voronoi1(B, T, q, prm):
    """Voronoi 1: F1."""
    m = vmode(prm.get("exponent", 2.0))
    return finish(B, blend(vfinish(B, voronoi(B, T, q, m, 1)[0], m), prm, 0.5), prm)


def voronoi2(B, T, q, prm):
    """Voronoi 2: F2, exponent at least 2."""
    m = vmode(prm.get("exponent", 2.0), 2.0)
    return finish(B, blend(vfinish(B, voronoi(B, T, q, m, 2)[1], m), prm, 0.75), prm)


def voronoi3(B, T, q, prm):
    """Voronoi 3: 2 (F2 - F1) in the shader profile, F2 - F1 in the render profile."""
    m = vmode(prm.get("exponent", 2.0))
    f1, f2, _ = voronoi(B, T, q, m, 2)
    d = vfinish(B, f2, m) - vfinish(B, f1, m)
    return finish(B, blend(2.0 * d, prm, 0.25) if shader(prm) else d, prm)


def cellvoronoi(B, T, q, prm):
    """Cell Voronoi: 3D base noise at (h, perm[h + 1], perm[h + 2]) of the nearest cell's hash h."""
    m = vmode(prm.get("exponent", 2.0))
    h = voronoi(B, T, q, m, 1)[2]
    v = snoise3(B, T, h, B.perm(T, B.mod(h + 1.0, 1024.0)), B.perm(T, B.mod(h + 2.0, 1024.0)))
    return atten(v * 0.5 + 0.5, prm)


def displacedvoronoi(B, T, q, prm):
    """Displaced Voronoi: F1 at the position warped by three FBM lookups (scale 2.2)."""
    o = prm["octaves"]
    k = len(q) - 1

    def fb(off):
        return fbm(B, T, [(q[a] + off[a]) * 2.2 for a in range(k)] + [q[-1]], o, prm)
    a, b, c = fb((8.0, 1.0, 12.0)), fb((7.0, 9.0, 4.0)), fb((0.0, 0.0, 0.0))
    w = list(q)
    w[0], w[1] = q[0] + c * 0.15, q[1] + b * 0.15
    if k == 3:
        w[2] = q[2] + a * 0.15
    m = vmode(prm.get("exponent", 2.0))
    return finish(B, blend(vfinish(B, voronoi(B, T, w, m, 1)[0], m), prm, 0.5), prm)


# ------------------------------------------------------------------ Sparse Convolution
def _sparse_cell(B, T, x, y, z, w, X, Y, Z, W):
    """One lattice cell of Sparse Convolution: three impulses picked by perm[X + perm[Y + perm[Z + perm[W]]]], each
    weighting a cubic kernel of its distance (the squared distance quantised to 0.01)."""
    h = B.perm(T, B.mod(W, 1024.0) if not const(W) else float(int(W) & MASK))
    h = B.perm(T, B.mod((B.mod(Z, 1024.0) if not const(Z) else float(int(Z) & MASK)) + h, 1024.0))
    h = B.perm(T, B.mod(Y + h, 1024.0))
    h = B.perm(T, B.mod(X + h, 1024.0))
    acc = 0.0
    for k in (0.0, 1.0, 2.0):
        ax, ay, az, aw, wt = B.impulse(T, B.mod(h + k, 1024.0))
        dx, dy, dz, dw = x - (X + ax), y - (Y + ay), z - (Z + az), w - (W + aw)
        d2 = (dx * dx + dy * dy) + (dz * dz + dw * dw)
        r = B.sqrt(B.min(B.floor(d2 * 100.0 + 0.5), 400.0) * 0.01)
        ker = B.where(B.ge(r, 1.0), (r * 0.5) * ((5.0 - r) * r - 8.0) + 2.0, (r * r * 0.5) * (r * 3.0 - 5.0) + 1.0)
        acc = acc + wt * B.where(B.lt(d2, 4.0), ker, 0.0)
    return acc


def _sparse_column(B, T, x, y, z, w, X, Y, Z0, W):
    acc = 0.0
    for dz in (-2, -1, 0, 1, 2):
        acc = acc + B.group("sparse_cell", T, _sparse_cell, x, y, z, w, X, Y, Z0 + dz, W)
    return acc


def _sparse_slab(B, T, x, y, z, w, X, Y0, Z0, W):
    acc = 0.0
    for dy in (-2, -1, 0, 1, 2):
        acc = acc + B.group("sparse_column", T, _sparse_column, x, y, z, w, X, Y0 + dy, Z0, W)
    return acc


def sparse(B, T, q, prm):
    """Sparse Convolution, render profile only: impulses of the 5 x 5 x 5 x 5 cells
    around the point (time is the fourth axis), summed, / 6 + 0.5. The cells nest as groups (a column of 5, a slab of
    5 columns) so the node build stays small."""
    x, y, z, t = q
    c = [B.floor(v) if not const(v) else float(np.floor(np.float32(v))) for v in q]
    acc = 0.0
    for dw in (-2, -1, 0, 1, 2):
        if const(t) and dw == 2 and t - c[3] == 0.0:
            continue                    # never within reach: |t - (W + 2 + a)| >= 2
        for dx in (-2, -1, 0, 1, 2):
            acc = acc + B.group("sparse_slab", T, _sparse_slab, x, y, z, t, c[0] + dx, c[1], c[2], c[3] + dw)
    return finish(B, acc * 0.16666667 + 0.5, prm)


# ------------------------------------------------------------------ Ober
def _ober_base(B, T, x, y, z):
    """The base noise of the render profile's Ober ridges: the 3D gradients, with the z lattice index masked to 0
    (whenever the scene has a frame rate), so both z layers share a gradient."""
    p = (x + OFFSET, y + OFFSET, z + OFFSET)
    I = [B.floor(v) for v in p]
    f = [v - i for v, i in zip(p, I)]
    X, Y = B.mod(I[0], 1024.0), B.mod(I[1], 1024.0)
    u = [fade(t) for t in f]
    c = {}
    for dx in (0, 1):
        a = B.perm(T, X + dx)
        for dy in (0, 1):
            g = B.grad3(T, B.perm(T, Y + a + dy))
            for dz in (0, 1):
                c[dx, dy, dz] = g[0] * (f[0] - dx) + g[1] * (f[1] - dy) + g[2] * (f[2] - dz)

    def at(dy, dz):
        return lerp(c[0, dy, dz], c[1, dy, dz], u[0])
    return lerp(lerp(at(0, 0), at(1, 0), u[1]), lerp(at(0, 1), at(1, 1), u[1]), u[2])


def ober(B, T, q, prm):
    """Ober: |turbulence| against ridges sampled at the position displaced by one noise. The shader
    profile runs the ridges on its 3D base noise; the render profile on the 3D gradients with the z lattice index
    dropped (see _ober_base)."""
    o = prm["octaves"]
    a = turb(B, T, q, o, True)
    nz = base(B, T, q)
    r3 = [q[0] + nz, q[1] + nz, q[2] + nz if len(q) == 4 else 0.0]
    if shader(prm):
        rr = ridged(B, T, r3, o, prm, base3)
        c = clamp01(B, (rr + 0.5) / 1.1)
        v = ramp(B, 1.0 - ratio(B, c, 0.5 * a), 0.4, 0.9, 0.49999997)
        return finish(B, v, prm)
    rr = ridged(B, T, r3, o, prm, lambda B, T, r: B.group("ober_base", T, _ober_base, r[0], r[1], r[2]))
    c = clamp01(B, rr * 0.9090909 + 0.45454544)
    v = clamp01(B, clamp01(B, ((a * 0.5 - 0.5) + c) / a) * -2.0000002 + 1.2000002)
    return finish(B, smooth(v), prm)


# ------------------------------------------------------------------ the set
TYPES = {
    1: box, 2: blisteredturbulence, 3: buya, 4: cell, 5: cranal, 6: dents, 7: displacedturbulence, 8: fbm_class,
    9: hama, 10: luka, 11: mod, 12: naki, 13: perlin, 14: nutous, 15: ober, 16: pezo, 17: poxo, 19: sema, 20: stupl,
    21: turbulence, 22: vl, 23: wavyturbulence, 24: cellvoronoi, 25: displacedvoronoi, 26: sparse, 27: voronoi1,
    28: voronoi2, 29: voronoi3, 30: zada, 31: fire, 32: electric, 33: gaseous, 34: ridgedmultifractal,
}
KEYS = [NAMES[t] for t in TYPES]

PI = 3.1415927

# Every setting. The structural ones change the graph (loop counts, metric, which type), so a node build fixes them;
# the others may be constants or wired values.
DEFAULTS = {"type": "fbm", "profile": "render", "seed": 0, "octaves": 5.0, "lacunarity": 2.1, "gain": 0.5,
            "exponent": 2.0, "absolute": False, "dims": 3, "radius": 0.0, "time": 0.0,
            "cycles": 0.0, "low_clip": 0.0, "high_clip": 1.0, "brightness": 0.0, "contrast": 0.0}
STRUCTURAL = ("type", "seed", "octaves", "exponent", "absolute", "profile", "dims", "radius")
PROFILES = ("render", "shader")
RENDER_ONLY = (26, 31)          # Sparse Convolution and Fire exist only in the render profile


def params(prm=None, **kw):
    """Every setting, complete, from a dict and / or keywords (keywords win). The type becomes its internal number."""
    given = dict(prm or {}, **kw)
    unknown = sorted(k for k in given if k not in DEFAULTS and not k.startswith("_"))
    if unknown:
        raise ValueError("unknown settings: %s; known: %s" % (", ".join(unknown), ", ".join(DEFAULTS)))
    p = dict(DEFAULTS, **given)
    p["type"], p["seed"] = type_id(p["type"], TYPES), int(p["seed"])
    p["octaves"], p["exponent"], p["absolute"] = float(p["octaves"]), float(p["exponent"]), bool(p["absolute"])
    p["profile"], p["dims"], p["radius"] = str(p["profile"]).lower(), int(p["dims"]), float(p["radius"])
    if isinstance(p["time"], (int, float)):
        p["time"] = float(p["time"])
    if p["profile"] not in PROFILES:
        raise ValueError("unknown profile %r; known: %s" % (p["profile"], ", ".join(PROFILES)))
    if p["dims"] not in (2, 3):
        raise ValueError("dims is 2 or 3, not %r" % p["dims"])
    return p


def supported(prm):
    """Whether the profile has the type with these dims and radius: the render profile has every type, in 3D and
    without a sample radius; the shader profile has every type but Sparse Convolution and Fire, in 2D or 3D."""
    if prm["type"] not in TYPES:
        return False
    if prm.get("profile", "render") == "render":
        return prm.get("dims", 3) == 3 and not prm.get("radius", 0.0)
    return prm["type"] not in RENDER_ONLY


def noise(B, x, y, z, prm, t=0.0):
    """The raw noise value at noise-space (x, y, z) and time t, before the cycles, clip, brightness and contrast
    settings (with dims 2, the 2D entry at (x, y) and time t; z is not used)."""
    T = B.tables(prm["seed"]) if hasattr(B, "tables") else Tables.of(prm["seed"])
    p = dict(prm, _B=B)      # weight() needs the backend when lacunarity or gain is a value (wired)
    q = [x, y, t] if prm.get("dims", 3) == 2 else [x, y, z, t]
    return TYPES[prm["type"]](B, T, q, p)


def cycles(B, v, c):
    """The cycles setting (applied before clip, brightness and contrast): none at 0, a blend towards
    0.5 - 0.5 cos(pi v) below 1, else 0.5 - 0.5 cos(c pi v)."""
    if const(c):
        c = f32(c)
        if c <= 0.0:
            return v
        if c < 1.0:
            return v + c * ((0.5 - v) + B.cos(v * PI) * -0.5)
        return 0.5 - B.cos(c * (v * PI)) * 0.5
    blend = v + c * ((0.5 - v) + B.cos(v * PI) * -0.5)
    fold = 0.5 - B.cos(c * (v * PI)) * 0.5
    return B.where(B.le(c, 0.0), v, B.where(B.lt(c, 1.0), blend, fold))


def post(B, v, prm):
    """Low/high clip, brightness and contrast, after cycles: the output factor. Each setting may be a constant or a
    value."""
    lo, hi = number(prm.get("low_clip", 0.0)), number(prm.get("high_clip", 1.0))
    span = hi - lo
    if const(span):
        v = clamp01(B, (v - lo) / span) if span != 0.0 else B.where(B.lt(v, lo), 0.0, 1.0)
    else:
        v = B.where(B.gt(B.abs(span), 0.0), clamp01(B, (v - lo) / span), B.where(B.lt(v, lo), 0.0, 1.0))
    b = number(prm.get("brightness", 0.0))
    if not (const(b) and b == 0.0):
        v = clamp01(B, v + b)
    c = number(prm.get("contrast", 0.0))
    if const(c):
        if c > 0.0:
            v = clamp01(B, (v - c * 0.5) / (1.0 - c)) if c != 1.0 else B.where(B.lt(v, c * 0.5), 0.0, 1.0)
        elif c < 0.0:
            v = v + c * (v - 0.5)
        return v
    stretched = B.where(B.lt(c, 1.0), clamp01(B, (v - c * 0.5) / (1.0 - c)), B.where(B.lt(v, c * 0.5), 0.0, 1.0))
    return B.where(B.ge(c, 0.0), stretched, v + c * (v - 0.5))


def node(B, x, y, z, prm, t=0.0):
    """The output factor: noise, cycles, clip, brightness, contrast."""
    return post(B, cycles(B, noise(B, x, y, z, prm, t), prm.get("cycles", 0.0)), prm)


# ------------------------------------------------------------------ numpy use
def evaluate(points, prm=None, output="factor", **kw):
    """The noise at N points with numpy. points: N x 3 noise-space positions. output: "factor" (0..1, after the
    cycles, clip, brightness and contrast settings) or "noise" (the raw value). Settings: a dict and / or keywords,
    e.g. evaluate(points, type="ober", seed=123, octaves=3)."""
    prm = params(prm, **kw)
    if not supported(prm):
        raise ValueError("%s is not in the %s profile with dims %d and radius %g"
                         % (NAMES[prm["type"]], prm["profile"], prm["dims"], prm["radius"]))
    q = np.asarray(points, np.float32)
    B = Numpy()
    with np.errstate(all="ignore"):
        x, y, z = q[:, 0], q[:, 1], q[:, 2]
        raw = noise(B, x, y, z, prm, prm["time"])
        if output == "noise":
            return np.asarray(raw, np.float64) + 0 * x
        return np.asarray(post(B, cycles(B, raw, prm["cycles"]), prm), np.float64) + 0 * x
