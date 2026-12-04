"""The Classic set: 32 noise types in double precision, a separate implementation from the Almond set. Its base noise
has a cubic fade and its own tables and offsets, and the sample radius blends each type towards its mean as the
detail setting asks.

    from almonds import classic
    v = classic.evaluate(points, type="buya", seed=665, octaves=4, radius=0.25, detail=1.0)

Settings: type, seed, octaves, absolute, radius, detail, lacunarity, gain, period (of the time axis, 0 for none),
dims and time.
"""
import numpy as np

from . import almond as AL
from .names import NAMES, type_id

OFFSET = 0.3718413
INV31 = 4.656612870908988e-10
MASK31 = 0x7FFFFFFF

# The 256-entry permutation the Cell type hashes with (the table of Peachey's value noise in "Texturing and
# Modeling: A Procedural Approach").
PEACHEY = [
    225, 155, 210, 108, 175, 199, 221, 144, 203, 116, 70, 213, 69, 158, 33, 252, 5, 82, 173, 133, 222, 139, 174, 27,
    9, 71, 90, 246, 75, 130, 91, 191, 169, 138, 2, 151, 194, 235, 81, 7, 25, 113, 228, 159, 205, 253, 134, 142, 248,
    65, 224, 217, 22, 121, 229, 63, 89, 103, 96, 104, 156, 17, 201, 129, 36, 8, 165, 110, 237, 117, 231, 56, 132, 211,
    152, 20, 181, 111, 239, 218, 170, 163, 51, 172, 157, 47, 80, 212, 176, 250, 87, 49, 99, 242, 136, 189, 162, 115,
    44, 43, 124, 94, 150, 16, 141, 247, 32, 10, 198, 223, 255, 72, 53, 131, 84, 57, 220, 197, 58, 50, 208, 11, 241, 28,
    3, 192, 62, 202, 18, 215, 153, 24, 76, 41, 15, 179, 39, 46, 55, 6, 128, 167, 23, 188, 106, 34, 187, 140, 164, 73,
    112, 182, 244, 195, 227, 13, 35, 77, 196, 185, 26, 200, 226, 119, 31, 123, 168, 125, 249, 68, 183, 230, 177, 135,
    160, 180, 12, 1, 243, 148, 102, 166, 38, 238, 251, 37, 240, 126, 64, 74, 161, 40, 184, 149, 171, 178, 101, 66, 29,
    59, 146, 61, 254, 107, 42, 86, 154, 4, 236, 232, 120, 21, 233, 209, 45, 98, 193, 114, 78, 19, 206, 14, 118, 127,
    48, 79, 147, 85, 30, 207, 219, 54, 88, 234, 190, 122, 95, 67, 143, 109, 137, 214, 145, 93, 92, 100, 245, 0, 216,
    186, 60, 83, 105, 97, 204, 52]


def _lcg4(s):
    """Four consecutive steps of s -> 69069 s + 69069 (32 bits), each masked to 31 bits, and the last masked value."""
    out = []
    for _ in range(4):
        s = (69069 * s + 69069) & 0xFFFFFFFF
        out.append(s & MASK31)
    return out


class Tables:
    """A seed's tables, built on first use."""
    _cache = {}

    def __init__(self, seed):
        self.seed = int(seed)
        u = self.seed & 0xFFFFFFFF
        # the gradient / permutation seed; seed 665 gives table seed 100, the built-in tables
        s = (u - 565) & 0xFFFFFFFF
        grad = np.zeros((2050, 4))
        for i in range(1024):
            v = _lcg4(s)
            g = np.array([(x * -INV31) + (x * -INV31) + 1.0 for x in v])
            ln = np.sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2] + g[3] * g[3]) / 1.5
            if ln > 0:
                g = (1.0 / ln) * g
            grad[i] = g
            s = v[3]
        perm = list(range(1024))
        for idx in range(1023, 0, -1):
            s = (69069 * s + 69069) & MASK31
            r = int(s * INV31 * 1024.0)
            perm[idx], perm[r] = perm[r], perm[idx]
        self.perm = np.array(perm + perm + perm[:2], np.int64)
        grad[1024:] = np.concatenate([grad[:1024], grad[:2]])
        self.grad = grad
        # 256 values in [-1, 1] (the Cell type's), from the seed itself
        vals, s = [], u
        for _ in range(128):
            a = (69069 * s + 69069) & MASK31
            vals.append(a * INV31 + a * INV31 - 1.0)
            s = (475559465 * s + 475628534) & MASK31
            vals.append(s * INV31 + s * INV31 - 1.0)
        self.cell = np.array(vals)
        self.peachey = np.array(PEACHEY, np.int64)
        # Sparse Convolution's 256 impulses (x, y, z, w in [0, 1), weight in [-1, 1])
        imp, s = [], u
        for _ in range(256):
            v = _lcg4(s)
            s = (-1190135011 * s - 417135239) & 0xFFFFFFFF & MASK31
            imp.append([x * INV31 for x in v] + [s * INV31 + s * INV31 - 1.0])
        self.impulse = np.array(imp)
        self._second_tables(u)

    def _second_tables(self, s):
        """The second set: a 512-entry permutation and 512 random values, 2D, 3D and 4D unit
        vectors (each drawn with rejection inside the unit ball), all repeated to 1026 entries."""
        k = 4.656612870908988e-10
        perm, vals, v2, v3, v4 = list(range(512)), [], [], [], []
        step = lambda s: (69069 * s + 69069) & 0xFFFFFFFF  # noqa: E731
        for _ in range(512):
            s = step(s) & MASK31
            vals.append(s * k + s * k - 1.0)
            while True:
                a = step(s); b = step(a)
                x, y = (a & MASK31) * k * 2.0 - 1.0, (b & MASK31) * k * 2.0 - 1.0
                x, y = (a & MASK31) * k + (a & MASK31) * k - 1.0, (b & MASK31) * k + (b & MASK31) * k - 1.0
                s = b & MASK31
                l2 = x * x + y * y
                if not l2 > 1.0:
                    break
            n = np.sqrt(l2)
            v2.append([x / n, y / n])
            while True:
                a = step(s); b = step(a); c = step(b)
                x, y = (a & MASK31) * k + (a & MASK31) * k - 1.0, (b & MASK31) * k + (b & MASK31) * k - 1.0
                s = c & MASK31
                z = s * k + s * k - 1.0
                l2 = x * x + y * y + z * z
                if not l2 > 1.0:
                    break
            n = np.sqrt(l2)
            v3.append([x / n, y / n, z / n])
            while True:
                q = []
                for _ in range(4):
                    s0 = step(s if not q else q[-1][1])
                    q.append(((s0 & MASK31) * k + (s0 & MASK31) * k - 1.0, s0))
                s = q[3][1] & MASK31
                g = np.array([c[0] for c in q])
                l2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2] + g[3] * g[3]
                if not l2 > 1.0:
                    break
            v4.append(list(g / np.sqrt(l2)))
        for i in range(511, 0, -1):
            s = step(s) & MASK31
            j = int(s * k * 511.0)
            perm[i], perm[j] = perm[j], perm[i]
        rep = lambda a: a + a + a[:2]  # noqa: E731
        self.perm2 = np.array(rep(perm), np.int64)
        self.grad4, self.sparse = self.grad, self.impulse                     # the names the node backend packs
        self.grad3, self.rand = np.zeros((2050, 3)), np.zeros((1, 4))
        self.vals2 = np.array(rep(vals))
        self.vec2, self.vec3, self.vec4 = np.array(rep(v2)), np.array(rep(v3)), np.array(rep(v4))

    @classmethod
    def of(cls, seed):
        t = cls._cache.get(int(seed))
        if t is None:
            t = cls._cache[int(seed)] = cls(seed)
        return t


class Numpy(AL.Numpy):
    """The numpy backend in double precision."""

    @staticmethod
    def where(m, a, b):
        return np.where(m, a, b)

    def perm(self, T, i):
        return T.perm[self._i(i)].astype(np.float64)

    def grad4(self, T, i):
        g = T.grad[self._i(i)]
        return g[..., 0], g[..., 1], g[..., 2], g[..., 3]

    def peachey(self, T, i):
        return T.peachey[self._i(i)].astype(np.float64)

    def cellvalue(self, T, i):
        return T.cell[self._i(i)]

    def impulse(self, T, i):
        g = T.impulse[self._i(i)]
        return g[..., 0], g[..., 1], g[..., 2], g[..., 3], g[..., 4]

    def perm2(self, T, i):
        return T.perm2[self._i(i)].astype(np.float64)

    def vec4(self, T, i):
        g = T.vec4[self._i(i)]
        return g[..., 0], g[..., 1], g[..., 2], g[..., 3]

    def sparse_kernel(self, T, i):
        return SPARSE_KERNEL[self._i(i)]


def _sparse_kernel():
    """The kernel of the squared distance quantised to 0.01 (401 entries): a cubic of r = sqrt(d2)."""
    r = np.sqrt(np.arange(401) / 100.0)
    big = r >= 1.0
    k = (np.minimum(r, 1.0) * r * (r * np.where(big, 5.0 - r, 3.0) + np.where(big, -8.0, -5.0))
         + np.where(big, 4.0, 2.0)) * 0.5
    return np.append(k, 0.0)            # entry 401: past the kernel's reach


SPARSE_KERNEL = _sparse_kernel()


# ------------------------------------------------------------------ helpers
def fade(t):
    return (3.0 - (t + t)) * (t * t)


def smooth(s):
    return s * s * (3.0 - (s + s))


def clamp01(B, v):
    return B.min(1.0, B.max(0.0, v))


def frac(o):
    return o - float(int(o))


def ramp(B, v, lo, width):
    """0 below lo, smoothstep of (v - lo) / width, 1 from lo + width on."""
    s = (v - lo) / width
    return B.where(B.ge(v, lo), B.where(B.lt(v, lo + width), smooth(s), 1.0), 0.0)


def ratio(B, c, a):
    """(c - (0.5 - a)) / (2a) clamped to [0, 1]; a step at 0.5 - a when a is 0."""
    lo = 0.5 - a
    span = (a + 0.5) - lo
    step = B.where(B.lt(c, lo), 0.0, 1.0)
    r = (c - lo) / B.where(B.eq(span, 0.0), 1.0, span) if hasattr(B, "eq") else (c - lo) / span
    return B.where(B.le(B.abs(span), 0.0), step, B.where(B.lt(r, 0.0), 0.0, B.min(1.0, r)))


def radius(prm):
    return float(prm.get("radius", 0.0)) * float(prm.get("detail", 1.0))


def limited(prm, octaves=None, per=0.5, cap=20.0):
    """Octaves under the sample radius: past 0.5 / (radius x detail) they move towards that limit by the detail
    attenuation (clamped to [0, 1]), within [0, cap]."""
    o = prm["octaves"] if octaves is None else octaves
    r = radius(prm)
    lim = per / r if r > 0 else 20.0
    if o <= lim:
        return o
    att = min(1.0, max(0.0, float(prm.get("detail", 1.0))))
    return min(cap, max(0.0, (lim - o) * att + o))


def blend(v, prm, mean):
    """The value pulled towards mean as the sample radius grows: mean + min(1, 0.5 / r) (v - mean)."""
    r = radius(prm)
    return mean + min(1.0, 0.5 / r) * (v - mean) if r > 0 else v


def octave_mean(o, first, step):
    """first + first step + ... over the whole octaves of o, plus the fraction of the next term."""
    acc, term, k = 0.0, first, 1.0
    while o >= k:
        acc += term
        term *= step
        k += 1.0
    return acc + frac(o) * term


def finish(B, v, prm):
    """The Absolute switch: |2v - 1|."""
    return B.abs(v * 2.0 - 1.0) if prm.get("absolute") else v


# ------------------------------------------------------------------ base noise
def snoise4(B, T, x, y, z, t, mask=1023):
    """The 4D base noise (time the fourth axis, its lattice index masked by the time period); a shared node group
    in the node backend."""
    return B.group("classic_snoise4", T, _snoise4, x, y, z, t, float(mask))


def _snoise4(B, T, x, y, z, t, mask):
    mask = int(mask)
    x, y, z = x + OFFSET, y + OFFSET, z + OFFSET
    fl = [B.floor(c) if not AL.const(c) else float(np.floor(c)) for c in (x, y, z, t)]
    fr = [clamp01(B, c - f) for c, f in zip((x, y, z, t), fl)]
    X, Y, Z = [B.mod(f, 1024.0) if not AL.const(f) else float(int(f) & 1023) for f in fl[:3]]
    W = fl[3]
    W0 = B.mod(W, float(mask + 1)) if not AL.const(W) else float(int(W) & mask)
    W1 = B.mod(W0 + 1.0, float(mask + 1)) if not AL.const(W0) else float((int(W0) + 1) & mask)
    c = {}
    for dx in (0, 1):
        a = B.perm(T, X + dx)
        for dy in (0, 1):
            b = B.perm(T, Y + a + dy)
            for dz in (0, 1):
                h = B.perm(T, Z + b + dz)
                for dw, Wi in ((0, W0), (1, W1)):
                    g = B.grad4(T, h + Wi)
                    c[dx, dy, dz, dw] = (g[0] * (fr[0] - dx) + g[1] * (fr[1] - dy)) + (g[2] * (fr[2] - dz) + g[3] * (fr[3] - dw))
    s = [fade(f) for f in fr]

    def lerp(a, b, u):
        return a + u * (b - a)

    def zw(dx, dy):
        return lerp(lerp(c[dx, dy, 0, 0], c[dx, dy, 0, 1], s[3]), lerp(c[dx, dy, 1, 0], c[dx, dy, 1, 1], s[3]), s[2])
    return clamp(B, lerp(lerp(zw(0, 0), zw(0, 1), s[1]), lerp(zw(1, 0), zw(1, 1), s[1]), s[0]))


def snoise3(B, T, x, y, z):
    """The 3D base noise (Ober's and Zada's ridges): only x is offset, z goes straight into the gradient index."""
    return B.group("classic_snoise3", T, _snoise3, x, y, z)


def _snoise3(B, T, x, y, z):
    x = x + OFFSET
    fl = [B.floor(c) if not AL.const(c) else float(np.floor(c)) for c in (x, y, z)]
    fr = [clamp01(B, c - f) for c, f in zip((x, y, z), fl)]
    X, Y, Z = [B.mod(f, 1024.0) if not AL.const(f) else float(int(f) & 1023) for f in fl]
    c = {}
    for dx in (0, 1):
        a = B.perm(T, X + dx)
        for dy in (0, 1):
            h = B.perm(T, Y + a + dy)
            for dz in (0, 1):
                g = B.grad4(T, h + Z + dz)
                c[dx, dy, dz] = g[0] * (fr[0] - dx) + g[1] * (fr[1] - dy) + g[2] * (fr[2] - dz)
    s = [fade(f) for f in fr]

    def lerp(a, b, u):
        return a + u * (b - a)
    r = lerp(lerp(lerp(c[0, 0, 0], c[0, 0, 1], s[2]), lerp(c[0, 1, 0], c[0, 1, 1], s[2]), s[1]),
             lerp(lerp(c[1, 0, 0], c[1, 0, 1], s[2]), lerp(c[1, 1, 0], c[1, 1, 1], s[2]), s[1]), s[0])
    return clamp(B, r)


def clamp(B, v):
    return B.min(1.0, B.max(-1.0, v))


def noise4(B, T, p, t, prm):
    return snoise4(B, T, p[0], p[1], p[2], t, prm.get("_mask", 1023))


def turb(B, T, p, t, octaves, absolute, prm):
    """Turbulence: at most 12 octaves, amplitude halving, position and time doubling."""
    o = min(12.0, octaves)
    amp, s = 1.0, 0.0
    while o > 1.0:
        n = noise4(B, T, p, t, prm)
        s = s + amp * (B.abs(n) if absolute else n)
        o -= 1.0
        amp *= 0.5
        p = [c + c for c in p]
        t = t + t
    if o > 0.0:
        n = noise4(B, T, p, t, prm)
        s = s + amp * (B.abs(o * n) if absolute else o * n)
    return s


def fbm_weights(prm):
    lac, h = float(prm.get("lacunarity", 2.1)), float(prm.get("gain", 0.5))
    return lac, [lac ** (-h * i) for i in range(34)]


def fbm(B, T, p, t, octaves, prm):
    """FBM: at most 12 octaves weighted lacunarity^(-h i); the position scales by the lacunarity,
    the time doubles."""
    lac, w = fbm_weights(prm)
    o = min(12.0, octaves)
    s, k = 0.0, 0
    while o > 1.0:
        s = s + noise4(B, T, p, t, prm) * w[k]
        k += 1
        o -= 1.0
        p = [c * lac for c in p]
        t = t + t
    if o > 0.0:
        s = s + o * noise4(B, T, p, t, prm) * w[k]
    return s


def ridged(B, T, p, octaves, prm):
    """The ridges of Ober and Zada on the 3D base noise: offset 0.25, weights from the fbm table."""
    lac, w = fbm_weights(prm)
    o = min(12.0, octaves)
    sig = (0.25 - B.abs(snoise3(B, T, *p))) ** 2
    s = o * sig if o < 1.0 else sig
    rem, k = o - 1.0, 1
    while rem > 0.0:
        p = [c * lac for c in p]
        wgt = clamp01(B, sig)
        n = 0.25 - B.abs(snoise3(B, T, *p))
        sig = wgt * (n * n)
        if rem < 1.0:
            sig = rem * sig
        s = s + sig * w[k - 1]
        rem -= 1.0
        k += 1
    return s


def shift(p, d):
    return [p[0] + d, p[1] + d, p[2] + d]


# ------------------------------------------------------------------ noise types
def box(B, T, p, t, prm):
    nz = noise4(B, T, [0.0 * p[0], 0.0 * p[0], p[2]], t, prm)
    ny = noise4(B, T, [0.0 * p[0], p[1], 0.0 * p[0]], t, prm)
    nx = noise4(B, T, [p[0], 0.0 * p[0], 0.0 * p[0]], t, prm)
    v = noise4(B, T, [p[0] + nx, p[1] + ny, p[2] + nz], t, prm) * 0.5 + 0.5
    return finish(B, blend(v, prm, 0.5), prm)


def blisteredturbulence(B, T, p, t, prm):
    o = limited(prm)
    a = clamp01(B, (turb(B, T, [p[0] * 0.4, p[1] * 0.4, p[2] * 0.4], t, o, False, prm) + 1.5) / 3.0)
    b = clamp01(B, (turb(B, T, p, t, o, prm.get("absolute"), prm) + 1.5) / 3.0)
    return finish(B, ratio(B, b, a), prm)


def buya(B, T, p, t, prm):
    o = min(12.0, limited(prm))
    lac, w = fbm_weights(prm)
    s, k = 0.0, 1
    while o > 1.0:
        s = s + noise4(B, T, p, t, prm) * w[k - 1]
        k += 1
        o -= 1.0
        p = [c * lac for c in p]
        t = t + t
    if o > 0.0:
        s = s + o * noise4(B, T, p, t, prm) * w[k - 1]
    return finish(B, B.min(1.0, s * 0.5 * (s * 0.5) / 0.35), prm)


def cell(B, T, p, t, prm):
    mask = prm.get("_mask", 1023)
    ci = [B.floor(1.0001 * c + 0.000001) if not AL.const(c) else float(np.floor(1.0001 * c + 0.000001)) for c in p]
    ti = B.floor(t) if not AL.const(t) else float(np.floor(t))
    h = B.peachey(T, B.mod(ti, float(mask + 1)) if not AL.const(ti) else float(int(ti) & mask & 255))
    for c in (ci[2], ci[1], ci[0]):
        h = B.peachey(T, B.mod(h + c, 256.0))
    return blend(B.abs(B.cellvalue(T, h)), prm, 0.5)          # Absolute does not apply


def cranal(B, T, p, t, prm):
    o = limited(prm)
    e = 0.3219281
    if o <= 0.0:
        return finish(B, 0.5, prm)
    s, k = 0.0, 1.0
    x = p[0]
    while o > k:
        s = s + B.pow(B.abs(noise4(B, T, [x, p[1], p[2]], t, prm)), e)
        x = x + 3.0
        k += 1.0
    n = B.pow(B.abs(noise4(B, T, [x, p[1], p[2]], t, prm)), e)
    s = s + (n if o == 1.0 else frac(o) * n)
    v = s / o if o >= 1.0 else s - frac(o) * 0.5 + 0.5
    return finish(B, v, prm)


def dents(B, T, p, t, prm):
    o = prm["octaves"]
    m, k = 0.0, 1.0
    while o >= k:
        m = B.max(B.min(1.0, B.abs(noise4(B, T, shift(p, k + 1.0), t, prm)) / 0.65), m)
        k += 1.0
    m = B.max(frac(o) * B.min(1.0, B.abs(noise4(B, T, shift(p, k + 1.0), t, prm)) / 0.65), m)
    r = radius(prm)
    if prm.get("radius", 0.0) > 0.0 and prm.get("detail", 1.0) > 0.0 and r != 0.0:
        mean = octave_mean(o, 0.35, 0.5)
        m = mean + min(1.0, 0.5 / r) * (m - mean)
    w = (m - 0.25) / 0.75
    return finish(B, m * B.where(B.lt(w, 0.0), 0.0, B.min(1.0, w)), prm)


def displacedturbulence(B, T, p, t, prm):
    o = limited(prm)
    if o <= 0.0:
        return finish(B, 0.5, prm)
    x, s, k = p[0], 0.0, 1.0
    while o >= k:
        d = noise4(B, T, [x, p[1], p[2]], t, prm) + 0.0 + 0.5 * noise4(B, T, [x + x, p[1] + p[1], p[2] + p[2]], t + t, prm)
        s = s + 0.5 * noise4(B, T, [x - d, p[1] + d, p[2] + d], t, prm) + 0.5
        x = x + 5.0
        k += 1.0
    d = turb(B, T, [x, p[1], p[2]], t, 2.0, False, prm)                # a fixed 2 octaves
    n = noise4(B, T, [x - d, p[1] + d, p[2] + d], t, prm)
    s = s + frac(o) * (n * 0.5 + 0.5)
    v = s / o if o >= 1.0 else s - frac(o) * 0.5 + 0.5
    return finish(B, v, prm)


def fbm_class(B, T, p, t, prm):
    if prm.get("dims") == 2:
        p = [p[0], p[1], 0.0 * p[0]]
    v = fbm(B, T, p, t, prm["octaves"], prm)
    v = B.where(B.lt(v, -1.75), 0.0, B.where(B.ge(v, 1.75), 1.0, smooth((v + 1.75) / 3.5)))
    return finish(B, v, prm)


def hama(B, T, p, t, prm):
    o = prm["octaves"]
    m, k = 0.0, 1.0
    while o >= k:
        m = B.max(ramp(B, 1.0 - B.abs(noise4(B, T, shift(p, k * 10.0), t, prm)), 0.65, 0.35), m)
        k += 1.0
    m = B.max(frac(o) * ramp(B, 1.0 - B.abs(noise4(B, T, shift(p, k * 10.0), t, prm)), 0.65, 0.35), m)
    if prm.get("radius", 0.0) > 0.0 and prm.get("detail", 1.0) > 0.0 and radius(prm) > 0.0:
        mean = octave_mean(o, 0.5, 0.5)
        m = mean + min(1.0, 0.5 / radius(prm)) * (m - mean)
    return finish(B, 1.0 - m, prm)


def luka(B, T, p, t, prm):
    a = turb(B, T, p, t, prm["octaves"], True, prm)
    d = noise4(B, T, p, t, prm) * 0.5
    b = turb(B, T, [p[0] + d, p[1] - d, p[2] + d], t, limited(prm), True, prm)
    r = ratio(B, clamp01(B, (b + 2.0) * 0.25), a)
    w = (r - 0.5) / 0.30000000000000004
    return finish(B, B.max(0.0, B.where(B.lt(w, 0.0), 0.0, B.min(1.0, w))), prm)


def mod(B, T, p, t, prm):  # noqa: A001 - the type's name
    q = [B.floor(p[0] * 1.0001 + 1e-8), B.floor(p[1] * 1.0001 + 1e-8), B.floor(p[2] * 1.0001 + 1e-8)]
    return blend(noise4(B, T, q, t, prm) * 0.5 + 0.5, prm, 0.5)      # Absolute does not apply


def naki(B, T, p, t, prm):
    h = turb(B, T, p, t, limited(prm), True, prm) * 0.5
    n = noise4(B, T, [p[0] + h, p[1] + h, p[2] + h], t, prm)
    v = h * 0.25 + 0.5
    s = B.where(B.ge(v, 0.4), B.where(B.ge(v, 0.6), 1.0, smooth((v - 0.4) / 0.19999999999999996)), 0.0)
    r = ((s + (0.5 * n + 0.5)) * 0.5 - 0.4) / 0.6
    v = B.where(B.lt(r, 0.0), 0.0, B.min(1.0, r))
    if radius(prm) > 0.0:
        v = 0.5 + min(1.0, 0.5 / radius(prm)) * (v - 0.5)
    return finish(B, v, prm)


def perlin(B, T, p, t, prm):
    v = blend(noise4(B, T, p, t, prm) * 0.5 + 0.5, prm, 0.5)
    return B.abs(v) if prm.get("absolute") else v


def nutous(B, T, p, t, prm):
    a = turb(B, T, p, t, prm["octaves"], False, prm) * 0.5
    b = turb(B, T, [p[0] + a, p[1] - a, p[2] + a], t, limited(prm), prm.get("absolute"), prm)
    v = B.abs(b) * 0.5 + B.abs(b) * 0.5
    return B.where(B.lt(v, 0.0), 0.0, B.min(1.0, v))


def ober(B, T, p, t, prm):
    a = 0.5 * turb(B, T, p, t, prm["octaves"], True, prm)
    n = noise4(B, T, p, t, prm)
    r = ridged(B, T, [p[0] + n, p[1] - n, p[2] + n], min(12.0, prm["octaves"]), prm)
    c = (r + 0.5) / 1.1
    c = B.where(B.lt(c, 0.0), 0.0, B.min(1.0, c))
    v = 1.0 - ratio(B, c, a)
    v = B.where(B.ge(v, 0.4), B.where(B.lt(v, 0.9), smooth((v - 0.4) * 2.0), 1.0), 0.0)
    if prm.get("radius", 0.0) > 0.0 and prm.get("detail", 1.0) > 0.0 and radius(prm) != 0.0:
        q = prm["octaves"] * 0.25
        mean = 0.8 - min(1.0, q) * 0.5 if q >= 0.0 else 0.8
        v = mean + min(1.0, 0.5 / radius(prm)) * (v - mean)
    return finish(B, v, prm)


def poxo(B, T, p, t, prm):
    o = prm["octaves"]
    acc, sc, k = 0.0, 1.0, 1.0
    t2, t4 = t + t, (t + t) + (t + t)
    while o >= k:
        q = [c * sc for c in p]
        a = B.abs(noise4(B, T, q, t, prm)) + (B.abs(noise4(B, T, [c + c for c in q], t2, prm)) * 0.5
                                              + B.abs(noise4(B, T, [4.0 * c for c in q], t4, prm)) * 0.25)
        acc = acc + B.abs(a - acc) * 0.5
        sc += sc
        k += 1.0
    q = [c * sc for c in p]
    a = B.abs(noise4(B, T, q, t, prm)) + (B.abs(noise4(B, T, [c + c for c in q], t2, prm)) * 0.5
                                          + B.abs(noise4(B, T, [4.0 * c for c in q], t4, prm)) * 0.25)
    v = acc + frac(o) * (B.abs(a - acc) * 0.5)
    if o != 0.0:
        v = v / o
    v = clamp01(B, B.pow(B.max(v, 0.0), 0.7369656))
    v4 = v * v + v * v + v * v + v * v
    v = B.where(B.lt(v4, 0.0), 0.0, B.min(1.0, v4))
    if prm.get("radius", 0.0) > 0.0 and prm.get("detail", 1.0) > 0.0 and radius(prm) != 0.0:
        mean = clamp01(B, 1.0 - octave_mean(o, 0.7, 0.3))
        v = mean + min(1.0, 0.5 / radius(prm)) * (v - mean)
    return finish(B, v, prm)


def sema(B, T, p, t, prm):
    o = prm["octaves"]
    m, k = 0.0, 1.0
    while o >= k:
        n = noise4(B, T, [p[0] + 21.0 * k, p[1] + 11.0 * k, p[2] + 13.0 * k], t, prm)
        m = B.max(ramp(B, 1.0 - B.abs(n), 0.875, 0.124), m)
        k += 1.0
    n = noise4(B, T, [p[0] + 21.0 * k, p[1] + 11.0 * k, p[2] + 13.0 * k], t, prm)
    m = B.max(m, ramp(B, frac(o) * (1.0 - B.abs(n)), 0.875, 0.124))
    w = (m - 0.95) / 0.050000000000000044
    v = B.where(B.lt(w, 0.0), 0.0, B.min(1.0, w))
    v = v + (turb(B, T, [p[0] * 75.0, p[1] * 75.0, p[2] * 75.0], t, 1.0, prm.get("absolute"), prm) * 0.25 + 0.5) * 0.05
    if prm.get("radius", 0.0) > 0.0 and prm.get("detail", 1.0) > 0.0 and radius(prm) != 0.0:
        mean = octave_mean(o, 0.15, 0.5)
        v = mean + min(1.0, 0.5 / radius(prm)) * (v - mean)
    return v


def stupl(B, T, p, t, prm):
    a = turb(B, T, p, t, prm["octaves"], True, prm)
    n = noise4(B, T, p, t, prm)
    b = turb(B, T, [p[0] + n, p[1] - n, p[2] + n], t, limited(prm), False, prm)
    c = clamp01(B, (b + 2.0) * 0.25)
    lo, span = 0.5 - a, (a + 0.5) - (0.5 - a)
    r = (c - lo) / span
    rr = B.where(B.lt(r, 0.0), 0.0, B.min(1.0, r))
    v = B.where(B.le(B.abs(span), 0.0), B.where(B.le(lo, c), 1.0, 0.0), B.where(B.lt(rr, 1.0), smooth(rr), 1.0))
    return finish(B, v, prm)


def turbulence(B, T, p, t, prm):
    v = (turb(B, T, p, t, prm["octaves"], prm.get("absolute"), prm) + 1.75) / 3.5
    return B.where(B.lt(v, 0.0), 0.0, B.min(1.0, v))


def wavyturbulence(B, T, p, t, prm):
    n = noise4(B, T, p, t, prm) * 0.3
    a = turb(B, T, [p[0] + n, p[1] + n, p[2] + n], t * 0.2, min(12.0, limited(prm)), True, prm)
    d = 0.5 * a + 0.5 * a
    v = 0.5 * noise4(B, T, [p[0] + d, p[1] + d, p[2] + d], t, prm) + 0.5
    return finish(B, blend(v, prm, 0.5), prm)


def zada(B, T, p, t, prm):
    o = prm["octaves"]
    n = noise4(B, T, p, t, prm)
    y, z = p[1] - n, p[2] + n

    def level(x):
        r = B.abs(ridged(B, T, [x + n, y, z], min(12.0, o), prm))
        s = B.where(B.lt(r, 0.25), smooth(r * 4.0), 1.0)
        w = (B.pow(s, 0.0740006) - 0.6) / 0.4
        return B.where(B.lt(w, 0.0), 0.0, B.min(1.0, w))
    x, m, k = p[0], 0.0, 1.0
    while o >= k:
        m = B.max(level(x), m)
        x = x + 5.0
        k += 1.0
    v = B.max(frac(o) * level(x), m)
    if prm.get("radius", 0.0) > 0.0 and prm.get("detail", 1.0) > 0.0 and radius(prm) != 0.0:
        acc, term, kk = 0.0, 0.5, 1.0
        while o > kk:
            acc += term
            term *= 0.5
            kk += 1.0
        mean = acc + frac(o) * term
        v = mean + min(1.0, 0.5 / radius(prm)) * (v - mean)
    return finish(B, v, prm)


def pezo(B, T, p, t, prm):
    """Pezo: the product of ridge ramps stepping by 20 on every axis, against a 10x turbulence; the octaves of
    each under its own radius limit (0.5 / r and 0.05 / r)."""
    o0 = prm["octaves"]
    r = radius(prm)
    att = min(1.0, max(0.0, float(prm.get("detail", 1.0))))
    lim1 = 0.5 / r if r > 0 else 20.0
    lim2 = lim1 * 0.1 if r > 0 else 20.0
    tur = o0 if o0 <= lim2 else min(20.0, max(0.0, att * (lim2 - o0) + o0))
    o = o0
    if o0 > lim1:
        o = min(20.0, max(0.0, (lim1 - o0) * att + o0))
    amp, prod, k = 1.0, 1.0, 1.0

    def rp(n):
        return ramp(B, 1.0 - B.abs(n), 0.6, 0.4)
    while o >= k:
        prod = prod * rp(noise4(B, T, shift(p, k * 20.0), t, prm))
        amp *= 0.5
        k += 1.0
    last = rp(noise4(B, T, shift(p, k * 20.0), t, prm))
    fr = frac(o)
    a = amp + fr * (amp * 0.5 - amp)
    d = prod + fr * (prod * last - prod) - a
    w = (0.0 if lim1 < 0.0 else min(1.0, lim1))
    b = turb(B, T, [c * 10.0 for c in p], t, min(12.0, tur), True, prm)
    e = B.where(B.lt(b, -1.5), -0.25, B.where(B.ge(b, 1.5), 0.75, smooth((b + 1.5) / 3.0) - 0.25))
    q = lim1 * 0.1
    g = 0.0 if q < 0.0 else min(1.0, q)
    v = ((d * w + a) * 0.75 + 0.25) * (g * e + 0.25)
    v = B.where(B.lt(v, 0.0), 0.0, B.where(B.ge(v, 0.8), 1.0, smooth(v / 0.8)))
    return finish(B, v, prm)


def vl(B, T, p, t, prm):
    """VL Noise: the position warped by three offset noises (two, in the plane z = 0, for the 2D entry)."""
    if prm.get("dims") == 2:
        z0 = 0.0 * p[0]
        na = noise4(B, T, [p[0] + 13.0, p[1] - 1.0, z0 + 4.0], t, prm)
        nb = noise4(B, T, [p[0] - 2.0, p[1] + 7.0, z0 + 8.0], t, prm)
        v = noise4(B, T, [nb + p[0], p[1] + na, z0], t, prm) * 0.5 + 0.5
        return finish(B, blend(v, prm, 0.5), prm)
    n1 = noise4(B, T, [p[0] + 17.0, p[1] + 8.0, p[2] - 4.0], t, prm)
    n2 = noise4(B, T, [p[0] + 13.0, p[1] - 1.0, p[2] + 4.0], t, prm)
    n3 = noise4(B, T, [p[0] - 2.0, p[1] + 7.0, p[2] + 8.0], t, prm)
    v = noise4(B, T, [n3 + p[0], n2 + p[1], n1 + p[2]], t, prm) * 0.5 + 0.5
    return finish(B, blend(v, prm, 0.5), prm)


def _jitter(B, n):
    """A base-noise sample as a feature offset in [-0.5, 0.5]."""
    u = (n * 0.5 + 0.5 - 0.3) / 0.39999999999999997
    return B.where(B.lt(u, 0.0), -0.5, B.min(1.0, u) - 0.5)


def _vcell(B, T, p, t, prm, X, Y, Z):
    """One cell of the Voronoi search: the feature is the cell centre jittered by three base-noise
    samples at the cell's lattice point; returns its squared distance."""
    Xf, Yf, Zf = [B.floor(c) if not AL.const(c) else float(np.floor(c)) for c in (X, Y, Z)]
    n1 = noise4(B, T, [Xf - 18.0, Yf - 16.0, Zf + 23.0], t, prm)
    n2 = noise4(B, T, [Xf + 20.0, Yf - 10.0, Zf + 20.0], t, prm)
    n3 = noise4(B, T, [Xf, Yf, Zf], t, prm)
    fx, fy, fz = X + _jitter(B, n3), Y + _jitter(B, n2), Z + _jitter(B, n1)
    dy, dz, dx = fy - p[1], fz - p[2], fx - p[0]
    return (dz * dz + dy * dy) + dx * dx, fx, fy, fz


def _vcell2(B, T, p, t, prm, X, Y):
    """A cell of the 2D Voronoi search: two base-noise samples in the plane z = 0 jitter it."""
    Xf, Yf = [B.floor(c) if not AL.const(c) else float(np.floor(c)) for c in (X, Y)]
    z0 = 0.0 * p[0]
    na = noise4(B, T, [Xf + 20.0, Yf - 10.0, z0], t, prm)
    nb = noise4(B, T, [Xf, Yf, z0], t, prm)
    fx, fy = X + _jitter(B, nb), Y + _jitter(B, na)
    dy, dx = fy - p[1], fx - p[0]
    return (dy * dy + dx * dx) + 0.0, fx, fy, z0


def voronoi(B, T, p, t, prm, feature=False):
    """F1 and F2 over the 27 cells around the point (the 9 in the plane for the 2D entry), in a fixed order
    (x, then y, then z); with feature, also the nearest feature's position."""
    mask = float(prm.get("_mask", 1023))
    if prm.get("dims") == 2:
        c = [(B.floor(v) if not AL.const(v) else float(np.floor(v))) + 0.5 for v in p[:2]]
        cells = [(c[0] + dx, c[1] + dy) for dx in (-1.0, 0.0, 1.0) for dy in (-1.0, 0.0, 1.0)]
        name, fn = "classic_vcell2", lambda B, T, *a: _vcell2(B, T, a[:3], a[3], dict(prm, _mask=int(a[6])), *a[4:6])
    else:
        c = [(B.floor(v) if not AL.const(v) else float(np.floor(v))) + 0.5 for v in p]
        cells = [(c[0] + dx, c[1] + dy, c[2] + dz) for dx in (-1.0, 0.0, 1.0) for dy in (-1.0, 0.0, 1.0)
                 for dz in (-1.0, 0.0, 1.0)]
        name, fn = "classic_vcell", lambda B, T, *a: _vcell(B, T, a[:3], a[3], dict(prm, _mask=int(a[7])), *a[4:7])
    f1, f2, at = 1000.0, 1000.0, (0.0, 0.0, 0.0)
    for cell in cells:
        d, fx, fy, fz = B.group(name, T, fn, p[0], p[1], p[2], t, *cell, mask)
        first = B.gt(f1, d)
        f2 = B.where(first, f1, B.where(B.gt(f2, d), d, f2))
        f1 = B.where(first, d, f1)
        if feature:
            at = tuple(B.where(first, n, o) for n, o in zip((fx, fy, fz), at))
    return (B.sqrt(f1), B.sqrt(f2)) + ((at,) if feature else ())


def cellvoronoi(B, T, p, t, prm):
    """Cell Voronoi: the global noise (the 3D base noise on seed 665's tables) at the nearest feature
    + (10, 0, 0), as 0.5 + 0.5 n; Absolute does not apply."""
    at = voronoi(B, T, p, t, prm, feature=True)[2]
    G = B.tables((KEY, 665)) if hasattr(B, "tables") else Tables.of(665)
    return blend(0.5 + 0.5 * snoise3(B, G, at[0] + 10.0, at[1], at[2]), prm, 0.5)


def voronoi1(B, T, p, t, prm):
    return finish(B, blend(voronoi(B, T, p, t, prm)[0], prm, 0.5), prm)


def voronoi2(B, T, p, t, prm):
    return finish(B, blend(voronoi(B, T, p, t, prm)[1], prm, 0.75), prm)


def voronoi3(B, T, p, t, prm):
    f1, f2 = voronoi(B, T, p, t, prm)
    return finish(B, blend(f2 - f1, prm, 0.25), prm)


def displacedvoronoi(B, T, p, t, prm):
    """Displaced Voronoi: F1 at the position warped by three FBM lookups at 2.2x."""
    o = prm["octaves"]
    if prm.get("dims") == 2:
        y = p[1] + 0.15 * fbm(B, T, [(p[0] + 7.0) * 2.2, (p[1] + 9.0) * 2.2, (p[2] + 4.0) * 2.2], t, o, prm)
        x = p[0] + 0.15 * fbm(B, T, [p[0] * 2.2, p[1] * 2.2, 2.2 * p[2]], t, o, prm)
        return finish(B, blend(voronoi(B, T, [x, y, p[2]], t, prm)[0], prm, 0.5), prm)
    z = p[2] + fbm(B, T, [(p[0] + 8.0) * 2.2, (p[1] + 1.0) * 2.2, (p[2] + 12.0) * 2.2], t, o, prm) * 0.15
    b = fbm(B, T, [(p[0] + 7.0) * 2.2, (p[1] + 9.0) * 2.2, (p[2] + 4.0) * 2.2], t, o, prm)
    a = fbm(B, T, [p[0] * 2.2, p[1] * 2.2, 2.2 * p[2]], t, o, prm)
    q = [p[0] + a * 0.15, p[1] + b * 0.15, z]
    return finish(B, blend(voronoi(B, T, q, t, prm)[0], prm, 0.5), prm)


PI = 3.141592653589793


def _floor(B, v):
    return B.floor(v) if not AL.const(v) else float(np.floor(v))


def _var(B, c, like):
    """A constant passed as a value, so a shared group does not split per constant (a Value node in the node
    backend)."""
    if hasattr(B, "socket"):
        return B.var(c)
    return c + 0.0 * like


def _sparse_impulses(B, T, f0, f1, f2, f3, d0, d1, d2, d3, h, two_d):
    """The three impulses of one cell: f the point's fraction in its cell, d the cell's offset, h the cell's hash.
    Order of operations: f - (d + impulse), squares summed in axis order."""
    acc = 0.0
    for k in (0.0, 1.0, 2.0):
        ix, iy, iz, iw, w = B.impulse(T, B.mod(h + k, 256.0))
        if two_d:                                      # (x, y, time); the fourth coordinate is the weight
            w = iw
        dx, dy, dz = f0 - (d0 + ix), f1 - (d1 + iy), f2 - (d2 + iz)
        d2s = dx * dx + dy * dy + dz * dz
        if not two_d:
            dw = f3 - (d3 + iw)
            d2s = d2s + dw * dw
        j = B.min(B.max(B.floor(d2s * 100.0 + 0.5), 0.0), 401.0)
        acc = acc + B.where(B.lt(d2s, 4.0), B.sparse_kernel(T, j), 0.0) * w
    return acc


def _sparse_cell(B, T, f0, f1, f2, f3, i0, i1, i2, i3, d0, d1, d2, d3, mask):
    h = B.peachey(T, B.mod(i3 + d3, mask + 1.0))
    h = B.peachey(T, B.mod(i2 + d2 + h, 256.0))
    h = B.peachey(T, B.mod(i1 + d1 + h, 256.0))
    h = B.peachey(T, B.mod(i0 + d0 + h, 256.0))
    return _sparse_impulses(B, T, f0, f1, f2, f3, d0, d1, d2, d3, h, False)


def _sparse_cell2(B, T, f0, f1, f2, i0, i1, i2, d0, d1, d2, mask):
    """A cell of the 2D entry: (x, y, time), the time hashed first through Peachey[0]."""
    h = B.peachey(T, B.mod(B.peachey(T, 0.0) + B.mod(i2 + d2, mask + 1.0), 256.0))
    h = B.peachey(T, B.mod(i1 + d1 + h, 256.0))
    h = B.peachey(T, B.mod(i0 + d0 + h, 256.0))
    return _sparse_impulses(B, T, f0, f1, f2, 0.0, d0, d1, d2, 0.0, h, True)


def _sparse_column(B, T, f0, f1, f2, f3, i0, i1, i2, i3, d0, d1, d2, mask):
    acc = 0.0
    for d3 in (-2.0, -1.0, 0.0, 1.0, 2.0):
        acc = acc + B.group("classic_sparse_cell", T, _sparse_cell, f0, f1, f2, f3, i0, i1, i2, i3,
                            d0, d1, d2, _var(B, d3, f0), mask)
    return acc


def sparse(B, T, p, t, prm):
    """Sparse Convolution: three impulses in each of the 5^4 cells around the point (time the
    fourth axis), hashed through the Peachey table, each weighting a cubic kernel of its quantised squared distance;
    the sum / 3, as (v + 1) / 2. The 2D entry runs over the 5^3 cells of (x, y, time)."""
    mask = float((prm.get("_mask", 1023) & 255))
    q = list(p) + [t]
    I = [_floor(B, c) for c in q]
    f = [c - i for c, i in zip(q, I)]
    acc = 0.0
    offs = (-2.0, -1.0, 0.0, 1.0, 2.0)
    if prm.get("dims") == 2:
        for d0 in offs:
            for d1 in offs:
                for d2 in offs:
                    acc = acc + B.group("classic_sparse_cell2", T, _sparse_cell2, f[0], f[1], f[3], I[0], I[1], I[3],
                                        _var(B, d0, f[0]), _var(B, d1, f[0]), _var(B, d2, f[0]), mask)
    else:
        for d0 in offs:
            for d1 in offs:
                for d2 in offs:
                    acc = acc + B.group("classic_sparse_column", T, _sparse_column, f[0], f[1], f[2], f[3], I[0], I[1],
                                        I[2], I[3], _var(B, d0, f[0]), _var(B, d1, f[0]), _var(B, d2, f[0]), mask)
    v = (acc / 3.0 + 1.0) * 0.5
    return finish(B, blend(v, prm, 0.5), prm)


def fnoise(B, T, p, t, prm):
    """Fire's base noise: 4D gradient noise on the second tables, everything shifted by 10000, the
    lattice taken modulo 512 (time by the time period), smoothstep fade, no clamp; a shared group in the node
    backend."""
    return B.group("classic_fnoise", T, _fnoise, p[0], p[1], p[2], t, float(prm.get("_mask", 1023) & 511))


def _trunc(B, v):
    if AL.const(v):
        return float(np.trunc(v))
    return B.where(B.lt(v, 0.0), 0.0 - B.floor(0.0 - v), B.floor(v))


def _fnoise(B, T, x, y, z, t, mask):
    q = [c + 10000.0 for c in (x, y, z, t)]
    I = [_trunc(B, c) for c in q]
    f = [c - i for c, i in zip(q, I)]
    X, Y, Z = [B.mod(i, 512.0) if not AL.const(i) else float(int(i) & 511) for i in I[:3]]
    W0 = B.mod(I[3], mask + 1.0) if not AL.const(I[3]) else float(int(I[3]) & int(mask))
    W1 = B.mod(W0 + 1.0, mask + 1.0) if not AL.const(W0) else float((int(W0) + 1) & int(mask))
    c = {}
    for dx in (0, 1):
        a = B.perm2(T, B.mod(X + dx, 512.0) if not AL.const(X) else float((int(X) + dx) & 511))
        for dy in (0, 1):
            b = B.perm2(T, (B.mod(Y + dy, 512.0) if not AL.const(Y) else float((int(Y) + dy) & 511)) + a)
            for dz in (0, 1):
                h = B.perm2(T, b + (B.mod(Z + dz, 512.0) if not AL.const(Z) else float((int(Z) + dz) & 511)))
                for dw, W in ((0, W0), (1, W1)):
                    g = B.vec4(T, h + W)
                    c[dx, dy, dz, dw] = ((g[0] * (f[0] - dx) + g[1] * (f[1] - dy)) + g[2] * (f[2] - dz)
                                         + g[3] * (f[3] - dw))
    s = [fade(v) for v in f]

    def lerp(a, b, u):
        return a + u * (b - a)

    def xyz(dw):
        return lerp(lerp(lerp(c[0, 0, 0, dw], c[1, 0, 0, dw], s[0]), lerp(c[0, 1, 0, dw], c[1, 1, 0, dw], s[0]), s[1]),
                    lerp(lerp(c[0, 0, 1, dw], c[1, 0, 1, dw], s[0]), lerp(c[0, 1, 1, dw], c[1, 1, 1, dw], s[0]), s[1]), s[2])
    return lerp(xyz(0), xyz(1), s[3])


def fire(B, T, p, t, prm):
    """Fire: signed fBm of the Fire base noise, frequency doubling, amplitude 1 / frequency, unclamped; the
    time does not scale and Absolute does not apply."""
    o, f, s = prm["octaves"], 1.0, 0.0
    while o >= 1.0:
        s = s + fnoise(B, T, [c * f for c in p], t, prm) / f
        f += f
        o -= 1.0
    if o > 0.0:
        s = s + fnoise(B, T, [c * f for c in p], t, prm) * o / f
    return s


def electric(B, T, p, t, prm):
    """Electric: closed-form trigonometric turbulence, the radius doubling with the position."""
    x, y, z = p
    r = B.sqrt(x * x + y * y + z * z)
    tt = t * 0.1

    def term(x, y, z, r):
        a = r - t
        v22 = B.sin(tt + ((y + B.sin(tt + x)) + B.sin(a) * B.cos(tt + x) * PI * B.cos(tt + z)))
        v26 = (B.cos(y - tt) + x) + (B.cos(a) * B.sin(y - tt) * PI) * B.sin(z - tt)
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


def gaseous(B, T, p, t, prm):
    """Gaseous: closed-form trigonometric turbulence."""
    x, y, z = p
    r = B.sqrt(x * x + y * y + z * z)
    tt = t * 0.1
    H = 1.5707963267948966
    b0 = r + t

    def term(x, y, z):
        c = B.cos(b0 + H * B.cos(tt + x) + H * B.cos(tt + z))
        s = B.sin(b0 + H * B.sin(tt + y) + H * B.sin(tt + z))
        return B.abs(c * B.sin((tt + y) + c * H) + s * B.cos((x - tt) + s * H))
    amp, wsum, acc, o = 1.0, 0.0, 0.0, prm["octaves"]
    while o >= 1.0:
        wsum += amp
        acc = acc + amp * term(x, y, z)
        amp *= 0.5
        x, y, z = x + x, y + y, z + z
        o -= 1.0
    if o > 0.0:
        acc = acc + amp * o * term(x, y, z)
        wsum += amp * o
    return acc / (wsum + wsum) if wsum > 0 else acc


TYPES = {1: box, 2: blisteredturbulence, 3: buya, 4: cell, 5: cranal, 6: dents, 7: displacedturbulence, 8: fbm_class,
         9: hama, 10: luka, 11: mod, 12: naki, 13: perlin, 14: nutous, 15: ober, 16: pezo, 17: poxo, 19: sema,
         20: stupl, 21: turbulence, 22: vl, 23: wavyturbulence, 24: cellvoronoi, 25: displacedvoronoi, 26: sparse,
         27: voronoi1, 28: voronoi2, 29: voronoi3, 30: zada, 31: fire, 32: electric, 33: gaseous}
KEYS = [NAMES[t] for t in TYPES]
DEFAULTS = {"type": "noise", "seed": 665, "octaves": 4.0, "absolute": False, "radius": 0.25, "detail": 1.0,
            "lacunarity": 2.1, "gain": 0.5, "period": 0, "dims": 3, "time": 0.0}
KEY = "classic"


def params(prm=None, **kw):
    """Every setting, complete, from a dict and / or keywords (keywords win). The type becomes its internal number."""
    given = dict(prm or {}, **kw)
    unknown = sorted(k for k in given if k not in DEFAULTS and not k.startswith("_"))
    if unknown:
        raise ValueError("unknown settings: %s; known: %s" % (", ".join(unknown), ", ".join(DEFAULTS)))
    p = dict(DEFAULTS, **given)
    p["type"] = type_id(p["type"], TYPES)
    p["seed"], p["octaves"], p["dims"] = int(p["seed"]), float(p["octaves"]), int(p["dims"])
    p["_mask"] = int(p["period"]) if p["period"] else 1023
    if p["dims"] not in (2, 3):
        raise ValueError("dims is 2 or 3, not %r" % p["dims"])
    return p


def noise(B, x, y, z, prm, t=0.0):
    """The noise of the settings at (x, y, z) and time t."""
    T = B.tables((KEY, prm["seed"])) if hasattr(B, "tables") else Tables.of(prm["seed"])
    return TYPES[prm["type"]](B, T, [x, y, z], t, prm)


def evaluate(points, prm=None, **kw):
    """The noise at N points with numpy (points: N x 3 noise-space positions), in double precision."""
    prm = params(prm, **kw)
    q = np.asarray(points, np.float64)
    B = Numpy()
    with np.errstate(all="ignore"):
        return np.asarray(noise(B, q[:, 0], q[:, 1], q[:, 2], prm, prm["time"]), np.float64) + 0 * q[:, 0]
