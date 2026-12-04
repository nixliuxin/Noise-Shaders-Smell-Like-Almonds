"""Blender shader nodes for every set: the node backend of almonds.almond, almonds.fractal and almonds.classic.

    from almonds import blender
    group = blender.node_group("almond", type="ober", seed=123, octaves=3)        # a reusable node group
    node = blender.add_to_material(material, "almond", type="buya", seed=7)       # wired to object coordinates
    node = blender.add_to_material(material, "fractal", type="turbulence", octaves=5, scale=4.0)
    socket = blender.build(node_tree, position_socket, "classic", params)          # the raw value, inside a tree

The noise code runs unchanged; every operation becomes a Math node. A seed's tables are one generated float image
read with closest-pixel lookups, so the result is the noise itself, not an approximation. Repeated pieces (the base
noises, the Voronoi search) are node groups shared per seed and constant arguments. Only plain shader nodes: Cycles
runs it on the GPU without OSL.
"""
import bpy
import numpy as np

from . import almond as AL
from . import classic as CL
from . import fractal as FR

W, H = 2048, 6                      # table image: columns = index, rows = table
ROW_PERM, ROW_GRAD4, ROW_GRAD3, ROW_RAND, ROW_IMPULSE, ROW_WEIGHT = 0, 1, 2, 3, 4, 5
# The Classic set adds rows: the Peachey permutation, the Cell values, the second permutation, the 4D unit vectors
# and the quantised Sparse Convolution kernel
ROW_PEACHEY, ROW_CELL, ROW_PERM2, ROW_VEC4, ROW_KERNEL = 6, 7, 8, 9, 10
H_CLASSIC = 11
GRAD_SCALE_CLASSIC = 1.5            # the classic gradients have length 1.5; stored / 1.5


def is_c(x):
    return isinstance(x, (int, float, np.floating, np.integer)) and not isinstance(x, bool)


class V:
    """A float socket in the backend's tree, with Python operators building Math nodes."""
    __slots__ = ("b", "s")

    def __init__(self, b, s):
        self.b, self.s = b, s

    def __add__(self, o):
        return self.b.op("ADD", self, o)

    def __radd__(self, o):
        return self.b.op("ADD", o, self)

    def __sub__(self, o):
        return self.b.op("SUBTRACT", self, o)

    def __rsub__(self, o):
        return self.b.op("SUBTRACT", o, self)

    def __mul__(self, o):
        return self.b.op("MULTIPLY", self, o)

    def __rmul__(self, o):
        return self.b.op("MULTIPLY", o, self)

    def __truediv__(self, o):
        return self.b.op("DIVIDE", self, o)

    def __rtruediv__(self, o):
        return self.b.op("DIVIDE", o, self)

    def __neg__(self):
        return self.b.op("MULTIPLY", self, -1.0)

    def __pow__(self, e):
        if e == 2:
            return self * self
        return self.b.pow(self, e)


def is_classic(seed):
    return isinstance(seed, tuple) and seed[0] == CL.KEY


def numpy_tables(seed):
    """A seed's Almond tables, the Fractal set's tables for the key fractal.KEY, or the Classic tables for
    ("classic", seed)."""
    if is_classic(seed):
        return CL.Tables.of(int(seed[1]))
    return FR.Tables.of() if seed == FR.KEY else AL.Tables.of(int(seed))


def table_key(seed):
    if is_classic(seed):
        return (CL.KEY, int(seed[1]))
    return seed if seed == FR.KEY else int(seed)


class SeedTables:
    """What the noise code passes around as its tables: the seed (or the Fractal set's key), its numpy tables and
    its image (and, for the Fractal set, the Cell lookup image)."""

    def __init__(self, seed, image, cells=None):
        self.seed = table_key(seed)
        self.np = numpy_tables(seed)
        self.image = image
        self.cells = cells
        self.grad_scale = GRAD_SCALE_CLASSIC if is_classic(seed) else 1.0
        self.height = H_CLASSIC if is_classic(seed) else H


def image_rows(T):
    """float32 (6, 2048, 4): perm, grad4, grad3, rand, Sparse Convolution impulse positions and weights. Alpha only
    ever holds values in [0, 1]: the 4D gradient's w (-1, 0, 1) is stored as (w + 1) / 2."""
    rows = np.zeros((H, W, 4), np.float32)
    rows[ROW_PERM, :, 0] = T.perm
    rows[ROW_GRAD4, :, :3] = T.grad4[:, :3]
    rows[ROW_GRAD4, :, 3] = (T.grad4[:, 3] + 1.0) * 0.5
    rows[ROW_GRAD3, :, :3] = T.grad3
    rows[ROW_RAND, :len(T.rand)] = T.rand
    rows[ROW_IMPULSE, :len(T.sparse)] = T.sparse[:, :4]
    rows[ROW_WEIGHT, :len(T.sparse), 0] = T.sparse[:, 4]
    return rows


def _packed_image(name, rows, key):
    h, w = rows.shape[:2]
    img = bpy.data.images.get(name)
    if img is not None and tuple(img.size) == (w, h):
        return img
    img = bpy.data.images.new(name, width=w, height=h, alpha=True, float_buffer=True, is_data=True)
    img.colorspace_settings.name = "Non-Color"
    img.alpha_mode = "CHANNEL_PACKED"
    img.pixels.foreach_set(rows.reshape(-1))
    img.file_format = "OPEN_EXR"
    img.pack()
    img.use_half_precision = False      # packing makes it an EXR file image, which Cycles would otherwise load as half floats
    img["almonds_tables"] = key
    return img


def classic_image_rows(T):
    """float32 (11, 2048, 4): the Almond layout for the Classic tables (gradients / 1.5), then the Classic rows."""
    rows = np.zeros((H_CLASSIC, W, 4), np.float32)
    g = T.grad[:W] / GRAD_SCALE_CLASSIC
    rows[ROW_PERM, :, 0] = T.perm[:W]
    rows[ROW_GRAD4, :, :3] = g[:, :3]
    rows[ROW_GRAD4, :, 3] = (g[:, 3] + 1.0) * 0.5
    rows[ROW_IMPULSE, :256] = T.impulse[:, :4]
    rows[ROW_WEIGHT, :256, 0] = T.impulse[:, 4]
    rows[ROW_PEACHEY, :256, 0] = T.peachey
    rows[ROW_CELL, :256, 0] = T.cell
    rows[ROW_PERM2, :len(T.perm2), 0] = T.perm2
    rows[ROW_VEC4, :len(T.vec4), :3] = T.vec4[:, :3]
    rows[ROW_VEC4, :len(T.vec4), 3] = (T.vec4[:, 3] + 1.0) * 0.5
    rows[ROW_KERNEL, :len(CL.SPARSE_KERNEL), 0] = CL.SPARSE_KERNEL
    return rows


def table_image(seed):
    """The seed's lookup image (an Almond seed's, the Fractal set's, or a Classic seed's), generated once per Blender
    file and packed so it travels with the .blend."""
    key = table_key(seed)
    if is_classic(seed):
        return _packed_image("almonds classic tables %d" % key[1], classic_image_rows(numpy_tables(seed)),
                             "classic %d" % key[1])
    return _packed_image("almonds tables %s" % key, image_rows(numpy_tables(seed)), key)


def cell_image():
    """The Fractal set's Cell features: the integer hash of the 128^3 cells around the origin as a 2048 x 1024
    lookup."""
    return _packed_image("almonds fractal cells", FR.cell_image_rows(), "fractal cells")


SHARED = {"groups": {}, "tables": {}}     # node groups and table images of this Blender session, reused across materials


def alive(idblock):
    try:
        idblock.name
        return True
    except ReferenceError:
        return False


class Nodes:
    """The backend: builds into one node tree (a material's or a node group's)."""

    def __init__(self, tree, shared=None):
        self.tree = tree
        self.shared = shared if shared is not None else SHARED
        self.n = 0
        self._lookup_rows = {}

    # ---- plumbing
    def node(self, kind):
        nd = self.tree.nodes.new(kind)
        nd.location = (-200 * (self.n // 40), -40 * (self.n % 40))
        nd.hide = True
        self.n += 1
        return nd

    def link(self, v, sock):
        if isinstance(v, V):
            self.tree.links.new(v.s, sock)
        else:
            sock.default_value = float(v)

    def split(self, position):
        """x, y, z values of a vector socket (or of a constant vector)."""
        sep = self.node("ShaderNodeSeparateXYZ")
        if isinstance(position, bpy.types.NodeSocket):
            self.tree.links.new(position, sep.inputs[0])
        else:
            sep.inputs[0].default_value = tuple(position)[:3]
        return V(self, sep.outputs[0]), V(self, sep.outputs[1]), V(self, sep.outputs[2])

    def var(self, c):
        """A constant as a value (a Value node), never folded."""
        val = self.node("ShaderNodeValue")
        val.outputs[0].default_value = float(c)
        return V(self, val.outputs[0])

    def socket(self, v):
        """A value as a socket of this tree (a constant becomes a Value node)."""
        if isinstance(v, V):
            return v.s
        val = self.node("ShaderNodeValue")
        val.outputs[0].default_value = float(v)
        return val.outputs[0]

    def tables(self, seed):
        key = table_key(seed)
        t = self.shared["tables"].get(key)
        if t is None or not alive(t.image) or (t.cells is not None and not alive(t.cells)):
            t = self.shared["tables"][key] = SeedTables(seed, table_image(seed), cell_image() if key == FR.KEY else None)
        return t

    def op(self, op, a, b=None, c=None):
        if is_c(a) and (b is None or is_c(b)) and (c is None or is_c(c)):
            return fold(op, a, b, c)
        if op == "ADD" and is_c(b) and b == 0.0:
            return a
        if op == "ADD" and is_c(a) and a == 0.0:
            return b
        if op == "SUBTRACT" and is_c(b) and b == 0.0:
            return a
        if op == "MULTIPLY" and is_c(b) and b == 1.0:
            return a
        if op == "MULTIPLY" and is_c(a) and a == 1.0:
            return b
        if op == "MULTIPLY" and ((is_c(a) and a == 0.0) or (is_c(b) and b == 0.0)):
            return 0.0
        if op == "DIVIDE" and is_c(b) and b == 1.0:
            return a
        nd = self.node("ShaderNodeMath")
        nd.operation = op
        nd.use_clamp = False
        self.link(a, nd.inputs[0])
        if b is not None:
            self.link(b, nd.inputs[1])
        if c is not None:
            self.link(c, nd.inputs[2])
        return V(self, nd.outputs[0])

    # ---- the backend interface the noise code uses
    def floor(self, x):
        return self.op("FLOOR", x)

    def abs(self, x):
        return self.op("ABSOLUTE", x)

    def sqrt(self, x):
        return self.op("SQRT", x)

    def sin(self, x):
        return self.op("SINE", x)

    def cos(self, x):
        return self.op("COSINE", x)

    def min(self, a, b):
        return self.op("MINIMUM", a, b)

    def max(self, a, b):
        return self.op("MAXIMUM", a, b)

    def pow(self, a, e):
        return self.op("POWER", a, e)

    def mod(self, x, n):
        return self.op("FLOORED_MODULO", x, n)

    def lt(self, a, b):
        return self.op("LESS_THAN", a, b)

    def gt(self, a, b):
        return self.op("GREATER_THAN", a, b)

    def le(self, a, b):
        return self.not_(self.gt(a, b))

    def ge(self, a, b):
        return self.not_(self.lt(a, b))

    def and_(self, a, b):
        if a is True:
            return b
        if b is True:
            return a
        return self.op("MULTIPLY", a, b)

    def or_(self, a, b):
        return self.op("MAXIMUM", a, b)

    def not_(self, a):
        return self.op("SUBTRACT", 1.0, a)

    def where(self, m, a, b):
        """a where m is 1, b where it is 0, exactly: a * m + b * (1 - m) (all values finite)."""
        if is_c(m):
            return a if m else b
        if is_c(a) and is_c(b) and a == b:
            return a
        keep = self.op("MULTIPLY", b, self.not_(m)) if not (is_c(b) and b == 0.0) else 0.0
        if is_c(a) and a == 0.0:
            return keep
        return self.op("MULTIPLY_ADD", a, m, keep)

    def _lookup(self, T, row, i, channels):
        if is_c(i):
            k = int(i)
            table = {ROW_PERM: lambda: T.np.perm[k:k + 1], ROW_GRAD4: lambda: T.np.grad4[k],
                     ROW_GRAD3: lambda: T.np.grad3[k], ROW_RAND: lambda: T.np.rand[k],
                     ROW_IMPULSE: lambda: T.np.sparse[k, :4], ROW_WEIGHT: lambda: T.np.sparse[k, 4:5],
                     ROW_PEACHEY: lambda: T.np.peachey[k:k + 1], ROW_CELL: lambda: T.np.cell[k:k + 1],
                     ROW_PERM2: lambda: T.np.perm2[k:k + 1], ROW_VEC4: lambda: T.np.vec4[k],
                     ROW_KERNEL: lambda: CL.SPARSE_KERNEL[k:k + 1]}[row]()
            vals = tuple(float(v) for v in np.atleast_1d(table).astype(np.float32))
            return vals[:channels] if channels > 1 else vals[0]
        tex = self.node("ShaderNodeTexImage")
        tex.image = T.image
        tex.interpolation = "Closest"
        tex.extension = "EXTEND"
        vec = self.node("ShaderNodeCombineXYZ")
        self.link(self.op("MULTIPLY_ADD", i, 1.0 / W, 0.5 / W), vec.inputs[0])
        vec.inputs[1].default_value = (row + 0.5) / T.height
        self.tree.links.new(vec.outputs[0], tex.inputs["Vector"])
        if channels == 1:
            sep = self.node("ShaderNodeSeparateColor")
            self.tree.links.new(tex.outputs["Color"], sep.inputs[0])
            return V(self, sep.outputs[0])
        sep = self.node("ShaderNodeSeparateColor")
        self.tree.links.new(tex.outputs["Color"], sep.inputs[0])
        out = [V(self, sep.outputs[k]) for k in range(3)]
        if channels == 4:
            alpha = V(self, tex.outputs["Alpha"])
            out.append(self.op("MULTIPLY_ADD", alpha, 2.0, -1.0) if row in (ROW_GRAD4, ROW_VEC4) else alpha)
        if row == ROW_GRAD4 and T.grad_scale != 1.0:
            out = [self.op("MULTIPLY", c, T.grad_scale) for c in out]
        return tuple(out)

    def perm(self, T, i):
        return self._lookup(T, ROW_PERM, i, 1)

    def grad4(self, T, i):
        return self._lookup(T, ROW_GRAD4, i, 4)

    def grad3(self, T, i):
        return self._lookup(T, ROW_GRAD3, i, 3)

    def rand(self, T, i):
        return self._lookup(T, ROW_RAND, i, 4)

    def impulse(self, T, i):
        return self._lookup(T, ROW_IMPULSE, i, 4) + (self._lookup(T, ROW_WEIGHT, i, 1),)

    def peachey(self, T, i):
        return self._lookup(T, ROW_PEACHEY, i, 1)

    def cellvalue(self, T, i):
        return self._lookup(T, ROW_CELL, i, 1)

    def perm2(self, T, i):
        return self._lookup(T, ROW_PERM2, i, 1)

    def vec4(self, T, i):
        return self._lookup(T, ROW_VEC4, i, 4)

    def sparse_kernel(self, T, i):
        return self._lookup(T, ROW_KERNEL, i, 1)

    def fractal_cell(self, T, X, Y, Z):
        """Fractal set: the feature offsets of the cell (X, Y, Z) from the Cell lookup image (cells within 64 of the
        origin on each axis are exact; further out the table repeats)."""
        h, n = FR.CELLS // 2, float(FR.CELLS)
        if is_c(X) and is_c(Y) and is_c(Z):
            u = FR.cell_offsets(np.int64(X), np.int64(Y), np.int64(Z))
            return tuple(float(c) for c in u)
        idx = self.op("ADD", self.op("ADD", self.mod(X + h, n), self.op("MULTIPLY", self.mod(Y + h, n), n)),
                      self.op("MULTIPLY", self.mod(Z + h, n), n * n))
        rows = FR.CELLS ** 3 // 2048
        tex = self.node("ShaderNodeTexImage")
        tex.image = T.cells
        tex.interpolation = "Closest"
        tex.extension = "EXTEND"
        vec = self.node("ShaderNodeCombineXYZ")
        col = self.mod(idx, 2048.0)
        self.link(self.op("MULTIPLY_ADD", col, 1.0 / 2048, 0.5 / 2048), vec.inputs[0])
        self.link(self.op("MULTIPLY_ADD", self.floor(self.op("MULTIPLY", idx, 1.0 / 2048)), 1.0 / rows, 0.5 / rows),
                  vec.inputs[1])
        self.tree.links.new(vec.outputs[0], tex.inputs["Vector"])
        sep = self.node("ShaderNodeSeparateColor")
        self.tree.links.new(tex.outputs["Color"], sep.inputs[0])
        return tuple(V(self, sep.outputs[k]) for k in range(3))

    def group(self, name, T, fn, *args):
        """fn(backend, T, *args) as a shared node group: one per name, seed and constant arguments."""
        consts = tuple(float(a) if is_c(a) else None for a in args)
        key = (name, T.seed, consts)
        groups = self.shared["groups"]
        entry = groups.get(key)
        if entry is None or not alive(entry[0]):
            entry = groups[key] = self._make_group(name, T, fn, consts)
        ng, n_out = entry
        gn = self.node("ShaderNodeGroup")
        gn.node_tree = ng
        k = 0
        for a, c in zip(args, consts):
            if c is None:
                self.link(a, gn.inputs[k])
                k += 1
        outs = tuple(V(self, gn.outputs[j]) for j in range(n_out))
        return outs if n_out > 1 else outs[0]

    def _make_group(self, name, T, fn, consts):
        label = "almonds %s %s %s" % (name, T.seed, "".join("c" if c is not None else "v" for c in consts))
        ng = bpy.data.node_groups.new(label, "ShaderNodeTree")
        gin = ng.nodes.new("NodeGroupInput")
        gout = ng.nodes.new("NodeGroupOutput")
        sub = Nodes(ng, self.shared)
        args, k = [], 0
        for c in consts:
            if c is None:
                ng.interface.new_socket("in%d" % k, in_out="INPUT", socket_type="NodeSocketFloat")
                args.append(V(sub, gin.outputs[k]))
                k += 1
            else:
                args.append(c)
        res = fn(sub, T, *args)
        res = res if isinstance(res, tuple) else (res,)
        for j, r in enumerate(res):
            ng.interface.new_socket("out%d" % j, in_out="OUTPUT", socket_type="NodeSocketFloat")
        for j, r in enumerate(res):
            sub.link(r, gout.inputs[j])
        gout.location = (400, 0)
        gin.location = (-200 * (sub.n // 40 + 2), 0)
        return ng, len(res)


def fold(op, a, b, c):
    a = float(a)
    b = None if b is None else float(b)
    import math
    f = {
        "ADD": lambda: a + b, "SUBTRACT": lambda: a - b, "MULTIPLY": lambda: a * b,
        "DIVIDE": lambda: a / b if b else 0.0, "FLOOR": lambda: math.floor(a), "ABSOLUTE": lambda: abs(a),
        "SQRT": lambda: math.sqrt(a) if a > 0 else 0.0, "SINE": lambda: math.sin(a), "COSINE": lambda: math.cos(a),
        "MINIMUM": lambda: min(a, b), "MAXIMUM": lambda: max(a, b),
        "POWER": lambda: a ** b if a > 0 or float(b).is_integer() else 0.0,
        "FLOORED_MODULO": lambda: a - b * math.floor(a / b) if b else 0.0,
        "LESS_THAN": lambda: 1.0 if a < b else 0.0, "GREATER_THAN": lambda: 1.0 if a > b else 0.0,
        "MULTIPLY_ADD": lambda: a * b + float(c),
    }[op]
    return float(np.float32(f()))


# ------------------------------------------------------------------ the interface
SETS = {"almond": AL, "fractal": FR, "classic": CL}

# Inputs of each set's node group besides Vector (and Time when animated): (socket name, setting, minimum, maximum).
# The other settings are built in, one group per combination.
INPUTS = {
    "almond": (("Lacunarity", "lacunarity", 0.0, 100.0), ("Gain", "gain", -10.0, 10.0),
               ("Cycles", "cycles", 0.0, 100.0), ("Low Clip", "low_clip", -10.0, 10.0),
               ("High Clip", "high_clip", -10.0, 10.0), ("Brightness", "brightness", -10.0, 10.0),
               ("Contrast", "contrast", -10.0, 1.0)),
    "fractal": (("Gain", "gain", -100.0, 100.0), ("Lacunarity", "lacunarity", -100.0, 100.0),
                ("Distort", "distort", -100.0, 100.0), ("Distort Scale", "distort_scale", -100.0, 100.0),
                ("Low", "low", -10.0, 10.0), ("High", "high", -10.0, 10.0), ("Bias", "bias", 0.0, 1.0)),
    "classic": (),
}
# What a build may take as sockets (wired values).
WIRED = {"almond": ("lacunarity", "gain"), "fractal": ("gain", "lacunarity", "distort", "distort_scale"),
         "classic": ()}


def _settings(noise_set, prm, kw):
    if noise_set not in SETS:
        raise ValueError("unknown set %r; known: %s" % (noise_set, ", ".join(SETS)))
    p = SETS[noise_set].params(prm, **kw)
    if noise_set == "almond" and not AL.supported(p):
        raise ValueError("%s is not in the %s profile with dims %d and radius %g"
                         % (AL.NAMES[p["type"]], p["profile"], p["dims"], p["radius"]))
    return p


def _structural(noise_set, p):
    if noise_set == "classic":
        return tuple(sorted((k, v) for k, v in p.items() if k not in ("time", "_mask")))
    return tuple(p[k] for k in SETS[noise_set].STRUCTURAL)


def _label(noise_set, p, animated):
    if noise_set == "fractal":
        kind = {v: k for k, v in FR.TYPES.items()}[p["type"]]
        return "Fractal Noise %s%s%s%s" % (kind, " octaves %d" % p["octaves"] if kind != "cell" else "",
                                           " invert" if p["invert"] else "", " animated" if animated else "")
    title = AL.NAMES[p["type"]].replace("_", " ")
    extras = ""
    if noise_set == "almond":
        extras = "%s%s%s%s%s" % (" exponent %g" % p["exponent"] if "voronoi" in title else "",
                                 " absolute" if p["absolute"] else "", " shader" if p["profile"] == "shader" else "",
                                 " 2D" if p["dims"] == 2 else "", " radius %g" % p["radius"] if p["radius"] else "")
    else:
        extras = "%s%s%s" % (" absolute" if p["absolute"] else "", " 2D" if p["dims"] == 2 else "",
                             " radius %g" % p["radius"] if p["radius"] else "")
    return "%s Noise %s seed %d octaves %g%s%s" % (noise_set.title(), title, p["seed"], p["octaves"], extras,
                                                    " animated" if animated else "")


def _factor(noise_set, B, raw, p):
    if noise_set == "almond":
        return AL.post(B, AL.cycles(B, raw, p["cycles"]), p)
    if noise_set == "fractal":
        return FR.post(B, raw, p)
    return raw


def build(tree, position, noise_set, prm, shared=None, time=0.0):
    """The raw value of a set (before its output settings) at a noise-space position socket, built into tree.
    prm: settings as the set's params() takes them; the values WIRED lists may be sockets, and so may time."""
    B = Nodes(tree, shared)
    x, y, z = B.split(position)
    p = dict(prm)
    sockets = {k: p.pop(k) for k in WIRED[noise_set] if isinstance(p.get(k), bpy.types.NodeSocket)}
    p = _settings(noise_set, p, {})
    for k, sock in sockets.items():
        p[k] = V(B, sock)
    t = V(B, time) if isinstance(time, bpy.types.NodeSocket) else time
    return B.socket(SETS[noise_set].noise(B, x, y, z, p, t))


def node_group(noise_set, prm=None, animated=False, name=None, shared=None, **kw):
    """A shader node group of a set that any material can use.

    In: Vector (the noise-space position), the set's INPUTS (their defaults are the given values), and Time when
    animated. Out: Fac (0..1, after the set's output settings) and Value (the raw noise). The other settings are
    built in: the same combination returns the same group."""
    p = _settings(noise_set, prm, kw)
    shared = shared if shared is not None else SHARED
    key = ("node_group", noise_set) + _structural(noise_set, p) + (bool(animated),)
    entry = shared["groups"].get(key)
    if entry is not None and alive(entry[0]):
        return entry[0]
    ng = bpy.data.node_groups.new(name or _label(noise_set, p, animated), "ShaderNodeTree")
    ng.interface.new_socket("Vector", in_out="INPUT", socket_type="NodeSocketVector")
    for sock_name, setting, lo, hi in INPUTS[noise_set]:
        item = ng.interface.new_socket(sock_name, in_out="INPUT", socket_type="NodeSocketFloat")
        item.default_value = float(p[setting])
        item.min_value, item.max_value = lo, hi
    if animated:
        ng.interface.new_socket("Time", in_out="INPUT", socket_type="NodeSocketFloat")
    for sock_name in ("Fac", "Value"):
        ng.interface.new_socket(sock_name, in_out="OUTPUT", socket_type="NodeSocketFloat")
    gin, gout = ng.nodes.new("NodeGroupInput"), ng.nodes.new("NodeGroupOutput")
    B = Nodes(ng, shared)
    x, y, z = B.split(gin.outputs["Vector"])
    q = dict(p)
    for sock_name, setting, lo, hi in INPUTS[noise_set]:
        q[setting] = V(B, gin.outputs[sock_name])
    raw = SETS[noise_set].noise(B, x, y, z, q, V(B, gin.outputs["Time"]) if animated else p.get("time", 0.0))
    B.link(_factor(noise_set, B, raw, q), gout.inputs["Fac"])
    B.link(raw, gout.inputs["Value"])
    gout.location = (400, 0)
    gin.location = (-200 * (B.n // 40 + 2), 0)
    shared["groups"][key] = (ng, 2)
    return ng


def add_to_material(material, noise_set, prm=None, scale=1.0, offset=(0.0, 0.0, 0.0), source="object",
                    animated=False, **kw):
    """Put a set's node group into material, its Vector wired to source x scale + offset: source is "object" (the
    object's coordinates) or "world" (the shading position). scale is a number or three. Returns the group node;
    connect its Fac or Value output."""
    nt = material.node_tree
    if source not in ("object", "world"):
        raise ValueError("source is \"object\" or \"world\", not %r" % source)
    src = nt.nodes.new("ShaderNodeTexCoord").outputs["Object"] if source == "object" else \
        nt.nodes.new("ShaderNodeNewGeometry").outputs["Position"]
    mul = nt.nodes.new("ShaderNodeVectorMath")
    mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = tuple(scale) if isinstance(scale, (tuple, list)) else (float(scale),) * 3
    nt.links.new(src, mul.inputs[0])
    add = nt.nodes.new("ShaderNodeVectorMath")
    add.operation = "ADD"
    add.inputs[1].default_value = tuple(offset)
    nt.links.new(mul.outputs[0], add.inputs[0])
    group = nt.nodes.new("ShaderNodeGroup")
    group.node_tree = node_group(noise_set, prm, animated=animated, **kw)
    group.label = group.node_tree.name
    nt.links.new(add.outputs[0], group.inputs["Vector"])
    return group
