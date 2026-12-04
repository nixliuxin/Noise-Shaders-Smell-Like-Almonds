"""Check the Blender node build of a set against the numpy evaluation of the same code, pixel by pixel.

    blender -b --factory-startup -P tools/check_blender.py -- <out dir> [--set almond|fractal|classic]
        [--types hama,ober,...] [--octaves 5] [--seed 123] [--exponent 2] [--profile render|shader] [--dims 3|2]
        [--radius 0] [--absolute] [--time 0.37] [--cpu] [--save-blend] [--group]

Renders each type on an orthographic plane with Cycles (one sample per pixel, near-zero filter width, emission = the
noise value) and compares every pixel with the set's noise() at the pixel centre. --group builds the material with
blender.add_to_material() instead (the reusable node group, its inputs set away from their defaults) and compares its
Fac output with the set's evaluate() under the same settings. The Fractal set runs a fixed list of cases. The Classic
set computes in double precision in numpy and in float32 in the nodes. Writes <out>/check.json and one EXR per type.
"""
import json
import os
import sys
import time

import bpy
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from almonds import almond, blender, classic, fractal  # noqa: E402

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
out_dir = os.path.abspath(argv[0])
opt = {argv[i][2:]: argv[i + 1] for i in range(1, len(argv) - 1)
       if argv[i].startswith("--") and not argv[i + 1].startswith("--")}
flags = {a[2:] for a in argv if a.startswith("--")}
noise_set = opt.get("set", "almond")
profile, dims, radius = opt.get("profile", "render"), int(opt.get("dims", 3)), float(opt.get("radius", 0.0))
octaves, seed = float(opt.get("octaves", 5.0)), int(opt.get("seed", 123))
t_now = float(opt.get("time", 0.0 if noise_set == "almond" else 0.37))
RES = int(opt.get("res", 128))
SPAN = float(opt.get("span", 2.5))          # noise units across the frame
FRACTAL_CASES = {
    "cell": dict(type="cell"),
    "fractal": dict(type="fractal", octaves=4, gain=1.7, lacunarity=2.3),
    "turbulence": dict(type="turbulence", octaves=3),
    "fractal_distort": dict(type="fractal", octaves=2, distort=1.5, distort_scale=0.6),
    "turbulence_remap": dict(type="turbulence", octaves=3, low=0.1, high=0.8, bias=0.3, invert=True),
}


def settings(name):
    """The settings of one check: the type name and the command line's settings."""
    if noise_set == "fractal":
        return dict(FRACTAL_CASES[name], time=t_now)
    if noise_set == "classic":
        return dict(type=name, seed=seed, octaves=octaves, radius=radius, detail=1.0, dims=dims,
                    absolute="absolute" in flags, time=t_now)
    return dict(type=name, seed=seed, octaves=octaves, lacunarity=2.1, gain=0.5,
                exponent=float(opt.get("exponent", 2.0)), absolute="absolute" in flags, profile=profile, dims=dims,
                radius=radius, time=t_now)


if "types" in opt:
    names = opt["types"].split(",")
elif noise_set == "fractal":
    names = list(FRACTAL_CASES)
elif noise_set == "classic":
    names = list(classic.KEYS)
else:
    names = [k for k in almond.KEYS if almond.supported(almond.params(settings(k)))]
module = {"almond": almond, "fractal": fractal, "classic": classic}[noise_set]
os.makedirs(out_dir, exist_ok=True)

scene = bpy.context.scene
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
scene.render.engine = "CYCLES"
cy = scene.cycles
cy.samples = 1
cy.use_denoising = False
cy.use_adaptive_sampling = False
cy.filter_width = 0.01
cy.max_bounces = 0
cy.seed = 0
if "cpu" in flags:
    cy.device = "CPU"
else:
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = kind
            prefs.get_devices()
            if any(d.type == kind for d in prefs.devices):
                for d in prefs.devices:
                    d.use = d.type == kind
                cy.device = "GPU"
                break
        except TypeError:
            continue
scene.render.resolution_x = scene.render.resolution_y = RES
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "OPEN_EXR"
scene.render.image_settings.color_depth = "32"
scene.view_settings.view_transform = "Standard"
world = bpy.data.worlds.new("black")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0
scene.world = world

bpy.ops.mesh.primitive_plane_add(size=SPAN, location=(0, 0, 0))
plane = bpy.context.active_object
cam_data = bpy.data.cameras.new("cam")
cam_data.type = "ORTHO"
cam_data.ortho_scale = SPAN
cam = bpy.data.objects.new("cam", cam_data)
cam.location = (0, 0, 5)
scene.collection.objects.link(cam)
scene.camera = cam

# pixel centres in noise units (the plane's object coordinates are noise space here)
j, i = np.mgrid[:RES, :RES]
px = (-SPAN / 2 + (i + 0.5) * SPAN / RES).astype(np.float32).ravel()
py = (SPAN / 2 - (j + 0.5) * SPAN / RES).astype(np.float32).ravel()
pz = np.zeros_like(px)
pts = np.stack([px, py, pz], 1)

results = []
shared = {"groups": {}, "tables": {}}
for k, name in enumerate(names):
    prm = settings(name)
    if "group" in flags and noise_set == "almond":
        prm.update(lacunarity=2.3, gain=0.6, cycles=1.7, low_clip=0.1, high_clip=0.9, brightness=0.05, contrast=0.3)
    mat = bpy.data.materials.new("noise %s" % name)
    mat.use_nodes = True
    nt = mat.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    t0 = time.time()
    n_before = sum(len(g.nodes) for g in bpy.data.node_groups)
    if "group" in flags:
        gnode = blender.add_to_material(mat, noise_set, prm)
        v = gnode.outputs["Fac"]
    else:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        p = dict(prm)
        t_val = p.pop("time")
        v = blender.build(nt, tc.outputs["Object"], noise_set, p, shared, t_val)
    build_s = time.time() - t0
    nt.links.new(v, em.inputs["Color"])
    em.inputs["Strength"].default_value = 1.0
    nt.links.new(em.outputs[0], out.inputs["Surface"])
    plane.data.materials.clear()
    plane.data.materials.append(mat)
    path = os.path.join(out_dir, "%02d_%s.exr" % (k, name))
    scene.render.filepath = path
    t0 = time.time()
    bpy.ops.render.render(write_still=True)
    render_s = time.time() - t0
    img = bpy.data.images.load(path)
    arr = np.array(img.pixels[:], np.float32).reshape(RES, RES, 4)[::-1, :, 0].ravel()
    bpy.data.images.remove(img)
    if "group" in flags:
        ref = module.evaluate(pts, prm)
    else:
        q = module.params(prm)
        B = classic.Numpy() if noise_set == "classic" else almond.Numpy()
        c = pts.astype(np.float64) if noise_set == "classic" else pts
        ref = np.asarray(module.noise(B, c[:, 0], c[:, 1], c[:, 2], q, q["time"]), np.float64) + 0 * px
    d = np.abs(arr - ref)
    r = {"set": noise_set, "name": name, "maxDiff": float(d.max()), "meanDiff": float(d.mean()),
         "fracOver1e-3": float((d > 1e-3).mean()), "corr": float(np.corrcoef(arr, ref)[0, 1]) if ref.std() > 0 else None,
         "materialNodes": len(nt.nodes), "groupNodes": sum(len(g.nodes) for g in bpy.data.node_groups) - n_before,
         "buildSeconds": round(build_s, 2), "renderSeconds": round(render_s, 2)}
    results.append(r)
    print("CHECK %(set)s %(name)-22s max %(maxDiff).2e mean %(meanDiff).2e over1e-3 %(fracOver1e-3).4f "
          "nodes %(materialNodes)d+%(groupNodes)d build %(buildSeconds)ss render %(renderSeconds)ss" % r, flush=True)
    json.dump(results, open(os.path.join(out_dir, "check.json"), "w"), indent=1)
if "save-blend" in flags:
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out_dir, "check.blend"))
