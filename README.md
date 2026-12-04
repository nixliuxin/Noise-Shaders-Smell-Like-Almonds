<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/banner-dark.jpg">
  <img alt="Noise Shaders Smell Like Almonds. A complete set of procedural noise shaders, inspired by Cinema 4D and Redshift." src="docs/banner-light.jpg">
</picture>

<p align="center">
  <a href="#history">History</a>&nbsp;&nbsp;·&nbsp;&nbsp;<a href="#the-sets">The sets</a>&nbsp;&nbsp;·&nbsp;&nbsp;<a href="#install">Install</a>&nbsp;&nbsp;·&nbsp;&nbsp;<a href="#quick-start">Quick start</a>&nbsp;&nbsp;·&nbsp;&nbsp;<a href="#in-blender">Blender</a>
</p>

<br>

Buya, Hama, Poxo, Luka, Ober. If you have built materials in Cinema 4D or Redshift, you know these noises, and you
know they have only ever lived inside those two programs.

This is a complete, open set of procedural noise shaders inspired by them, in three sets, written as short, readable
algorithms. Run them on numpy arrays, build them as Blender shader nodes, or port them to your own renderer.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/types-dark.jpg">
  <img alt="The 33 types of the Almond set and the three of the Fractal set, computed by this repo" src="docs/types-light.jpg">
</picture>

<p align="center"><sub>The Almond set's 33 types and the Fractal set's three, computed by this repo.</sub></p>

## History

Smells Like Almonds was a set of shaders that bhodiNUT made for Cinema 4D in the late 1990s. It became part of
Cinema 4D, and its noises, with names like Buya, Hama, Poxo and Zada, are still there today. Redshift has the same
noises too.

More than twenty years on, the names are known to every Cinema 4D artist, but the noises never existed anywhere else.
This repo is a tribute to that set, and its name is a nod to the original.

## The Sets

| Set | Module | Types | What sets it apart |
| --- | --- | --- | --- |
| Almond | `almonds.almond` | 33, from Box Noise to Ridged Multifractal | float32, time as a fourth axis; a render profile (default) and a shader profile with 2D entries and a sample radius |
| Fractal | `almonds.fractal` | Fractal, Turbulence, Cell | distortion, a remap (low, high, bias) and invert |
| Classic | `almonds.classic` | 32, the Almond names but Ridged Multifractal | double precision, a sample radius that fades detail towards each type's mean |

Each type is one short function, and every table comes from the seed, so the algorithms are easy to carry anywhere:

- Port them to your renderer, game engine or shader language.
- Give Blender materials the look of Cinema 4D and Redshift: `almonds.blender` builds any type as plain shader
  nodes that render in Cycles on the GPU, with no OSL and no plugin.
- Bake them to textures with numpy.

## Install

Python 3.9 or later. numpy is the only dependency; Pillow is needed to write images.

```
git clone https://github.com/nixliuxin/Noise-Shaders-Smell-Like-Almonds
cd Noise-Shaders-Smell-Like-Almonds
pip install .
```

## Quick Start

Points are N x 3 positions in noise space. Every call returns one value per point.

```python
import numpy as np
from almonds import almond, classic, fractal

points = np.random.rand(1000, 3) * 4

almond.evaluate(points, type="hama", seed=3, octaves=6)
almond.evaluate(points, type="sema", profile="shader", dims=2, radius=0.2)
fractal.evaluate(points, type="turbulence", octaves=5, distort=1.5, distort_scale=0.4)
classic.evaluate(points, type="luka", seed=665, octaves=4, radius=0.25)
```

A type is its key or its title, "wavy_turbulence" or "Wavy Turbulence". `almond.KEYS`, `fractal.KEYS` and
`classic.KEYS` list them.

From the command line, a slice of any noise as an image:

```
python -m almonds hama.png --type hama --seed 3 --size 1024 --span 4
python -m almonds slice.png --set fractal --type turbulence --octaves 5
```

<details>
<summary>All settings</summary>

<br>

- Almond: `type`, `profile` ("render" or "shader"), `seed`, `octaves`, `lacunarity`, `gain`, `exponent` (the
  Voronoi distance), `absolute`, `dims` (2 in the shader profile), `radius` (shader profile), `time`, and the output
  settings `cycles`, `low_clip`, `high_clip`, `brightness`, `contrast`. `output="noise"` returns the raw value.
- Fractal: `type` ("fractal", "turbulence" or "cell"), `octaves`, `gain`, `lacunarity`, `distort`, `distort_scale`,
  `low`, `high`, `bias`, `invert`, `time`.
- Classic: `type`, `seed`, `octaves`, `absolute`, `radius`, `detail`, `lacunarity`, `gain`, `period` (of the time
  axis), `dims`, `time`.

</details>

## In Blender

Blender 5.3 or later. Install the package into Blender's Python, or put this folder on `sys.path`, then:

```python
from almonds import blender

node = blender.add_to_material(material, "almond", type="hama", seed=3, octaves=6, scale=2.0)
node = blender.add_to_material(material, "fractal", type="turbulence", octaves=5)
group = blender.node_group("classic", type="buya", seed=665)
socket = blender.build(material.node_tree, position_socket, "almond", {"type": "ober"})
```

`add_to_material` adds a node group fed by the object's coordinates x `scale` + `offset`, with Fac and Value
outputs; the set's float settings are group inputs you can change or wire. A seed's tables become one small image
packed into the .blend, and repeated parts are shared node groups, so a material stays light.

## Tests

`python -m pytest tests` checks every type of every set against the reference values in `tests/data`, which
`tools/make_golden.py` writes. `tools/check_blender.py` renders every type in Cycles and compares the nodes with
numpy pixel by pixel.

## Limits

- In Blender, the Fractal set's Cell type repeats beyond 64 cells from the origin.
- The Blender nodes compute in float32. They match numpy within 1e-4 for the Almond and Fractal sets and within 4e-4
  for the double-precision Classic set; Sparse Convolution can differ by up to 2e-3 on a few pixels.

## Credits

The Classic set's Cell type hashes with Darwyn Peachey's permutation table from "Texturing and Modeling: A Procedural
Approach". `python tools/readme_art.py --fonts <folder>` renders the images on this page from the repo's code.

## License

MIT, see `LICENSE`. If this repo saves you a material, a star helps other people find it.
