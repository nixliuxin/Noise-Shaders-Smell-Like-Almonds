"""Noise Shaders: Smells Like Almonds.

Procedural noise in three sets, each a module with evaluate(points, **settings) for numpy:

    almond   33 types (Buya, Hama, Ober, Poxo, Sema, Zada and the rest), two profiles
    fractal  Fractal, Turbulence and Cell, with distortion and a remap
    classic  32 types in double precision

almonds.blender builds any of them as Blender shader nodes (import it inside Blender).
"""
from . import almond, classic, fractal

__version__ = "0.1.0"
SETS = {"almond": almond, "fractal": fractal, "classic": classic}


def evaluate(points, noise_set="almond", **settings):
    """A set's noise at N x 3 noise-space points, e.g. evaluate(points, "almond", type="hama", seed=3)."""
    if noise_set not in SETS:
        raise ValueError("unknown set %r; known: %s" % (noise_set, ", ".join(SETS)))
    return SETS[noise_set].evaluate(points, **settings)
