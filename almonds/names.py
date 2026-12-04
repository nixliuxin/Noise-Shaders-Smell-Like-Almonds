"""Noise type names, shared by the Almond and Classic sets.

Each type has a key ("wavy_turbulence"), a title ("Wavy Turbulence") and an internal number. A type can be given by its
key or its title, in any case, with or without spaces and underscores.
"""

NAMES = {
    1: "box", 2: "blistered_turbulence", 3: "buya", 4: "cell", 5: "cranal", 6: "dents", 7: "displaced_turbulence",
    8: "fbm", 9: "hama", 10: "luka", 11: "mod", 12: "naki", 13: "noise", 14: "nutous", 15: "ober", 16: "pezo",
    17: "poxo", 18: "random", 19: "sema", 20: "stupl", 21: "turbulence", 22: "vl", 23: "wavy_turbulence",
    24: "cell_voronoi", 25: "displaced_voronoi", 26: "sparse", 27: "voronoi1", 28: "voronoi2", 29: "voronoi3",
    30: "zada", 31: "fire", 32: "electric", 33: "gaseous", 34: "ridged_multifractal",
}

TITLES = {
    "box": "Box Noise", "blistered_turbulence": "Blistered Turbulence", "buya": "Buya", "cell": "Cell Noise",
    "cranal": "Cranal", "dents": "Dents", "displaced_turbulence": "Displaced Turbulence", "fbm": "FBM",
    "hama": "Hama", "luka": "Luka", "mod": "Mod Noise", "naki": "Naki", "noise": "Noise", "nutous": "Nutous",
    "ober": "Ober", "pezo": "Pezo", "poxo": "Poxo", "random": "Random", "sema": "Sema", "stupl": "Stupl",
    "turbulence": "Turbulence", "vl": "VL Noise", "wavy_turbulence": "Wavy Turbulence",
    "cell_voronoi": "Cell Voronoi", "displaced_voronoi": "Displaced Voronoi", "sparse": "Sparse Convolution",
    "voronoi1": "Voronoi 1", "voronoi2": "Voronoi 2", "voronoi3": "Voronoi 3", "zada": "Zada", "fire": "Fire",
    "electric": "Electric", "gaseous": "Gaseous", "ridged_multifractal": "Ridged Multifractal",
}


def _norm(s):
    return "".join(c for c in s.lower() if c.isalnum())


_LOOKUP = {}
for _n, _key in NAMES.items():
    _LOOKUP[_norm(_key)] = _n
    _LOOKUP[_norm(TITLES[_key])] = _n


def type_id(t, available):
    """The internal number of a type given by key or title (an internal number passes through), checked against
    the numbers a set has."""
    if isinstance(t, str):
        n = _LOOKUP.get(_norm(t))
        if n is None or n not in available:
            raise ValueError("unknown noise type %r; known: %s" % (t, ", ".join(NAMES[k] for k in sorted(available))))
        return n
    n = int(t)
    if n not in available:
        raise ValueError("unknown noise type number %r" % t)
    return n
