"""Every set against the reference values in tests/data (tools/make_golden.py writes them)."""
import json
import os

import numpy as np
import pytest

from almonds import almond, classic, fractal

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
SETS = {"almond": (almond, 1e-6), "fractal": (fractal, 1e-6), "classic": (classic, 1e-9)}


def cases(name):
    data = np.load(os.path.join(DATA, name + ".npz"))
    return data, json.loads(str(data["cases"]))


@pytest.mark.parametrize("name", list(SETS))
def test_set(name):
    module, tol = SETS[name]
    data, items = cases(name)
    points = data["points"]
    worst = {}
    for case in items:
        kw = {"output": case["output"]} if "output" in case else {}
        v = module.evaluate(points, case["params"], **kw)
        err = float(np.abs(v - data[case["name"]]).max())
        if err > tol:
            worst[case["name"]] = err
    assert not worst, worst


def test_type_names():
    p = np.zeros((1, 3))
    a = almond.evaluate(p, type="wavy_turbulence")
    assert np.array_equal(a, almond.evaluate(p, type="Wavy Turbulence"))
    assert np.array_equal(a, almond.evaluate(p, type="wavyturbulence"))
    with pytest.raises(ValueError):
        almond.evaluate(p, type="no such noise")
    with pytest.raises(ValueError):
        almond.evaluate(p, type="fire", profile="shader")
    with pytest.raises(ValueError):
        classic.evaluate(p, type="ridged_multifractal")
    with pytest.raises(ValueError):
        fractal.evaluate(p, colour="red")
