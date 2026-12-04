import numpy as np
import pytest

from offtarget import sa


def test_problem_bounds_cover_ranges():
    p = sa.problem()
    assert p["names"] == list(sa.NAMES)
    for name, (low, high) in zip(p["names"], p["bounds"]):
        values = [sa.to_values([v], [name])[name] for v in (low, high)]
        assert values[0] == pytest.approx(sa.BOUNDS[name][0])
        assert values[1] == pytest.approx(sa.BOUNDS[name][1])


def test_fixed_names_take_nominal():
    values = sa.to_values([np.log(2.0)], ["D"])
    assert values["D"] == pytest.approx(2.0)
    for name in sa.NAMES[1:]:
        assert values[name] == sa.NOMINAL[name]


@pytest.mark.parametrize("model", sa.MODELS)
def test_run_shapes_and_mass_split(model):
    p = sa.problem()
    X = np.array([[np.mean(b) for b in p["bounds"]]])
    out = sa.run(model, X, n_jobs=1)
    assert out["M_in"].shape == (1, len(sa.TIMES))
    mass = out["M_in"][0] + out["M_out"][0]
    assert mass[0] == pytest.approx(sa.M0, rel=1e-6)
    assert out["M_T"][0] == pytest.approx(mass[-1])
    assert 0.0 <= out["outside_T"][0] <= 1.0
    assert 0.0 <= out["t_regrowth"][0] <= sa.T_END


@pytest.mark.parametrize("model", sa.MODELS)
def test_simple_model_with_nominal_inputs_matches_base(model):
    p = sa.problem()
    full = np.array([[np.log(sa.NOMINAL["D"]), np.log(sa.NOMINAL["rho"]), 0.8, 10.0, 2.0, 9.0, 0.45]])
    base = sa.run(model, full, n_jobs=1)
    simple = sa.run(model, full[:, [1, 2, 3, 4]], names=["rho", "beta", "r", "s"], n_jobs=1)
    assert np.allclose(base["M_in"], simple["M_in"])
