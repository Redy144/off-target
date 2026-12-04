import numpy as np
import pytest

from offtarget import da


@pytest.mark.parametrize("direction", da.DIRECTIONS)
@pytest.mark.parametrize("n", da.SAMPLES)
def test_observation_times(direction, n):
    index = da.observation_times(direction, n)
    low, high = da.WINDOWS[direction]
    assert len(index) == n
    assert da.TIMES[index].min() >= low and da.TIMES[index].max() <= high
    assert np.isin(index, da.OBS_INDEX).all()
    if direction == "forward":
        assert (da.TIMES[index] < da.START).sum() >= 2


def test_prior_inside_bounds():
    theta = da.sample_prior(500, np.random.default_rng(0))
    for j, name in enumerate(da.NAMES):
        low, high = da.BOUNDS[name]
        assert theta[:, j].min() >= low and theta[:, j].max() <= high


def test_residuals_vanish_without_noise():
    truth = da.make_truth(np.random.default_rng(0))
    clean = {"obs_field": truth["u"][da.OBS_INDEX][:, da.PIXELS], "obs_mass": truth["mass"][da.OBS_INDEX]}
    run = da.forward_run("pde", da.to_theta(da.TRUTH))
    index = da.observation_times("forward", 5)
    for kind in ("field", "mass"):
        assert np.abs(da.residuals(run["mass"], run["field"], clean, kind, index)).max() < 1e-9


def test_fourdvar_recovers_ode_parameters():
    theta = da.to_theta(da.TRUTH)
    run = da.forward_run("ode", theta)
    obs = {"obs_field": None, "obs_mass": run["mass"][da.OBS_INDEX]}
    fit = da.fourdvar("ode", obs, "mass", da.observation_times("forward", 10), 500)
    assert np.allclose(fit["theta"][:3], theta[:3], rtol=0.05)
