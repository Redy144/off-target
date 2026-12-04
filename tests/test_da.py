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


def test_4dvar_counts_all_model_calls(monkeypatch):
    from unittest.mock import Mock

    truth = da.make_truth(np.random.default_rng(42))
    counted = Mock(wraps=da.forward_run)
    monkeypatch.setattr(da, "forward_run", counted)
    fit = da.fourdvar("ode", truth, "mass", da.observation_times("forward", 5), 3)
    assert fit["calls"] == counted.call_count == 3
    for value, name in zip(fit["theta"], da.NAMES):
        assert da.BOUNDS[name][0] <= value <= da.BOUNDS[name][1]


@pytest.mark.parametrize("model,kind", da.METHODS)
def test_3dvar_zero_innovation_and_unobserved_times(model, kind):
    from offtarget.var3d import three_d_var

    theta = da.to_theta(da.NOMINAL)
    run = da.forward_run(model, theta)
    index = da.observation_times("forward", 3)
    rows = np.searchsorted(da.OBS_INDEX, index)
    mass = np.full(len(da.OBS_INDEX), np.nan)
    mass[rows] = run["mass"][index]
    field = np.full((len(mass), len(da.PIXELS)), np.nan)
    if kind == "field":
        field[rows] = run["field"][rows]
    result = three_d_var(model, {"obs_field": field, "obs_mass": mass}, kind, index)
    np.testing.assert_allclose(result["theta"], theta, rtol=1e-8)
    np.testing.assert_allclose(result["mass"], run["mass"], rtol=1e-8)


def test_timed_abc_counts_sampling_and_rejects_late_forecasts(monkeypatch):
    from offtarget import da_timing

    clock = [0.]
    monkeypatch.setattr(da_timing, "perf_counter", lambda: clock[0])
    def simulated_run(model, theta):
        clock[0] += 0.6
        return {"mass": np.full(len(da.TIMES), theta[0]), "field": None}

    monkeypatch.setattr(da, "forward_run", simulated_run)
    obs = {"obs_mass": np.ones(len(da.OBS_INDEX))}
    results = da_timing.timed_forecasts("ABC", "ode", obs, "mass",
                                        da.observation_times("forward", 5),
                                        (0.5, 1, 2), np.random.default_rng(42))
    assert 0.5 not in results
    assert results[1]["calls"] == 1
    assert results[2]["calls"] == 3
    assert results[2]["seconds"] == pytest.approx(1.8)
