import numpy as np
import pytest
import torch

from offtarget import da
from offtarget.ude_pde import TRAIN_END, UDEPDE, forecast_scores, train


def test_zero_correction_recovers_pde_with_treatment():
    theta = da.to_theta(da.TRUTH)
    model = UDEPDE.from_da(theta)
    np.testing.assert_allclose(model.predict(), da.pde_field(theta), rtol=0, atol=1e-8)


def test_correction_bounds_and_fixed_points():
    model = UDEPDE.from_da(da.to_theta(da.NOMINAL))
    with torch.no_grad():
        model.net[2].bias.fill_(2.0)
    u = torch.linspace(0, model.K, 101, dtype=torch.float64)
    correction = model.correction(u)
    assert correction[0] == correction[-1] == 0
    assert correction[50] > 0
    assert (correction.abs() <= 0.25 * model.rho * u * (1 - u / model.K)).all()


def test_gradient_through_pde_matches_finite_difference():
    model = UDEPDE.from_da(da.to_theta(da.NOMINAL))
    bias = model.net[2].bias

    def predicted_mass():
        return model(3)[-1].sum() * (da.X[1] - da.X[0])

    predicted_mass().backward()
    eps = 1e-5
    with torch.no_grad():
        bias.fill_(eps)
        plus = predicted_mass().item()
        bias.fill_(-eps)
        minus = predicted_mass().item()
    assert bias.grad.item() > 0
    assert bias.grad.item() == pytest.approx((plus - minus) / (2 * eps), rel=1e-6)


def test_fit_updates_only_network_and_rejects_future_data():
    model = UDEPDE.from_da(da.to_theta(da.NOMINAL))
    assert all(name.startswith("net.") for name, _ in model.named_parameters())
    index = np.array([5, 15])
    target = da.pde_field(da.to_theta(da.TRUTH))[index][:, da.PIXELS]

    @torch.no_grad()
    def error():
        return np.linalg.norm(model(15).numpy()[index][:, da.PIXELS] - target)

    before = error()
    train(model, index, target, iterations=3)
    assert error() < before
    with pytest.raises(ValueError, match="okna"):
        train(model, [5, TRAIN_END + 1], target)


def test_forecast_does_not_count_training_and_detects_spatial_error():
    truth = np.ones((len(da.TIMES), len(da.X)))
    pred = truth.copy()
    pred[:TRAIN_END + 1] = 100
    assert forecast_scores(pred, truth) == {"L2_M": 0.0, "L2_u": 0.0}
    pred[TRAIN_END + 1:, 1:3] += [0.2, -0.2]
    scores = forecast_scores(pred, truth)
    assert scores["L2_M"] < 1e-12
    assert scores["L2_u"] > 0
