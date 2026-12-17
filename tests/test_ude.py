import numpy as np
import torch

from offtarget import da, ude
from offtarget.model import Schedule


def test_dose_rate_matches_schedule():
    schedules = [Schedule.regular(5, 1.0, 0.45), Schedule.regular(3, 0.7, 0.8)]
    pulses = ude.pulse_times(schedules)
    for t in (0.0, 1.0, 1.02, 1.9, 2.3):
        got = ude.dose_rate(torch.tensor(t, dtype=torch.float64), pulses).numpy()
        np.testing.assert_allclose(got, [s.U(t) for s in schedules], rtol=1e-12, atol=1e-12)


def test_torch_ode2_matches_numpy_ode2():
    """ODE₂ w logarytmach (RK4 w PyTorchu) daje to samo co ODE₂ z zadania 3 (rozszczepienie w NumPy)."""
    theta = da.to_theta(da.TRUTH)
    schedules = [Schedule.regular(9, 1.0, 0.45), Schedule.regular(16, 0.8, 0.25)]
    ref = np.stack([ude.ode2_run(theta, s) for s in schedules])
    model = ude.ODE2Log(np.log(ref[0, 0]), *theta[:3], learn=False)
    np.testing.assert_allclose(model.predict(schedules), ref, rtol=1e-3)


def test_ude_starts_as_ode2():
    """Ostatnia warstwa sieci jest zerowa, więc UDE przed uczeniem to dokładnie ODE₂."""
    y0 = np.log([7.0, 3.0])
    schedules = [Schedule.regular(6, 1.0, 0.5)]
    ode2 = ude.ODE2Log(y0, 1.5, 1.2, 0.8, learn=False).predict(schedules)
    np.testing.assert_allclose(ude.UDE(y0, 1.5, 1.2, 0.8).predict(schedules), ode2, rtol=0, atol=0)


def test_node_and_ude_shapes_and_gradients():
    schedules = [Schedule.regular(4, 0.5, 0.5), Schedule.regular(2, 0.3, 0.4)]
    t = torch.linspace(0.0, 1.0, 5, dtype=torch.float64)
    for model in (ude.NODE(np.zeros(2)), ude.UDE(np.zeros(2), 1.0, 1.0, 1.0)):
        y = model(ude.pulse_times(schedules), t)
        assert y.shape == (2, 5, 2)
        y.sum().backward()
        assert all(p.grad is not None for p in model.parameters() if p.requires_grad)


def test_window_errors():
    true = np.ones((1, len(ude.TIMES), 2))
    pred = true.copy()
    pred[0, ude.TIMES > ude.T_TRAIN] *= 1.1
    errors = ude.window_errors(pred, true)
    assert errors["w oknie"][0] == 0.0
    np.testing.assert_allclose(errors["poza oknem"][0], 0.1)


def test_compartment_errors_do_not_cancel():
    """+10% w polu i −10% poza polem daje zerowy błąd sumy, ale 10% błędu pary (M_in, M_out)."""
    true = np.ones((1, len(ude.TIMES), 2))
    pred = true * np.array([1.1, 0.9])
    assert ude.window_errors(pred, true)["w oknie"][0] < 1e-12
    np.testing.assert_allclose(ude.window_errors(pred, true, compartments=True)["w oknie"][0], 0.1)
