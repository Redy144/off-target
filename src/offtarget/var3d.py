"""Cykliczne 3D-Var dla bieżącego stanu i czterech parametrów guza."""

import numpy as np
from scipy.optimize import lsq_linear

from . import da
from .observables import tumor_mass
from .ode import ODE2Params, initial_beam_fraction, simulate_ode2
from .solvers import simulate


def _initial(model, theta):
    u = da.initial_state(theta[3])
    if model == "pde":
        return u
    c = initial_beam_fraction(da.X, u, da.model_params(theta))
    return np.array([c, 1 - c]) * tumor_mass(u, da.X)


def _propagate(model, theta, state, times):
    params = da.model_params(theta)
    if model == "pde":
        return simulate(params, da.SCHEDULE, da.X, times, u0=state, method="cn")
    c = initial_beam_fraction(da.X, da.initial_state(theta[3]), params)
    ode = ODE2Params(rho=params.rho, K_eff=da.K_EFF, beta=params.beta, c=c, gamma=da.GAMMA0 * params.D)
    return np.column_stack(simulate_ode2(*state, ode, da.SCHEDULE, times))


def _mass(model, states):
    return tumor_mass(states, da.X) if model == "pde" else states.sum(axis=-1)


def three_d_var(model, obs, kind, index):
    """Jedna analiza na migawkę. Macierze tła wyznacza wyłącznie model nominalny.

    Cztery kolumny L przybliżają wpływ zmiany log-parametrów o jedno
    odchylenie tła na stan. B = L Lᵀ w przestrzeni stan–log-parametry.
    Macierze dla kolejnych dat są ustalone przed odczytem obserwacji.
    Zwracana masa przed ostatnią analizą jest rekonstrukcją z oszacowanych
    parametrów, a od ostatniej analizy jest prognozą z poprawionego stanu.
    """
    z = np.log(da.to_theta(da.NOMINAL))
    lower, upper = np.log([da.BOUNDS[n] for n in da.NAMES]).T
    scale = da.BACKGROUND_STD
    columns = []
    calls = 0
    for direction in np.diag(scale):
        pair = []
        for sign in (-1, 1):
            theta = np.exp(z + sign * 0.1 * direction)
            states = _propagate(model, theta, _initial(model, theta), da.TIMES[:index[-1] + 1])
            pair.append(states[index])
            calls += 1
        columns.append((pair[1] - pair[0]) / 0.2)
    factors = np.stack(columns, axis=-1)

    theta = np.exp(z)
    state = _initial(model, theta)
    previous = 0
    for i, current in enumerate(index):
        state = _propagate(model, theta, state, da.TIMES[previous:current + 1])[-1]
        calls += 1
        L = factors[i]
        row = np.searchsorted(da.OBS_INDEX, current)
        if kind == "field":
            pred, H_L = state[da.PIXELS], L[da.PIXELS]
            y, sigma = obs["obs_field"][row], da.NOISE_FIELD
        else:
            pred, H_L = _mass(model, state), _mass(model, L.T)[None, :]
            y = obs["obs_mass"][row]
            sigma = da.NOISE_MASS * y
        # Minimum ||v||² + ||(H L v - innowacja) / sigma||².
        fit = lsq_linear(np.vstack([np.eye(len(z)), H_L / sigma]),
                         np.r_[np.zeros(len(z)), (y - pred) / sigma],
                         bounds=((lower - z) / scale, (upper - z) / scale))
        if not fit.success:
            raise RuntimeError(fit.message)
        z = np.clip(z + scale * fit.x, lower, upper)
        theta = np.exp(z)
        state = np.maximum(0.0, state + L @ fit.x)
        previous = current

    # Rekonstrukcja wcześniejszych chwil z oszacowanego R0, bez odwracania dyfuzji.
    mass = da.forward_run(model, theta)["mass"]
    calls += 1
    if previous < len(da.TIMES) - 1:
        future = _propagate(model, theta, state, da.TIMES[previous:])
        mass[previous:] = _mass(model, future)
        calls += 1
    else:
        mass[-1] = _mass(model, state)
    return {"theta": theta, "mass": mass, "calls": calls}
