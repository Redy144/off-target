import numpy as np
from joblib import Parallel, delayed
from scipy.optimize import least_squares
from scipy.special import ndtr, ndtri

from .model import Params, Schedule, initial_condition
from .observables import tumor_mass
from .ode import ODE2Params, initial_beam_fraction, simulate_ode2
from .sa import GAMMA0, K_EFF, START, TIMES, X
from .solvers import simulate

NAMES = ("D", "rho", "beta", "R0")
BOUNDS = {"D": (0.3, 3.0), "rho": (0.5, 2.0), "beta": (0.3, 2.0), "R0": (3.0, 9.0)}
TRUTH = {"D": 1.5, "rho": 1.2, "beta": 0.8, "R0": 5.0}
NOMINAL = {"D": float(np.sqrt(0.9)), "rho": 1.0, "beta": 1.15, "R0": 6.0}
PLAN = {"r": 6.0, "s": 4.0, "n_fractions": 9, "interval": 0.45}
SCHEDULE = Schedule.regular(n=PLAN["n_fractions"], start=START, interval=PLAN["interval"])

PIXEL_STEP = 10
PIXELS = np.arange(0, len(X), PIXEL_STEP)
NOISE_FIELD = 0.05
NOISE_MASS = 0.05

SAMPLES = (3, 5, 10)
BUDGETS = (30, 300, 3000)
DIRECTIONS = ("forward", "backward")
WINDOWS = {"forward": (0.0, 3.0), "backward": (5.0, 10.0)}
METHODS = (("pde", "field"), ("pde", "mass"), ("ode", "mass"))
BACKGROUND_STD = np.array([np.log(BOUNDS[n][1] / BOUNDS[n][0]) / 2 for n in NAMES])


def time_index(t):
    return int(np.argmin(np.abs(TIMES - t)))


def observation_times(direction, n):
    low, high = WINDOWS[direction]
    if direction == "forward":
        times = [0.25, 0.75, *np.linspace(START, high, n - 1)[1:]]
    else:
        times = np.linspace(low, high, n)
    return np.array(sorted({time_index(t) for t in times}))


OBS_INDEX = np.array(sorted({int(i) for d in DIRECTIONS for n in SAMPLES for i in observation_times(d, n)}))


def forecast_mask(direction):
    low, high = WINDOWS[direction]
    return TIMES > high if direction == "forward" else TIMES < low


def to_theta(values):
    return np.array([values[name] for name in NAMES], dtype=float)


def from_theta(theta):
    return dict(zip(NAMES, map(float, theta)))


def sample_prior(n, rng):
    """Wspólne tło ABC i Var: ograniczony rozkład normalny w log-parametrach."""
    center = np.log(to_theta(NOMINAL))
    low, high = np.log([BOUNDS[name] for name in NAMES]).T
    cdf_low, cdf_high = (ndtr((limit - center) / BACKGROUND_STD) for limit in (low, high))
    u = rng.uniform(cdf_low, cdf_high, size=(n, len(NAMES)))
    return np.exp(center + BACKGROUND_STD * ndtri(u))


def initial_state(R0):
    return initial_condition(X, radius=R0)


def model_params(theta):
    v = from_theta(theta)
    return Params(D=v["D"], rho=v["rho"], beta=v["beta"], r=PLAN["r"], s=PLAN["s"])


def pde_field(theta):
    return simulate(model_params(theta), SCHEDULE, X, TIMES, u0=initial_state(theta[3]), method="cn")


def forward_run(model, theta):
    theta = np.asarray(theta, dtype=float)
    if model == "pde":
        u = pde_field(theta)
        return {"mass": tumor_mass(u, X), "field": u[OBS_INDEX][:, PIXELS]}
    params = model_params(theta)
    u0 = initial_state(theta[3])
    c0 = initial_beam_fraction(X, u0, params)
    m0 = float(tumor_mass(u0, X))
    ode = ODE2Params(rho=params.rho, K_eff=K_EFF, beta=params.beta, c=c0, gamma=GAMMA0 * params.D)
    inside, outside = simulate_ode2(c0 * m0, (1.0 - c0) * m0, ode, SCHEDULE, TIMES)
    return {"mass": inside + outside, "field": None}


def make_truth(rng):
    u = pde_field(to_theta(TRUTH))
    mass = tumor_mass(u, X)
    field = u[OBS_INDEX][:, PIXELS]
    return {
        "u": u,
        "mass": mass,
        "obs_field": field + NOISE_FIELD * rng.standard_normal(field.shape),
        "obs_mass": mass[OBS_INDEX] * (1.0 + NOISE_MASS * rng.standard_normal(len(OBS_INDEX))),
    }


def residuals(mass, field, obs, kind, index):
    rows = np.searchsorted(OBS_INDEX, index)
    if kind == "field":
        return ((field[..., rows, :] - obs["obs_field"][rows]) / NOISE_FIELD).reshape(*field.shape[:-2], -1)
    observed = obs["obs_mass"][rows]
    return (mass[..., index] - observed) / (NOISE_MASS * observed)


def prior_runs(model, n, rng, n_jobs=-1):
    return simulate_prior(model, sample_prior(n, rng), n_jobs)


def simulate_prior(model, thetas, n_jobs=-1):
    runs = Parallel(n_jobs=n_jobs, batch_size=32)(delayed(forward_run)(model, t) for t in thetas)
    out = {"theta": thetas, "mass": np.array([r["mass"] for r in runs])}
    if model == "pde":
        out["field"] = np.array([r["field"] for r in runs], dtype=np.float32)
    return out


def accepted_count(budget):
    return max(10, int(0.02 * budget))


def abc(prior, obs, kind, index, budget):
    field = prior["field"][:budget] if kind == "field" else None
    r = residuals(prior["mass"][:budget], field, obs, kind, index)
    distance = np.sqrt(np.mean(r**2, axis=1))
    keep = np.argsort(distance)[: accepted_count(budget)]
    mass = prior["mass"][keep]
    return {
        "theta": prior["theta"][keep],
        "mass": mass,
        "mean": mass.mean(axis=0),
        "low": np.quantile(mass, 0.05, axis=0),
        "high": np.quantile(mass, 0.95, axis=0),
        "distance": distance[keep],
        "calls": budget,
    }


class BudgetExhausted(Exception):
    pass


def fourdvar(model, obs, kind, index, budget, on_evaluation=None):
    """MAP w oknie czasowym. Licznik obejmuje każde wywołanie modelu."""
    if budget < 1:
        raise ValueError("budżet musi być dodatni")
    z0 = np.log(to_theta(NOMINAL))
    bounds = np.log([BOUNDS[name] for name in NAMES]).T
    calls = 0
    best = None

    def fun(z):
        nonlocal calls, best
        if calls >= budget:
            raise BudgetExhausted
        theta = np.exp(z)
        run = forward_run(model, theta)
        calls += 1
        data = residuals(run["mass"], run["field"], obs, kind, index)
        residual = np.r_[data, (z - z0) / BACKGROUND_STD]
        cost = float(residual @ residual)
        if best is None or cost < best["cost"]:
            best = {"theta": theta, "mass": run["mass"], "cost": cost}
        if on_evaluation is not None:
            on_evaluation(best, calls)
        return residual

    log_std = np.full(len(NAMES), np.nan)
    converged = False
    try:
        fit = least_squares(fun, z0, bounds=bounds, method="trf", x_scale="jac")
        converged = fit.success
        if converged and not np.any(fit.active_mask):
            log_std = np.sqrt(np.diag(np.linalg.pinv(fit.jac.T @ fit.jac)).clip(min=0))
    except BudgetExhausted:
        pass
    return {**best, "calls": calls, "converged": converged, "log_std": log_std}


def forecast_error(mass, truth_mass, direction):
    mask = forecast_mask(direction)
    return float(np.linalg.norm(mass[mask] - truth_mass[mask]) / np.linalg.norm(truth_mass[mask]))


def parameter_error(theta):
    return np.abs(np.log(np.asarray(theta) / to_theta(TRUTH)))
