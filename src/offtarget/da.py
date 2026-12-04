import numpy as np
from joblib import Parallel, delayed
from scipy.optimize import least_squares

from .model import Params, Schedule, initial_condition
from .observables import tumor_mass
from .ode import ODE2Params, initial_beam_fraction, simulate_ode2
from .sa import GAMMA0, K_EFF, START, TIMES, X
from .solvers import simulate

NAMES = ("D", "rho", "beta", "R0")
BOUNDS = {"D": (0.3, 3.0), "rho": (0.5, 2.0), "beta": (0.3, 2.0), "R0": (3.0, 9.0)}
LOG = ("D", "rho")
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
    columns = []
    for name in NAMES:
        low, high = BOUNDS[name]
        if name in LOG:
            columns.append(np.exp(rng.uniform(np.log(low), np.log(high), n)))
        else:
            columns.append(rng.uniform(low, high, n))
    return np.column_stack(columns)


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
    thetas = sample_prior(n, rng)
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


def fourdvar(model, obs, kind, index, budget):
    z0 = np.log(to_theta(NOMINAL))
    state = {"calls": 0, "best": None, "best_cost": np.inf}

    def fun(z):
        if state["calls"] >= budget:
            raise BudgetExhausted
        state["calls"] += 1
        run = forward_run(model, np.exp(z))
        r = residuals(run["mass"], run["field"], obs, kind, index)
        r = np.concatenate([np.where(np.isfinite(r), r, 1e6), (z - z0) / BACKGROUND_STD])
        cost = float(r @ r)
        if cost < state["best_cost"]:
            state["best"], state["best_cost"] = np.array(z), cost
        return r

    try:
        fit = least_squares(fun, z0, method="lm", x_scale="jac", max_nfev=100 * budget)
        z, converged = fit.x, True
        log_std = np.sqrt(np.clip(np.diag(np.linalg.pinv(fit.jac.T @ fit.jac)), 0.0, None))
    except BudgetExhausted:
        z, converged = state["best"], False
        log_std = np.full(len(NAMES), np.nan)
    theta = np.exp(z)
    return {
        "theta": theta,
        "log_std": log_std,
        "mass": forward_run(model, theta)["mass"],
        "cost": state["best_cost"],
        "calls": state["calls"],
        "converged": converged,
    }


def forecast_error(mass, truth_mass, direction):
    mask = forecast_mask(direction)
    return float(np.linalg.norm(mass[mask] - truth_mass[mask]) / np.linalg.norm(truth_mass[mask]))


def parameter_error(theta):
    return np.abs(np.log(np.asarray(theta) / to_theta(TRUTH)))
