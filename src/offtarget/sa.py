import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from joblib import Parallel, delayed

from .model import Params, Schedule, beam, grid, initial_condition
from .observables import min_mass, time_to_regrowth, tumor_mass
from .ode import ODE2Params, initial_beam_fraction, simulate_ode2
from .solvers import simulate

NAMES = ("D", "rho", "beta", "r", "s", "n_fractions", "interval")
BOUNDS = {
    "D": (0.3, 3.0),
    "rho": (0.5, 2.0),
    "beta": (0.3, 2.0),
    "r": (3.0, 16.0),
    "s": (0.0, 8.0),
    "n_fractions": (6, 12),
    "interval": (0.35, 0.55),
}
LOG = ("D", "rho")
NOMINAL = {
    "D": float(np.sqrt(0.3 * 3.0)),
    "rho": 1.0,
    "beta": 1.15,
    "r": 9.5,
    "s": 4.0,
    "n_fractions": 9,
    "interval": 0.45,
}
LENGTH = 80.0
CELLS = 800
START = 1.0
T_END = 10.0
TIMES = np.round(np.linspace(0.0, T_END, 201), 10)
K_EFF = 30.0
GAMMA0 = 1.2
SCALARS = ("M_T", "M_min", "t_regrowth", "outside_T")
MODELS = ("pde", "ode")

X, _ = grid(LENGTH, CELLS)
U0 = initial_condition(X)
M0 = float(tumor_mass(U0, X))


def problem(names=NAMES):
    bounds = []
    for name in names:
        low, high = BOUNDS[name]
        if name in LOG:
            low, high = np.log(low), np.log(high)
        if name == "n_fractions":
            low, high = low - 0.5, high + 0.5
        bounds.append([float(low), float(high)])
    return {"num_vars": len(names), "names": list(names), "bounds": bounds}


def to_values(row, names=NAMES, fixed=None):
    values = dict(NOMINAL)
    values.update(fixed or {})
    for name, v in zip(names, row):
        if name in LOG:
            values[name] = float(np.exp(v))
        elif name == "n_fractions":
            low, high = BOUNDS[name]
            values[name] = int(np.clip(np.floor(v + 0.5), low, high))
        else:
            values[name] = float(v)
    return values


def scenario(values):
    params = Params(D=values["D"], rho=values["rho"], beta=values["beta"], r=values["r"], s=values["s"])
    schedule = Schedule.regular(n=int(values["n_fractions"]), start=START, interval=values["interval"])
    return params, schedule


def pde_states(values):
    params, schedule = scenario(values)
    u = simulate(params, schedule, X, TIMES, method="cn")
    mass = tumor_mass(u, X)
    inside = tumor_mass(beam(X, params) * u, X)
    return inside, mass - inside


def ode_states(values):
    params, schedule = scenario(values)
    c0 = initial_beam_fraction(X, U0, params)
    ode = ODE2Params(rho=params.rho, K_eff=K_EFF, beta=params.beta, c=c0, gamma=GAMMA0 * params.D)
    return simulate_ode2(c0 * M0, (1.0 - c0) * M0, ode, schedule, TIMES)


STATES = {"pde": pde_states, "ode": ode_states}


def scalars(inside, outside):
    mass = inside + outside
    regrowth = time_to_regrowth(TIMES, mass)
    return {
        "M_T": float(mass[-1]),
        "M_min": min_mass(TIMES, mass)[0],
        "t_regrowth": float(regrowth) if np.isfinite(regrowth) else T_END,
        "regrew": bool(np.isfinite(regrowth)),
        "responded": bool(mass.min() < mass[0]),
        "outside_T": float(outside[-1] / mass[-1]),
    }


def _run_one(model, row, names, fixed):
    inside, outside = STATES[model](to_values(row, names, fixed))
    return inside, outside, scalars(inside, outside)


def run(model, X_samples, names=NAMES, fixed=None, n_jobs=-1):
    rows = Parallel(n_jobs=n_jobs, batch_size=64)(
        delayed(_run_one)(model, row, names, fixed) for row in np.asarray(X_samples)
    )
    out = {
        "M_in": np.array([r[0] for r in rows]),
        "M_out": np.array([r[1] for r in rows]),
    }
    for key in (*SCALARS, "regrew", "responded"):
        out[key] = np.array([r[2][key] for r in rows])
    return out


def relative_l2(a, b):
    return np.linalg.norm(a - b, axis=-1) / np.linalg.norm(b, axis=-1)


def cached_run(model, samples, directory):
    """Wyniki dla konkretnych próbek i wersji implementacji modelu."""
    digest = hashlib.sha256()
    for module in ("sa", "model", "solvers", "ode", "observables"):
        digest.update(Path(__file__).with_name(f"{module}.py").read_bytes())
    samples = np.ascontiguousarray(samples, dtype="<f8")
    digest.update(str(samples.shape).encode())
    digest.update(samples.tobytes())
    path = directory / f"zad4_02_sobol_{model}_{digest.hexdigest()}.npz"
    if path.exists():
        with np.load(path) as cached:
            return dict(cached)
    result = run(model, samples)
    # Czytelnicy zobaczą plik dopiero po zakończeniu pełnego zapisu.
    with NamedTemporaryFile(dir=directory, suffix=".npz", delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        np.savez_compressed(temp_path, **result)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)
    return result
