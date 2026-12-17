"""Zadanie 6: NODE i UDE dla masy guza w polu wiązki i poza nim.

Dane (#37) to jeden pacjent z zadania 5 (D = 1,5, ρ = 1,2, β = 0,8, R0 = 5, pole r = 6, s = 4) leczony
według wielu harmonogramów. Z każdej symulacji PDE bierzemy dwie masy:

    M_in = ∫ R(x) u dx  (w polu wiązki),   M_out = ∫ (1 − R(x)) u dx  (poza polem),

i obserwujemy je co 0,25 z szumem względnym 5%. Uczymy się tylko na chwilach t ≤ T_TRAIN.

Wszystkie modele liczą w logarytmach mas, y = (log M_in, log M_out). Masy różnią się o rząd wielkości,
a zabijanie przez dawkę jest wtedy liniowe w U(t): d log M_in / dt zawiera po prostu −β U(t).

- ODE₂ (zadanie 3), w logarytmach:
      d log M_in  / dt = ρ (1 − M / K_eff) − β U(t) + γ (c M_out − (1 − c) M_in) / M_in
      d log M_out / dt = ρ (1 − M / K_eff)          − γ (c M_out − (1 − c) M_in) / M_out
  z γ = γ₀ D i c = M_in(0) / M(0).
- NODE (#38): dy/dt = NN(y, U(t)); cała prawa strona to sieć, wspólny jest tylko stan.
- UDE (#39): dy/dt = ODE₂(y, U(t); D, ρ, β) + NN(y); sieć uczy się tylko domknięcia, czyli tego,
  czego ODE₂ nie opisuje. Dawka zostaje w części mechanistycznej.
- Sama DA (#40): parametry ODE₂ (D, ρ, β, R0) dopasowane metodą najmniejszych kwadratów do tych samych
  danych, z tym samym tłem co 4D-Var w zadaniu 5.
"""
import math
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import least_squares
from torch import nn
from torchdiffeq import odeint

from . import da
from .config import DATA_PROCESSED
from .data import load_run, sample_scenarios, save_run
from .model import Schedule, beam
from .observables import tumor_mass
from .ode import ODE2Params, initial_beam_fraction, simulate_ode2
from .sa import GAMMA0, K_EFF, TIMES, X
from .solvers import simulate

T_TRAIN = 6.0                   # uczymy się na t ≤ 6, prognoza poza oknem to (6, 10]
OBS_STEP = 5                    # obserwacja co 5 kroków siatki TIMES, czyli co 0,25
OBS_INDEX = np.arange(0, len(TIMES), OBS_STEP)
NOISE = 0.05                    # szum względny obserwacji mas
N_TRAIN, N_TEST = 32, 12
STEP = 0.0125                   # krok RK4; impuls dawki ma szerokość 0,05, więc krok 4 razy mniejszy
WIDTH = Schedule().width
U_PEAK = 1.0 / (WIDTH * math.sqrt(math.pi))   # wysokość pojedynczego impulsu U(t)
Y_SHIFT, Y_SCALE = 2.0, 1.5     # log M leży w ok. [−0,5; 4,5]; sieć dostaje (y − 2) / 1,5
PAD = 1e3                       # chwila „frakcji” dla dopełnienia harmonogramów do jednej długości


# ---------------------------------------------------------------- dane (#37)

def patient():
    """Parametry modelu i stan początkowy pacjenta z zadania 5."""
    theta = da.to_theta(da.TRUTH)
    return da.model_params(theta), da.initial_state(theta[3])


def compartments(u: np.ndarray, params) -> tuple[np.ndarray, np.ndarray]:
    """Masa w polu ∫R u dx i poza polem ∫(1 − R) u dx dla pól u[t, x]."""
    m_in = tumor_mass(beam(X, params) * u, X)
    return m_in, tumor_mass(u, X) - m_in


def make_split(split: str, n: int, rng: np.random.Generator, out_dir: str | Path = DATA_PROCESSED) -> list[Path]:
    """Liczy PDE dla n harmonogramów z generatora #15 i zapisuje masy, obserwacje i pole u.

    Z `sample_scenarios` bierzemy tylko harmonogramy; pacjent i plan wiązki są stałe.
    """
    _, schedules = sample_scenarios(n, rng, split)
    params, u0 = patient()
    paths = []
    for i, schedule in enumerate(schedules):
        u = simulate(params, schedule, X, TIMES, u0=u0, method="cn")
        m_in, m_out = compartments(u, params)
        clean = np.stack([m_in, m_out], axis=1)[OBS_INDEX]
        obs = clean * (1.0 + NOISE * rng.standard_normal(clean.shape))
        paths.append(save_run(Path(out_dir) / f"zad6_{split}_{i:03d}.npz", X, TIMES, u.astype(np.float32), params,
                              schedule, M=m_in + m_out, M_in=m_in, M_out=m_out, obs_index=OBS_INDEX, obs=obs))
    return paths


def load_split(split: str, directory: str | Path = DATA_PROCESSED) -> dict:
    """Wczytuje zbiór z `make_split` jako tablice: masy (B, T, 2), obserwacje (B, n_obs, 2), harmonogramy."""
    runs = [load_run(p) for p in sorted(Path(directory).glob(f"zad6_{split}_*.npz"))]
    if not runs:
        raise FileNotFoundError(f"brak plików zad6_{split}_*.npz w {directory}; uruchom notatnik zad6_01_dane")
    return {
        "schedules": [r["schedule"] for r in runs],
        "mass": np.stack([np.stack([r["M_in"], r["M_out"]], axis=1) for r in runs]),
        "obs": np.stack([r["obs"] for r in runs]),
        "obs_index": runs[0]["obs_index"],
    }


def fit_mask(obs_index: np.ndarray = OBS_INDEX, t_max: float = T_TRAIN) -> np.ndarray:
    """Które obserwacje wchodzą do uczenia: chwile t ≤ t_max."""
    return TIMES[obs_index] <= t_max + 1e-9


# ---------------------------------------------------------------- modele w PyTorchu (#38, #39)

def pulse_times(schedules: list[Schedule]) -> torch.Tensor:
    """Chwile frakcji jako tensor (B, F), dopełniony odległą chwilą PAD (impuls w PAD nic nie wnosi)."""
    f = max(len(s.times) for s in schedules)
    out = np.full((len(schedules), f), PAD)
    for i, s in enumerate(schedules):
        out[i, : len(s.times)] = s.times
    return torch.tensor(out, dtype=torch.float64)


def dose_rate(t: torch.Tensor, pulses: torch.Tensor) -> torch.Tensor:
    """U(t) dla każdego harmonogramu w batchu; ten sam wzór co Schedule.U."""
    z = (t - pulses) / WIDTH
    return torch.exp(-(z**2)).sum(dim=-1) * U_PEAK


def mlp(n_in: int, n_out: int, width: int = 32, zero_last: bool = False) -> nn.Sequential:
    net = nn.Sequential(nn.Linear(n_in, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh(),
                        nn.Linear(width, n_out))
    if zero_last:  # UDE startuje dokładnie od ODE₂
        nn.init.zeros_(net[-1].weight)
        nn.init.zeros_(net[-1].bias)
    return net.double()


class MassModel(nn.Module):
    """Wspólna część modeli: uczony stan początkowy y0 i całkowanie RK4 ze stałym krokiem (torchdiffeq).

    Wszyscy pacjenci w batchu mają ten sam stan początkowy (to ten sam guz przed leczeniem),
    a różnią się tylko harmonogramem, który wchodzi przez U(t).
    """

    def __init__(self, y0):
        super().__init__()
        self.y0 = nn.Parameter(torch.as_tensor(y0, dtype=torch.float64).clone())

    def rhs(self, y: torch.Tensor, U: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, pulses: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Zwraca y(t) o kształcie (B, len(t), 2)."""
        y0 = self.y0.expand(pulses.shape[0], 2)
        sol = odeint(lambda s, y: self.rhs(y, dose_rate(s, pulses)), y0, t, method="rk4",
                     options={"step_size": STEP})
        return sol.transpose(0, 1)

    def predict(self, schedules: list[Schedule], t: np.ndarray = TIMES) -> np.ndarray:
        """Masy (M_in, M_out) w chwilach t, tablica (B, len(t), 2)."""
        with torch.no_grad():
            y = self(pulse_times(schedules), torch.as_tensor(t, dtype=torch.float64))
        return np.exp(y.numpy())


class ODE2Log(MassModel):
    """ODE₂ w logarytmach mas; D, ρ, β uczone (learn=True) albo ustalone."""

    def __init__(self, y0, D: float, rho: float, beta: float, learn: bool = True):
        super().__init__(y0)
        logs = torch.log(torch.tensor([D, rho, beta], dtype=torch.float64))
        if learn:
            self.log_theta = nn.Parameter(logs)
        else:
            self.register_buffer("log_theta", logs)

    @property
    def theta(self) -> dict:
        D, rho, beta = torch.exp(self.log_theta).tolist()
        return {"D": D, "rho": rho, "beta": beta}

    def mechanistic(self, y: torch.Tensor, U: torch.Tensor) -> torch.Tensor:
        D, rho, beta = torch.exp(self.log_theta)
        c = torch.sigmoid(self.y0[0] - self.y0[1])          # = M_in(0) / M(0)
        m_in, m_out = torch.exp(y[:, 0]), torch.exp(y[:, 1])
        growth = rho * (1.0 - (m_in + m_out) / K_EFF)
        flux = GAMMA0 * D * (c * m_out - (1.0 - c) * m_in)
        return torch.stack([growth - beta * U + flux / m_in, growth - flux / m_out], dim=1)

    def rhs(self, y, U):
        return self.mechanistic(y, U)


class NODE(MassModel):
    """dy/dt = NN((y − 2) / 1,5, U / U_PEAK): cała prawa strona siecią."""

    def __init__(self, y0, width: int = 32):
        super().__init__(y0)
        self.net = mlp(3, 2, width)

    def rhs(self, y, U):
        return self.net(torch.cat([(y - Y_SHIFT) / Y_SCALE, (U / U_PEAK)[:, None]], dim=1))


class UDE(ODE2Log):
    """dy/dt = ODE₂(y, U; D, ρ, β) + NN((y − 2) / 1,5): sieć na domknięcie, bez dostępu do dawki."""

    def __init__(self, y0, D, rho, beta, learn: bool = True, width: int = 32):
        super().__init__(y0, D, rho, beta, learn)
        self.net = mlp(2, 2, width, zero_last=True)

    def closure(self, y):
        return self.net((y - Y_SHIFT) / Y_SCALE)

    def rhs(self, y, U):
        return self.mechanistic(y, U) + self.closure(y)


def initial_guess(obs: np.ndarray) -> np.ndarray:
    """Start dla y0: średni logarytm obserwacji w t = 0 (przed leczeniem wszyscy są tacy sami)."""
    return np.log(obs[:, 0, :]).mean(axis=0)


def train(model: MassModel, data: dict, iters: int = 600, lr: float = 5e-3, weight_decay: float = 1e-5,
          t_max: float = T_TRAIN, log_every: int = 100) -> list[float]:
    """Uczy model na obserwacjach z t ≤ t_max; strata to średni kwadrat błędu log-mas.

    Przy szumie względnym 5% błąd log-masy ma odchylenie ok. 0,05, więc strata ok. 0,0025 to poziom szumu.
    Adam z kosinusowym spadkiem kroku; cały zbiór uczący w jednym batchu.
    """
    mask = fit_mask(data["obs_index"], t_max)
    t = torch.as_tensor(TIMES[data["obs_index"][mask]], dtype=torch.float64)
    target = torch.log(torch.as_tensor(data["obs"][:, mask, :], dtype=torch.float64))
    pulses = pulse_times(data["schedules"])
    # zanik wag tylko dla sieci: na log D, log ρ, log β i y0 ciągnąłby parametry w stronę 1
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    groups = [{"params": [p for n, p in named if n.startswith("net.")], "weight_decay": weight_decay},
              {"params": [p for n, p in named if not n.startswith("net.")], "weight_decay": 0.0}]
    opt = torch.optim.AdamW([g for g in groups if g["params"]], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    losses = []
    start = time.perf_counter()
    for it in range(iters):
        opt.zero_grad()
        loss = torch.mean((model(pulses, t) - target) ** 2)
        loss.backward()
        opt.step()
        sched.step()
        losses.append(loss.item())
        if log_every and (it % log_every == 0 or it == iters - 1):
            print(f"iter {it:4d}  strata {losses[-1]:.5f}  ({time.perf_counter() - start:.0f} s)", flush=True)
    return losses


# ---------------------------------------------------------------- sama DA i ocena (#40)

DA_NAMES = da.NAMES          # (D, rho, beta, R0)


def ode2_run(theta: np.ndarray, schedule: Schedule, t: np.ndarray = TIMES) -> np.ndarray:
    """ODE₂ z zadania 5 (ten sam K_eff, γ = γ₀ D, c z kształtu guza) dla dowolnego harmonogramu; (len(t), 2)."""
    params = da.model_params(theta)
    u0 = da.initial_state(theta[3])
    c0 = initial_beam_fraction(X, u0, params)
    m0 = float(tumor_mass(u0, X))
    ode = ODE2Params(rho=params.rho, K_eff=K_EFF, beta=params.beta, c=c0, gamma=GAMMA0 * params.D)
    m_in, m_out = simulate_ode2(c0 * m0, (1.0 - c0) * m0, ode, schedule, t)
    return np.stack([m_in, m_out], axis=1)


def calibrate_ode2(data: dict, t_max: float = T_TRAIN) -> dict:
    """Sama DA: MAP dla (D, ρ, β, R0) w ODE₂ na wszystkich harmonogramach uczących naraz.

    Reszty to błędy log-mas podzielone przez szum, plus tło z zadania 5 (normalne w log-parametrach),
    czyli 4D-Var z silnym więzem na wielu trajektoriach. Bez limitu wywołań.
    """
    mask = fit_mask(data["obs_index"], t_max)
    idx = data["obs_index"][mask]
    t = TIMES[: idx[-1] + 1]
    target = np.log(data["obs"][:, mask, :])
    z0 = np.log(da.to_theta(da.NOMINAL))
    bounds = np.log([da.BOUNDS[name] for name in DA_NAMES]).T

    def residual(z):
        theta = np.exp(z)
        pred = np.stack([ode2_run(theta, s, t)[idx] for s in data["schedules"]])
        return np.r_[((np.log(np.maximum(pred, 1e-12)) - target) / NOISE).ravel(), (z - z0) / da.BACKGROUND_STD]

    fit = least_squares(residual, z0, bounds=bounds, method="trf", x_scale="jac")
    return {"theta": np.exp(fit.x), "cost": float(fit.cost), "nfev": int(fit.nfev), "success": bool(fit.success)}


def window_errors(pred_mass: np.ndarray, true_mass: np.ndarray, t_max: float = T_TRAIN,
                  compartments: bool = False) -> dict:
    """Względny błąd L2 w oknie (t ≤ t_max) i poza nim, dla każdej trajektorii.

    Domyślnie dla masy całkowitej M = M_in + M_out, jak w zadaniu 5. Z `compartments=True` dla pary
    (M_in, M_out) naraz: wtedy błędy obu przedziałów nie mogą się znosić w sumie.
    """
    pred, true = (pred_mass, true_mass) if compartments else (pred_mass.sum(axis=-1), true_mass.sum(axis=-1))
    out = {}
    for name, mask in (("w oknie", TIMES <= t_max + 1e-9), ("poza oknem", TIMES > t_max + 1e-9)):
        diff = (pred[:, mask] - true[:, mask]).reshape(len(pred), -1)
        out[name] = np.linalg.norm(diff, axis=1) / np.linalg.norm(true[:, mask].reshape(len(true), -1), axis=1)
    return out
