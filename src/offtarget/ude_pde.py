"""Zadanie 6.5. UDE dla pola gęstości po asymilacji PDE_simple z zadania 5.

u_t = D u_xx + ρ u(1 − u/K) − β R(x) U(t) u + u(1 − u/K) g_φ(u/K).

4D-Var ustala D, ρ, β i promień początkowy. Uczymy tylko g_φ, wspólne dla
wszystkich węzłów i chwil. Oba etapy widzą te same zaszumione migawki pola.
"""

from dataclasses import replace
from itertools import pairwise

import numpy as np
import torch
from scipy.special import exprel
from torch import nn

from . import da
from .config import SEED
from .data import sample_scenarios
from .model import Params, Schedule, beam
from .observables import tumor_mass
from .sa import TIMES, X
from .solvers import simulate

TRAIN_END = da.time_index(da.WINDOWS["forward"][1])
# Jak w solvers.simulate(method="cn"), 3 podkroki na 0,05.
SUBSTEPS = int(np.ceil((TIMES[1] - TIMES[0]) / 0.02))
DT = (TIMES[1] - TIMES[0]) / SUBSTEPS


class UDEPDE(nn.Module):
    """Solver dla siatki zadania 5. Wszystkie współczynniki poza siecią są stałe."""

    def __init__(self, p: Params, schedule: Schedule, u0: np.ndarray):
        super().__init__()
        self.rho, self.K = p.rho, p.K
        self.register_buffer("u0", torch.as_tensor(u0, dtype=torch.float64).clone(), persistent=False)
        # Po parzystym przedłużeniu laplasjan Neumanna ma bazę Fouriera.
        # Mnożnik Cranka–Nicolsona (1 + hDλ/2)/(1 − hDλ/2) dla różnic centralnych.
        k = np.arange(len(X))
        dx = X[1] - X[0]
        lam = -4 * np.sin(np.pi * k / (2 * (len(X) - 1))) ** 2 / dx**2
        z = 0.5 * DT * p.D * lam
        self.register_buffer("cn", torch.from_numpy((1 + z) / (1 - z)), persistent=False)

        # Półkroki reakcji jak w solvers.reaction_exact. exprel(z) = (exp(z) − 1)/z.
        h = DT / 2
        t = np.arange(2 * SUBSTEPS * (len(TIMES) - 1) + 1) * h
        doses = np.array([schedule.integral(a, b) for a, b in pairwise(t)])
        ah = p.rho * h - p.beta * doses[:, None] * beam(X, p)
        self.register_buffer("growth", torch.from_numpy(np.exp(ah)), persistent=False)
        self.register_buffer("saturation", torch.from_numpy((p.rho / p.K) * h * exprel(ah)), persistent=False)

        # Stały start sieci we wszystkich powtórzeniach. Zmienia się tylko szum pomiaru.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(SEED)
            self.net = nn.Sequential(nn.Linear(1, 8), nn.Tanh(), nn.Linear(8, 1), nn.Tanh()).double()
        nn.init.zeros_(self.net[2].weight)
        nn.init.zeros_(self.net[2].bias)

    @classmethod
    def from_da(cls, theta):
        return cls(da.model_params(theta), da.SCHEDULE, da.initial_state(theta[3]))

    def correction(self, u):
        """Lokalna poprawka reakcji znika dla u = 0 oraz u = K. |g| ≤ ρ/4."""
        fraction = u / self.K
        g = 0.25 * self.rho * self.net((2 * fraction - 1).unsqueeze(-1)).squeeze(-1)
        return u * (1 - fraction) * g

    def _half_correction(self, u):
        # Jawna metoda punktu środkowego dla półkroku samej poprawki.
        return u + (DT / 2) * self.correction(u + (DT / 4) * self.correction(u))

    def _reaction(self, u, i):
        return u * self.growth[i] / (1 + u * self.saturation[i])

    def forward(self, end: int = len(TIMES) - 1):
        """Pole do indeksu end włącznie. Rozszczepienie symetryczne wokół kroku PDE."""
        if not 0 <= end < len(TIMES):
            raise ValueError("Indeks końcowy poza siatką czasu.")
        u = self.u0
        fields = [u]
        for j in range(end * SUBSTEPS):
            u = self._half_correction(u)
            u = self._reaction(u, 2 * j)
            extended = torch.cat((u, u[1:-1].flip(0)))
            u = torch.fft.irfft(torch.fft.rfft(extended) * self.cn)[:len(X)]
            u = self._reaction(u, 2 * j + 1)
            u = self._half_correction(u)
            if (j + 1) % SUBSTEPS == 0:
                fields.append(u)
        return torch.stack(fields)

    @torch.no_grad()
    def predict(self):
        return self().numpy()


def train(model: UDEPDE, index, snapshots, iterations: int = 20):
    """Dopasuj sieć wyłącznie do wybranych migawek. Kara L2 względem startu z zerową poprawką."""
    index = np.asarray(index)
    if index.ndim != 1 or not len(index) or index.min() < 0 or index.max() > TRAIN_END:
        raise ValueError("Migawki muszą pochodzić z okna asymilacji [0, 3].")
    target = torch.as_tensor(snapshots, dtype=torch.float64)
    if target.shape != (len(index), len(da.PIXELS)):
        raise ValueError("Potrzebna jest jedna migawka na każdą chwilę obserwacji.")
    start = [p.detach().clone() for p in model.net.parameters()]
    opt = torch.optim.LBFGS(model.net.parameters(), max_iter=iterations, line_search_fn="strong_wolfe")

    def objective():
        opt.zero_grad()
        predicted = model(int(index.max()))[index][:, da.PIXELS]
        data = ((predicted - target) / da.NOISE_FIELD).square().sum()
        penalty = sum((p - p0).square().sum() for p, p0 in zip(model.net.parameters(), start))
        loss = data + penalty
        loss.backward()
        return loss

    opt.step(objective)


def forecast_scores(pred, truth):
    """Względne L2 masy oraz całego pola po ostatniej obserwacji, względem czystego PDE."""
    mask = da.forecast_mask("forward")
    return {
        "L2_M": da.forecast_error(tumor_mass(pred, X), tumor_mass(truth, X), "forward"),
        "L2_u": float(np.linalg.norm(pred[mask] - truth[mask]) / np.linalg.norm(truth[mask])),
    }


def run_trial(n: int, seed: int):
    """Parowane porównanie PDE_simple i UDE/PDE dla jednej realizacji szumu z zadania 5."""
    data = da.make_truth(np.random.default_rng(seed))
    index = da.observation_times("forward", n)
    rows = np.searchsorted(da.OBS_INDEX, index)
    snapshots = data["obs_field"][rows]
    # API 4D-Var używa wierszy całego OBS_INDEX. Udostępniamy tylko pomiary z okna.
    obs = np.full_like(data["obs_field"], np.nan)
    obs[rows] = snapshots
    fit = da.fourdvar("pde", {"obs_field": obs}, "field", index, max(da.BUDGETS))
    if not fit["converged"]:
        raise RuntimeError(f"Brak zbieżności 4D-Var dla n={n}, ziarno={seed}")
    theta = fit["theta"]
    model = UDEPDE.from_da(theta)
    train(model, index, snapshots)
    scores = []
    for name, u in (("PDE_simple", da.pde_field(theta)), ("UDE/PDE", model.predict())):
        rmse = np.sqrt(np.mean((u[index][:, da.PIXELS] - snapshots) ** 2))
        scores.append({"n": n, "seed": seed, "model": name, "RMSE_obs": float(rmse),
                       **forecast_scores(u, data["u"]), **da.from_theta(theta)})
    return scores, model.net.state_dict()


def transfer_scores(theta, weights, count=12):
    """Nowe plany wiązki i harmonogramy dla tego samego pacjenta, bez ponownego dopasowania."""
    plans, schedules = sample_scenarios(count, np.random.default_rng(SEED), split="test")
    u0 = da.initial_state(theta[3])
    true_theta = da.to_theta(da.TRUTH)
    results = []
    for i, (plan, schedule) in enumerate(zip(plans, schedules)):
        # Z generatora bierzemy tylko geometrię i harmonogram. Parametry pacjenta są stałe.
        p = replace(da.model_params(theta), r=plan.r, s=plan.s)
        p_true = replace(da.model_params(true_theta), r=plan.r, s=plan.s)
        truth = simulate(p_true, schedule, X, TIMES, u0=da.initial_state(true_theta[3]), method="cn")
        base = simulate(p, schedule, X, TIMES, u0=u0, method="cn")
        model = UDEPDE(p, schedule, u0)
        model.net.load_state_dict(weights)
        for name, u in (("PDE_simple", base), ("UDE/PDE", model.predict())):
            results.append({"plan": i, "r": p.r, "s": p.s, "frakcje": len(schedule.times),
                            "model": name, **forecast_scores(u, truth)})
    return results
