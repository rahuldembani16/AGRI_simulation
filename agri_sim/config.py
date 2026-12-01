from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

import numpy as np

from . import constants as K



def _arr(*v):
    return field(default_factory=lambda: list(v))


@dataclass
class SimConfig:
    n_agents: int = K.N_AGENTS
    n_rounds: int = K.N_ROUNDS
    stratum_shares: list = field(default_factory=lambda: list(K.STRATUM_SHARES))
    tier_price: list = field(default_factory=lambda: list(K.TIER_PRICE_EUR))
    dp_delta: float = K.DP_DELTA

    n_features: int = 8
    n_regions: int = 6
    n_crops: int = 5
    samples_mean: list = _arr(12, 30, 80, 200, 500)
    sparsity: list = _arr(0.35, 0.25, 0.15, 0.08, 0.04)
    label_noise: list = _arr(1.20, 1.00, 0.80, 0.60, 0.50)
    crop_effect: float = 0.25
    region_shift: float = 0.5
    n_val: int = 2000
    val_label_noise: float = 0.5
    public_samples: int = 60
    public_sparsity: float = 0.4
    region_skew: list = _arr(1.5, 0.8, 0.0, -0.8, -1.5)
    crop_skew: list = _arr(1.5, 0.8, 0.0, -0.8, -1.5)

    local_steps: int = 5
    local_lr: float = 0.1
    ridge: float = 0.05
    server_lr: float = 1.0
    clip_norm: float = 0.2
    aggregation: str = "uniform"
    release_ema: float = 0.9
    param_bound: float = 3.0
    nominal_participation: float = 0.75
    noise_curvature: float = 1.0
    literal_eq1_noise: bool = False

    shapley_perms: int = 20
    shapley_value: str = "data"
    shapley_size_exponent: float = 0.5
    token_pool: float = 100.0
    token_to_cash: float = 1.0
    diversity_size_weight: list = _arr(1.0, 0.6, 0.3, 0.15, 0.05)
    rarity_exponent: float = 1.0
    contribution_cost: list = _arr(1.0, 0.8, 0.5, 0.3, 0.2)

    alpha: list = _arr(3.0, 2.5, 2.0, 1.5, 1.2)
    beta: list = _arr(1.0, 1.0, 1.0, 1.0, 1.0)
    gamma: list = _arr(1.0, 1.0, 1.0, 1.0, 1.0)
    lam: list = _arr(1.5, 1.2, 1.0, 0.8, 0.6)
    mu: list = _arr(1.0, 0.8, 0.6, 0.5, 0.4)
    tau: list = _arr(1.0, 1.0, 1.0, 1.0, 1.0)
    privacy_risk: list = _arr(1.0, 0.9, 0.8, 0.7, 0.6)
    participation_cost: list = _arr(0.5, 0.5, 0.5, 0.5, 0.5)
    noise_perception: list = _arr(5.0, 3.0, 1.5, 0.5, 0.25)
    compliance_value: list = _arr(0.0, 0.0, 0.0, 0.3, 0.8)
    protection_half_eps: float = 1.0
    heterogeneity_cv: float = 0.25
    choice_temperature: float = 0.35
    prior_accuracy: float = 0.6
    expectation_ema: float = 0.3

    churn_patience: int = 3
    churn_decay: float = 0.85
    churn_recovery: float = 0.10

    benefit_size_elasticity: float = 0.5
    final_window: int = 20
    population_scale: float = 1.0

    def arr(self, name: str) -> np.ndarray:
        return np.asarray(getattr(self, name), dtype=float)

    def stratum_counts(self) -> np.ndarray:
        raw = np.asarray(self.stratum_shares) * self.n_agents
        counts = np.floor(raw).astype(int)
        counts[np.argsort(-(raw - counts))[: self.n_agents - counts.sum()]] += 1
        return counts

    def with_(self, **kw) -> "SimConfig":
        return replace(self, **kw)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "SimConfig":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


@dataclass(frozen=True)
class Condition:
    name: str
    dp_epsilon: float | None = None
    token: str | None = None
    diversity_share: float = K.MAIN_DIVERSITY_SHARE

    @property
    def pbd_certified(self) -> bool:
        return self.dp_epsilon is not None


