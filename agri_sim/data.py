from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import constants as K
from .config import SimConfig


@dataclass
class Population:
    stratum: np.ndarray
    hectares: np.ndarray
    region: np.ndarray
    crop: np.ndarray
    n_samples: np.ndarray
    w_local: np.ndarray
    M_local: np.ndarray
    A_val: np.ndarray
    b_val: np.ndarray
    c_val: np.ndarray
    y_val_std: np.ndarray
    w_true: np.ndarray
    w_init: np.ndarray


def _skewed_probs(n: int, skew: float) -> np.ndarray:
    z = np.linspace(-1.0, 1.0, n)
    p = np.exp(skew * z)
    return p / p.sum()


def build_population(cfg: SimConfig, seeds) -> Population:
    seeds = list(seeds)
    S, N, d = len(seeds), cfg.n_agents, cfg.n_features
    counts = cfg.stratum_counts()
    stratum = np.repeat(np.arange(len(counts)), counts)

    hect = np.empty((S, N)); region = np.empty((S, N), int); crop = np.empty((S, N), int)
    n_s = np.empty((S, N)); w_loc = np.empty((S, N, d)); M_loc = np.empty((S, N, d, d))
    A_v = np.empty((S, d, d)); b_v = np.empty((S, d)); c_v = np.empty(S); y_std = np.empty(S)
    w_true_all = np.empty((S, d)); w_init = np.empty((S, d))
    I = np.eye(d)

    for si, seed in enumerate(seeds):
        rng = np.random.default_rng([seed, 1])
        w_true = rng.normal(0, 1, d)
        region_mu = rng.normal(0, cfg.region_shift, (cfg.n_regions, d))
        crop_dev = rng.normal(0, cfg.crop_effect, (cfg.n_crops, d))
        w_true_all[si] = w_true

        for k in range(len(counts)):
            idx = stratum == k
            lo, hi = K.HA_BOUNDS[k]
            hect[si, idx] = np.exp(rng.uniform(np.log(lo), np.log(hi), idx.sum()))
            region[si, idx] = rng.choice(cfg.n_regions, idx.sum(), p=_skewed_probs(cfg.n_regions, cfg.region_skew[k]))
            crop[si, idx] = rng.choice(cfg.n_crops, idx.sum(), p=_skewed_probs(cfg.n_crops, cfg.crop_skew[k]))
            n_s[si, idx] = np.maximum(4, rng.poisson(cfg.samples_mean[k], idx.sum()))

        for i in range(N):
            k = stratum[i]
            n = int(n_s[si, i])
            X = region_mu[region[si, i]] + rng.normal(0, 1, (n, d))
            y = X @ (w_true + crop_dev[crop[si, i]]) + rng.normal(0, cfg.label_noise[k], n)
            X = X * (rng.random((n, d)) >= cfg.sparsity[k])
            A = X.T @ X / n + cfg.ridge * I
            b = X.T @ y / n
            w_loc[si, i] = np.linalg.solve(A, b)
            M_loc[si, i] = np.linalg.matrix_power(I - cfg.local_lr * A, cfg.local_steps)

        src = rng.integers(0, N, cfg.n_val)
        Xv = region_mu[region[si, src]] + rng.normal(0, 1, (cfg.n_val, d))
        wv = w_true[None, :] + crop_dev[crop[si, src]]
        yv = np.einsum("nd,nd->n", Xv, wv) + rng.normal(0, cfg.val_label_noise, cfg.n_val)
        A_v[si] = Xv.T @ Xv / cfg.n_val
        b_v[si] = Xv.T @ yv / cfg.n_val
        c_v[si] = yv @ yv / cfg.n_val
        y_std[si] = yv.std()

        n_pub = cfg.public_samples
        if n_pub > 0:
            src = rng.integers(0, N, n_pub)
            Xp = region_mu[region[si, src]] + rng.normal(0, 1, (n_pub, d))
            yp = np.einsum("nd,nd->n", Xp, w_true[None, :] + crop_dev[crop[si, src]])                 + rng.normal(0, cfg.label_noise[1], n_pub)
            Xp = Xp * (rng.random((n_pub, d)) >= cfg.public_sparsity)
            w_init[si] = np.linalg.solve(Xp.T @ Xp / n_pub + cfg.ridge * I, Xp.T @ yp / n_pub)
        else:
            w_init[si] = 0.0

    return Population(stratum, hect, region, crop, n_s, w_loc, M_loc, A_v, b_v, c_v, y_std, w_true_all, w_init)


def rmse(w: np.ndarray, pop: Population) -> np.ndarray:
    S = w.shape[0]
    extra = w.ndim - 2
    A = pop.A_val.reshape((S,) + (1,) * extra + pop.A_val.shape[1:])
    b = pop.b_val.reshape((S,) + (1,) * extra + (-1,))
    c = pop.c_val.reshape((S,) + (1,) * extra)
    mse = np.einsum("...d,...de,...e->...", w, A, w) - 2 * np.einsum("...d,...d->...", w, b) + c
    return np.sqrt(np.maximum(mse, 1e-12))
