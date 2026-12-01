from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import Condition, SimConfig
from .data import Population, build_population, rmse
from .dp import clip_updates, noise_multiplier_for_epsilon
from .metrics import gini


@dataclass
class RunResult:
    condition: Condition
    seeds: list
    part_stratum: np.ndarray
    part_overall: np.ndarray
    rmse: np.ndarray
    revenue: np.ndarray
    revenue_stratum: np.ndarray
    tokens_total: np.ndarray
    benefit_total: np.ndarray
    stratum: np.ndarray
    sigma: float


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def run_condition(cfg: SimConfig, cond: Condition, seeds, pop: Population | None = None) -> RunResult:
    seeds = list(seeds)
    pop = build_population(cfg, seeds) if pop is None else pop
    S, N, d, T = len(seeds), cfg.n_agents, cfg.n_features, cfg.n_rounds
    k = pop.stratum
    nK = int(k.max()) + 1
    onehot_k = np.eye(nK)[k]
    cnt_k = onehot_k.sum(0)

    rng_a = [np.random.default_rng([s, 2]) for s in seeds]
    def het(name):
        base = cfg.arr(name)[k]
        mult = np.stack([r.lognormal(-0.5 * cfg.heterogeneity_cv**2, cfg.heterogeneity_cv, N) for r in rng_a])
        return base[None, :] * mult

    alpha, lam_p, psi, kappa, mu_c = het("alpha"), het("privacy_risk"), het("noise_perception"), \
        het("compliance_value"), het("participation_cost")
    lam_p = lam_p * cfg.arr("lam")[k]
    mu_c = mu_c * cfg.arr("mu")[k]
    beta, gamma, tau = cfg.arr("beta")[k], cfg.arr("gamma")[k], cfg.arr("tau")[k]
    contrib = cfg.arr("mu")[k] * cfg.arr("contribution_cost")[k]
    price = cfg.arr("tier_price")[k]
    div_size_w = cfg.arr("diversity_size_weight")[k]
    size_val = (pop.hectares / np.median(pop.hectares, axis=1, keepdims=True)) ** cfg.benefit_size_elasticity

    dp = cond.dp_epsilon is not None
    token = cond.token is not None
    sigma = noise_multiplier_for_epsilon(cond.dp_epsilon, T, cfg.dp_delta) if dp else 0.0
    protection = cfg.protection_half_eps / (cfg.protection_half_eps + cond.dp_epsilon) if dp else 0.0

    rng_run = [np.random.default_rng([s, 3]) for s in seeds]
    U_choice = np.stack([r.random((T, N)) for r in rng_run], axis=1)
    rng_noise = [np.random.default_rng([s, 4]) for s in seeds]
    rng_perm = [np.random.default_rng([s, 5]) for s in seeds]

    w = pop.w_init.copy()
    w_rel = pop.w_init.copy()
    engagement = np.ones((S, N))
    below = np.zeros((S, N), int)
    S_ema = np.full(S, cfg.prior_accuracy)
    if dp:
        sigma_ref = noise_multiplier_for_epsilon(1.0, T, cfg.dp_delta)
        sigma_perc = sigma_ref * (sigma / sigma_ref) ** cfg.noise_curvature
        nu = sigma_perc * cfg.clip_norm * np.sqrt(d) / (cfg.nominal_participation * N * pop.y_val_std)
    else:
        nu = np.zeros(S)
    rmse_init = rmse(pop.w_init, pop)
    w_bound = cfg.param_bound * np.linalg.norm(pop.w_init, axis=1, keepdims=True)
    T_exp = np.full((S, N), cfg.token_pool / (0.75 * N)) if token else np.zeros((S, N))
    y_std = pop.y_val_std

    out_part = np.zeros((S, T, nK)); out_rmse = np.zeros((S, T)); out_rev = np.zeros((S, T, nK))
    tok_tot = np.zeros((S, N)); ben_tot = np.zeros((S, N))
    region_oh = np.eye(cfg.n_regions)[pop.region]
    crop_oh = np.eye(cfg.n_crops)[pop.crop]

    R_serv = 1.0 + (kappa if cond.pbd_certified else 0.0)
    P_risk = lam_p * (1.0 - protection)
    C_cost = mu_c + (contrib if token else 0.0)

    for t in range(T):
        A_hat = S_ema[:, None] - psi * nu[:, None]
        U = alpha * A_hat + beta * R_serv + gamma * cfg.token_to_cash * T_exp - P_risk - C_cost
        p = engagement * _sigmoid((U - tau) / cfg.choice_temperature)
        m = (U_choice[t] < p).astype(float)
        n_part = m.sum(1)

        delta = np.einsum("snde,sne->snd", pop.M_local, w[:, None, :] - pop.w_local) \
            - (w[:, None, :] - pop.w_local)
        if dp:
            used = clip_updates(delta, cfg.clip_norm)
            wt = m
        else:
            used = delta
            wt = m * pop.n_samples if cfg.aggregation == "samples" else m
        den = wt.sum(1)
        agg = np.einsum("sn,snd->sd", wt, used) / np.maximum(den, 1e-12)[:, None]
        if dp:
            scale = sigma * cfg.clip_norm * (1.0 if cfg.literal_eq1_noise else 1.0 / np.maximum(n_part, 1))
            noise = np.stack([r.normal(0, 1, d) for r in rng_noise]) * scale[:, None]
            agg = agg + noise * (n_part > 0)[:, None]
        agg = agg * (den > 0)[:, None]
        rmse_prev = rmse(w, pop)

        tokens = np.zeros((S, N))
        if token:
            wt_val = m * pop.n_samples ** cfg.shapley_size_exponent
            if cfg.shapley_value == "data":
                phi = shapley_mc(cfg, pop, 0.0, 1.0, pop.w_init, pop.w_local, wt_val, rmse_init, rng_perm)
            else:
                phi = shapley_mc(cfg, pop, w, cfg.server_lr, w, used, wt_val, rmse_prev, rng_perm)
            pos = np.maximum(phi, 0) * m
            tot = pos.sum(1, keepdims=True)
            sh = np.where(tot > 0, pos / np.maximum(tot, 1e-12), m / np.maximum(n_part, 1)[:, None])
            if cond.token == "modified":
                f_reg = np.einsum("sn,snr->sr", m, region_oh) / np.maximum(n_part, 1)[:, None]
                f_crop = np.einsum("sn,snc->sc", m, crop_oh) / np.maximum(n_part, 1)[:, None]
                rr = np.einsum("snr,sr->sn", region_oh, f_reg)
                rc = np.einsum("snc,sc->sn", crop_oh, f_crop)
                dv = m * div_size_w * (np.maximum(rr, 1e-6) * np.maximum(rc, 1e-6)) ** (-cfg.rarity_exponent)
                dsh = dv / np.maximum(dv.sum(1, keepdims=True), 1e-12)
                sh = (1 - cond.diversity_share) * sh + cond.diversity_share * dsh
            tokens = cfg.token_pool * sh

        w = w + cfg.server_lr * agg
        nrm = np.linalg.norm(w, axis=1, keepdims=True)
        w = w * np.minimum(1.0, w_bound / np.maximum(nrm, 1e-12))
        b_rel = cfg.release_ema
        w_rel_new = b_rel * w_rel + (1 - b_rel) * w
        r_new = rmse(w_rel_new, pop)
        skill = np.clip(1.0 - r_new / y_std, 0.0, 1.0)
        w_rel = w_rel_new

        U_real = alpha * (skill[:, None] - psi * nu[:, None]) + beta * R_serv + gamma * cfg.token_to_cash * tokens \
            - P_risk - C_cost
        ok = U_real >= tau
        part = m > 0
        below = np.where(part, np.where(ok, 0, below + 1), below)
        decay = part & (below >= cfg.churn_patience)
        recover = part & ok
        engagement = np.where(decay, engagement * cfg.churn_decay, engagement)
        engagement = np.where(recover, engagement + cfg.churn_recovery * (1 - engagement), engagement)

        rho = cfg.expectation_ema
        S_ema = (1 - rho) * S_ema + rho * skill
        if token:
            stratum_mean = (tokens @ onehot_k) / np.maximum(m @ onehot_k, 1e-12)
            has = (m @ onehot_k) > 0
            peer = np.where(has, stratum_mean, T_exp @ onehot_k / cnt_k)[:, k]
            T_exp = (1 - rho) * T_exp + rho * np.where(part, tokens, peer)

        tok_tot += tokens
        ben_tot += m * size_val * skill[:, None] + cfg.token_to_cash * tokens
        out_part[:, t] = (m @ onehot_k) / cnt_k
        out_rev[:, t] = (m * price) @ onehot_k
        out_rmse[:, t] = r_new

    return RunResult(cond, seeds, out_part, out_part @ cnt_k / N, out_rmse, out_rev.sum(-1), out_rev,
                     tok_tot, ben_tot, k, sigma)


def shapley_mc(cfg: SimConfig, pop: Population, offset, scale, base, vecs, wt, rmse0, rng_perm) -> np.ndarray:
    S, N = wt.shape
    M = cfg.shapley_perms
    perms = np.stack([np.argsort(r.random((M, N)), axis=1) for r in rng_perm])
    D = np.take_along_axis(vecs[:, None, :, :], perms[..., None], axis=2)
    Wp = np.take_along_axis(np.broadcast_to(wt[:, None, :], (S, M, N)), perms, axis=2)
    num = np.cumsum(Wp[..., None] * D, axis=2)
    den = np.cumsum(Wp, axis=2)
    off = np.broadcast_to(np.asarray(offset, float), base.shape)[:, None, None, :]
    models = off + scale * num / np.maximum(den, 1e-12)[..., None]
    models = np.where((den > 0)[..., None], models, base[:, None, None, :])
    r = rmse(models, pop)
    prev = np.concatenate([np.broadcast_to(rmse0[:, None, None], (S, M, 1)), r[..., :-1]], axis=2)
    marg = prev - r
    phi = np.zeros((S, M, N))
    np.put_along_axis(phi, perms, marg, axis=2)
    return phi.mean(1)
