"""Pre-specified parameterisation (main specification, null model, sensitivity designs).

All behavioural values were fixed BEFORE any results were inspected, following four rules:
  1. Ordinal assumptions from the literature are expressed as a linear gradient across the five
     strata: value_k = base * (1 + g * (2 - k) / 2), k = 0 (smallest) ... 4 (largest).
     g = 0 gives identical values for all strata (null model); g = 0.5 gives 1.5x base for
     smallholders and 0.5x base for commercial farms.
  2. Round values are used for every base level; nothing is tuned to an output.
  3. Participation thresholds tau_k are set analytically (not by simulation) so that a farm with
     average preferences in stratum k participates with probability p0 = 0.75 at the reference
     model quality s_ref, which removes baseline differences between strata.
  4. Technical DP choices follow standard practice: the clipping bound C is the median norm of
     first-round client updates.
"""
from __future__ import annotations
import numpy as np
from .config import SimConfig

K = np.arange(5)

def gradient(base: float, g: float) -> list:
    return [float(base * (1 + g * (2 - k) / 2)) for k in K]

MAIN = dict(
    alpha_base=2.0, g_alpha=0.5,          # weight on perceived accuracy (smallholders higher)
    lam_base=1.0,   g_lam=0.5,            # weight on perceived privacy risk (smallholders higher)
    mu_base=1.0,    g_mu=0.5,             # weight on participation cost (smallholders higher)
    participation_cost=0.5,
    e0=1.0,                               # perceived risk reduction = e0/(e0+eps): 50% at eps=1
    kappa=0.5,                            # compliance benefit, large and commercial strata only
    psi=0.0,                              # extra perceived-noise penalty (0 = farms react to actual model quality only)
    token_to_cash=1.5,                    # equal-share token value ~ 1 utility unit (= service benefit)
    contribution_cost=0.5,                # extra effort cost of contributing in token markets
    div_slope=0.8,                        # diversity size weights 1, .8, .6, .4, .2
    rarity=1.0,                           # inverse-frequency rarity weighting (region x crop)
    shapley_q=1.0,                        # coalition models weight members by sample size
    p0=0.75,
)

S_REF = None   # filled by reference_skill()

def _null(params: dict) -> dict:
    q = dict(params); q.update(g_alpha=0.0, g_lam=0.0, g_mu=0.0)
    q["kappa_all"] = params["kappa"] * 0.06     # population mean of kappa (strata 4 and 5 = 6% of farms)
    return q

def build(params: dict, s_ref: float, clip: float, base: SimConfig | None = None) -> SimConfig:
    base = SimConfig() if base is None else base
    p = dict(MAIN); p.update(params)
    alpha = gradient(p["alpha_base"], p["g_alpha"])
    lam = gradient(p["lam_base"], p["g_lam"])
    mu = gradient(p["mu_base"], p["g_mu"])
    psi = [float(p["psi"] * a / p["alpha_base"]) for a in alpha] if p["alpha_base"] > 0 else [0.0] * 5
    kappa = [p["kappa_all"]] * 5 if "kappa_all" in p else [0, 0, 0, p["kappa"], p["kappa"]]
    pc = p["participation_cost"]
    temp = base.choice_temperature if "temp" not in p else p["temp"]
    tau = [alpha[k] * s_ref + 1.0 - lam[k] * 1.0 - mu[k] * pc - temp * np.log(p["p0"] / (1 - p["p0"]))
           for k in K]
    return base.with_(alpha=alpha, lam=lam, mu=mu, privacy_risk=[1.0] * 5, participation_cost=[pc] * 5,
                      beta=[1.0] * 5, gamma=[1.0] * 5, noise_perception=psi, compliance_value=kappa,
                      protection_half_eps=float(p["e0"]), token_to_cash=float(p["token_to_cash"]),
                      contribution_cost=[float(p["contribution_cost"])] * 5,
                      diversity_size_weight=[float(1 - p["div_slope"] * k / 4) for k in K],
                      rarity_exponent=float(p["rarity"]), shapley_size_exponent=float(p["shapley_q"]),
                      tau=[float(t) for t in tau], clip_norm=float(clip), noise_curvature=1.0,
                      choice_temperature=float(temp), shapley_value="data")

def median_clip(pop) -> float:
    w = pop.w_init
    d = np.einsum("snde,sne->snd", pop.M_local, w[:, None, :] - pop.w_local) - (w[:, None, :] - pop.w_local)
    return float(np.median(np.linalg.norm(d, axis=-1)))
