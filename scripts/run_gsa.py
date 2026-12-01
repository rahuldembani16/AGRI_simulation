"""Global variance-based sensitivity analysis (Sobol indices, Saltelli sampling) over all behavioural
parameters, in two blocks: (A) privacy outputs, (B) reward-allocation outputs. -> outputs/gsa_*.csv"""
import sys, json, time, functools
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import agri_sim.dp as dpmod, agri_sim.engine as eng
dpmod.noise_multiplier_for_epsilon = functools.lru_cache(None)(dpmod.noise_multiplier_for_epsilon)
eng.noise_multiplier_for_epsilon = dpmod.noise_multiplier_for_epsilon
from agri_sim.config import SimConfig, Condition
from agri_sim.data import build_population
from agri_sim.engine import run_condition
from agri_sim.metrics import seed_summary
from agri_sim import spec
from SALib.sample import sobol as sobol_sample
from SALib.analyze import sobol as sobol_analyze

OUT = Path(__file__).resolve().parent.parent / "outputs"
ref = json.load(open(OUT / "reference_values.json"))
block = sys.argv[1]
SEEDS = list(range(2000, 2005)) if block == "A" else list(range(3000, 3003))
base = SimConfig(shapley_perms=20 if block == "A" else 10)
pop = build_population(base, SEEDS)
BASE, DP1 = Condition("b"), Condition("d", dp_epsilon=1.0)
PURE, MOD = Condition("p", token="shapley"), Condition("m", token="modified", diversity_share=0.12)

if block == "A":
    problem = {"num_vars": 7, "names": ["g_alpha", "g_lam", "alpha_base", "lam_base", "log10_e0", "kappa", "psi"],
               "bounds": [[0, 1], [0, 1], [1, 3], [0.5, 1.5], [-1, 1], [0, 1], [0, 10]]}
    N = 256
else:
    problem = {"num_vars": 6, "names": ["g_mu", "token_to_cash", "contribution_cost", "div_slope", "rarity", "shapley_q"],
               "bounds": [[0, 1], [0.5, 3], [0.1, 1.0], [0, 1], [0, 2], [0.5, 1.5]]}
    N = 64
X = sobol_sample.sample(problem, N, calc_second_order=False, seed=7)
rows = []; t0 = time.time()
for i, x in enumerate(X):
    p = dict(zip(problem["names"], x))
    if "log10_e0" in p: p["e0"] = 10 ** p.pop("log10_e0")
    cfg = spec.build(p, ref["s_ref"], ref["clip_norm"], base)
    b = seed_summary(run_condition(cfg, BASE, SEEDS, pop), cfg)
    if block == "A":
        d = seed_summary(run_condition(cfg, DP1, SEEDS, pop), cfg)
        ch = 100 * (d["part"].mean(0) - b["part"].mean(0))
        rows.append(dict(gap_change=ch[0] - ch[4], overall_change=100 * (d["part_overall"].mean() - b["part_overall"].mean()),
                         smallholder_change=ch[0], commercial_change=ch[4],
                         rel_utility=100 * np.mean(b["rmse"] / d["rmse"])))
    else:
        pu = seed_summary(run_condition(cfg, PURE, SEEDS, pop), cfg)
        mo = seed_summary(run_condition(cfg, MOD, SEEDS, pop), cfg)
        rows.append(dict(pure_vs_base_smallholder=100 * (pu["part"][:, 0].mean() - b["part"][:, 0].mean()),
                         mod_vs_pure_smallholder=100 * (mo["part"][:, 0].mean() - pu["part"][:, 0].mean()),
                         gini_pure=np.nanmean(pu["token_gini"]),
                         gini_mod_minus_pure=np.nanmean(mo["token_gini"]) - np.nanmean(pu["token_gini"]),
                         utility_mod_vs_pure=100 * np.mean(pu["rmse"] / mo["rmse"])))
    if i % 200 == 0: print(f"{block}: {i}/{len(X)} {time.time()-t0:.0f}s", flush=True)
Y = pd.DataFrame(rows); S = pd.concat([pd.DataFrame(X, columns=problem["names"]), Y], axis=1)
S.to_csv(OUT / f"gsa_{block}_samples.csv", index=False)
res = []
for col in Y.columns:
    si = sobol_analyze.analyze(problem, Y[col].values, calc_second_order=False, seed=7, print_to_console=False)
    for j, n in enumerate(problem["names"]):
        res.append(dict(output=col, parameter=n, S1=si["S1"][j], S1_conf=si["S1_conf"][j], ST=si["ST"][j], ST_conf=si["ST_conf"][j]))
pd.DataFrame(res).to_csv(OUT / f"gsa_{block}_indices.csv", index=False)
print(f"{block} done {time.time()-t0:.0f}s, {len(X)} samples")
