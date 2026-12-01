"""Main specification, null model, alternative decision rule, epsilon sweep, allocation frontier,
one-at-a-time extremes, and seed-level statistics. Results -> outputs/*.csv, outputs/main.npz"""
import sys, json, time, itertools
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agri_sim.config import SimConfig, Condition
from agri_sim.data import build_population
from agri_sim.engine import run_condition
from agri_sim.metrics import seed_summary
from agri_sim import spec
from agri_sim.constants import STRATUM_LABELS

OUT = Path(__file__).resolve().parent.parent / "outputs"; OUT.mkdir(exist_ok=True)
PILOT = list(range(1000, 1010)); SEEDS = list(range(50))
t0 = time.time()

# --- reference values from PILOT seeds only (never the evaluation seeds) ---
base = SimConfig()
pop_p = build_population(base, PILOT)
clip = spec.median_clip(pop_p)
s_ref = 0.6
for _ in range(2):
    cfg = spec.build({}, s_ref, clip)
    r = run_condition(cfg, Condition("baseline"), PILOT, pop_p)
    s_ref = float(np.clip(1 - r.rmse[:, -20:].mean(1) / pop_p.y_val_std, 0, 1).mean())
json.dump({"clip_norm": clip, "s_ref": s_ref}, open(OUT / "reference_values.json", "w"), indent=2)
print(f"clip={clip:.3f}  s_ref={s_ref:.3f}")

pop = build_population(base, SEEDS)
def run(params, cond, temp=None):
    p = dict(params)
    if temp is not None: p["temp"] = temp
    cfg = spec.build(p, s_ref, p.pop("clip", clip) if "clip" in p else clip)
    return seed_summary(run_condition(cfg, cond, SEEDS, pop), cfg), cfg

C = {"baseline": Condition("baseline"),
     **{f"dp{e:g}": Condition(f"dp{e:g}", dp_epsilon=e) for e in (0.5, 1.0, 2.0, 5.0)},
     "pure": Condition("pure", token="shapley"),
     "mod": Condition("mod", token="modified", diversity_share=0.12),
     "dp1_mod": Condition("dp1_mod", dp_epsilon=1.0, token="modified", diversity_share=0.12)}
for w in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30):
    C[f"mod{int(w*100)}"] = Condition(f"mod{int(w*100)}", token="modified", diversity_share=w)
    C[f"dp1_mod{int(w*100)}"] = Condition(f"dp1_mod{int(w*100)}", dp_epsilon=1.0, token="modified", diversity_share=w)
C["dp1_pure"] = Condition("dp1_pure", dp_epsilon=1.0, token="shapley")

R = {}
for name, cond in C.items():
    R[("main", name)], cfg_main = run({}, cond)
for name in ("baseline", "dp1", "pure", "mod"):
    R[("null", name)], cfg_null = run(spec._null(spec.MAIN), C[name])
    R[("threshold", name)], _ = run({}, C[name], temp=0.05)
print(f"core runs done {time.time()-t0:.0f}s")

# one-at-a-time extremes (non-token, cheap): DP effect by stratum
oat_rows = []
oat = {"lam_mult": [0, 0.5, 1, 2, 4], "e0": [0.1, 0.3, 1, 3, 10], "kappa": [0, 0.25, 0.5, 1.0],
       "psi": [0, 2, 5, 10], "alpha_mult": [0, 0.5, 1, 2], "clip_mult": [0.2, 0.5, 1.0]}
for par, vals in oat.items():
    for v in vals:
        p = {}
        if par == "lam_mult": p["lam_base"] = spec.MAIN["lam_base"] * v
        elif par == "alpha_mult": p["alpha_base"] = spec.MAIN["alpha_base"] * v
        elif par == "clip_mult": p["clip"] = clip * v
        else: p[par] = v
        b, _ = run(dict(p), C["baseline"]); d, _ = run(dict(p), C["dp1"])
        ch = 100 * (d["part"].mean(0) - b["part"].mean(0))
        oat_rows.append(dict(parameter=par, value=v, **{f"base_{k}": 100*b["part"].mean(0)[k] for k in range(5)},
                             **{f"change_{k}": ch[k] for k in range(5)}, gap_change=ch[0] - ch[4],
                             rel_utility=100 * b["rmse"].mean() / d["rmse"].mean()))
pd.DataFrame(oat_rows).to_csv(OUT / "oat.csv", index=False)
print(f"OAT done {time.time()-t0:.0f}s")

# ---------- summaries ----------
def ci(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    return x.mean(), stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
bm = R[("main", "baseline")]
rows = []
for (variant, name), s in R.items():
    b = R[(variant, "baseline")]
    util = 100 * b["rmse"] / s["rmse"]; rev = 100 * s["revenue"] / b["revenue"]
    row = dict(variant=variant, condition=name)
    for k in range(5):
        row[f"part_{k}"], row[f"part_{k}_ci"] = [100 * v for v in ci(s["part"][:, k])]
    row["part_overall"], row["part_overall_ci"] = [100 * v for v in ci(s["part_overall"])]
    row["rel_utility"], row["rel_utility_ci"] = ci(util)
    row["revenue_index"], row["revenue_index_ci"] = ci(rev)
    row["token_gini"], row["token_gini_ci"] = ci(s["token_gini"]) if not np.all(np.isnan(s["token_gini"])) else (np.nan, np.nan)
    rows.append(row)
summ = pd.DataFrame(rows); summ["variant"] = summ["variant"].astype(str); summ.to_csv(OUT / "summary.csv", index=False)

# ---------- seed-level paired tests ----------
def rb(diff):
    d = diff[diff != 0]; r = stats.rankdata(np.abs(d))
    return (r[d > 0].sum() - r[d < 0].sum()) / r.sum() if len(d) else 0.0
def boot_ci(diff, n=10000, rng=np.random.default_rng(0)):
    idx = rng.integers(0, len(diff), (n, len(diff)))
    return np.percentile(np.median(diff[idx], axis=1), [2.5, 97.5])
tests = []
def add(label, a, b, outcome, xa, xb):
    diff = np.asarray(xb, float) - np.asarray(xa, float)
    W, p = stats.wilcoxon(xb, xa) if np.any(diff != 0) else (np.nan, 1.0)
    lo, hi = boot_ci(diff)
    tests.append(dict(comparison=label, outcome=outcome, mean_a=np.mean(xa), mean_b=np.mean(xb),
                      median_diff=np.median(diff), ci_lo=lo, ci_hi=hi, W=W, p_raw=p, r_rb=rb(diff)))
M = lambda n: R[("main", n)]
for k in range(5):
    add("baseline vs DP eps=1", "baseline", "dp1", f"participation {STRATUM_LABELS[k]} (pp)", 100*M("baseline")["part"][:, k], 100*M("dp1")["part"][:, k])
add("baseline vs DP eps=1", "", "", "participation overall (pp)", 100*M("baseline")["part_overall"], 100*M("dp1")["part_overall"])
add("baseline vs DP eps=1", "", "", "smallholder minus commercial participation (pp)",
    100*(M("baseline")["part"][:, 0]-M("baseline")["part"][:, 4]), 100*(M("dp1")["part"][:, 0]-M("dp1")["part"][:, 4]))
add("baseline vs DP eps=1", "", "", "RMSE", M("baseline")["rmse"], M("dp1")["rmse"])
add("baseline vs DP eps=1", "", "", "revenue", M("baseline")["revenue"], M("dp1")["revenue"])
add("baseline vs contribution-proportional", "", "", "smallholder participation (pp)", 100*M("baseline")["part"][:, 0], 100*M("pure")["part"][:, 0])
for o, f in [("smallholder participation (pp)", lambda s: 100*s["part"][:, 0]), ("token Gini", lambda s: s["token_gini"]),
             ("RMSE", lambda s: s["rmse"]), ("revenue", lambda s: s["revenue"])]:
    add("contribution-proportional vs diversity-weighted (12%)", "", "", o, f(M("pure")), f(M("mod")))
    add("DP + contribution-proportional vs DP + diversity-weighted", "", "", o, f(M("dp1_pure")), f(M("dp1_mod")))
add("main vs null model (DP eps=1 effect)", "", "", "change in smallholder minus commercial gap (pp)",
    100*((M("dp1")["part"][:, 0]-M("dp1")["part"][:, 4])-(M("baseline")["part"][:, 0]-M("baseline")["part"][:, 4])),
    100*((R[("null","dp1")]["part"][:, 0]-R[("null","dp1")]["part"][:, 4])-(R[("null","baseline")]["part"][:, 0]-R[("null","baseline")]["part"][:, 4])))
T = pd.DataFrame(tests); T["p_bonferroni"] = np.minimum(1, T["p_raw"] * len(T)); T.to_csv(OUT / "wilcoxon.csv", index=False)

np.savez_compressed(OUT / "main.npz", **{f"{v}__{n}__{k}": val for (v, n), s in R.items() for k, val in s.items()})
cfg_main_d = cfg_main.to_dict(); json.dump(cfg_main_d, open(OUT / "config_main.json", "w"), indent=1, default=float)
json.dump(cfg_null.to_dict(), open(OUT / "config_null.json", "w"), indent=1, default=float)
print(f"all done {time.time()-t0:.0f}s")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(summ[["variant","condition","part_0","part_1","part_2","part_3","part_4","part_overall","rel_utility","revenue_index","token_gini"]].round(1).to_string())
print(pd.DataFrame(oat_rows)[["parameter","value","change_0","change_4","gap_change","rel_utility"]].round(1).to_string())
