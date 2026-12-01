# AGRI scenario analysis — simulation code

Code for the agent-based scenario analysis in *"Mapping Privacy-by-Design to Business Value in
Agricultural Data Ecosystems via Business Model Canvas"* (revised version).

**Parameters are pre-specified, not fitted.** All behavioural values are fixed in `agri_sim/spec.py`
by stated rules (gradient form, round values, analytic thresholds) and were set before any results
were inspected. No reported result is used anywhere as an input. Two reference quantities (clipping
bound, reference model quality) are computed from pilot seeds 1000–1009, which are never used for
reported results.

## Install and run (Python ≥ 3.10)
```bash
pip install -r requirements.txt
python scripts/run_main.py        # main spec, null model, threshold rule, ε sweep, ω frontier, OAT, tests (~3 min, 1 CPU)
python scripts/run_gsa.py A       # Sobol block A: privacy outputs (~2 min)
python scripts/run_gsa.py B       # Sobol block B: reward outputs (~4 min)
python scripts/make_figures.py    # Figs 4–6 and S1
```

## Layout
| Path | Content |
|---|---|
| `agri_sim/spec.py` | Pre-specified parameterisation, null model, analytic thresholds, clipping rule |
| `agri_sim/config.py` | Simulation configuration and treatment conditions |
| `agri_sim/data.py` | Farm population and non-IID local data |
| `agri_sim/dp.py` | Clipping, Gaussian mechanism, RDP accountant |
| `agri_sim/engine.py` | Marketplace simulation (FedAvg, central DP, Shapley tokens, utility, churn) |
| `agri_sim/metrics.py` | Seed-level summaries, Gini |
| `outputs/summary.csv` | Means and 95% CIs for every configuration (main, null, threshold) |
| `outputs/wilcoxon.csv` | Paired Wilcoxon tests (Supplementary Table S9) |
| `outputs/oat.csv` | One-at-a-time extremes (Supplementary Table S10) |
| `outputs/gsa_*_samples.csv`, `gsa_*_indices.csv` | Sobol samples, outputs and indices |
| `outputs/main.npz` | Seed-level arrays for all configurations |
| `outputs/config_main.json`, `config_null.json`, `reference_values.json` | Exact parameter values used |
| `outputs/fig*.pdf/png` | Figures |
