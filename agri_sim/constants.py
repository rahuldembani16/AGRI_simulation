"""Structural constants. Contains NO results from any version of the manuscript."""
STRATA = ["micro", "small", "medium", "large", "commercial"]
STRATUM_LABELS = ["Smallholder (<5 ha)", "Small (5-50 ha)", "Medium (50-200 ha)",
                  "Large (200-500 ha)", "Commercial (>500 ha)"]
STRATUM_SHARES = [0.64, 0.21, 0.09, 0.04, 0.02]          # Eurostat Farm Structure Survey 2020
HA_BOUNDS = [(0.5, 5.0), (5.0, 50.0), (50.0, 200.0), (200.0, 500.0), (500.0, 2500.0)]
TIER_PRICE_EUR = [120.0, 240.0, 340.0, 650.0, 1200.0]   # illustrative; only a revenue index is reported
N_AGENTS = 200
N_ROUNDS = 100
N_SEEDS = 50
DP_EPSILONS = [0.5, 1.0, 2.0, 5.0]
DP_DELTA = 1e-5
MAIN_DIVERSITY_SHARE = 0.12
