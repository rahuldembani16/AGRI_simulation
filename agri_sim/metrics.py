from __future__ import annotations
import numpy as np

def gini(x, axis=-1):
    x = np.sort(np.maximum(np.asarray(x, float), 0), axis=axis)
    x = np.moveaxis(x, axis, -1); n = x.shape[-1]; tot = x.sum(-1)
    g = (2 * (np.arange(1, n + 1) * x).sum(-1) / np.maximum(tot, 1e-12) - (n + 1)) / n
    return np.where(tot > 0, g, np.nan)

def seed_summary(res, cfg) -> dict:
    """One value per seed; all time-averaged outcomes use the final window (rounds 81-100)."""
    W = cfg.final_window
    return {
        "part": res.part_stratum[:, -W:, :].mean(1),          # (seeds, strata)
        "part_overall": res.part_overall[:, -W:].mean(1),
        "rmse": res.rmse[:, -W:].mean(1),
        "revenue": res.revenue[:, -W:].mean(1),
        "token_gini": gini(res.tokens_total) if res.tokens_total.sum() > 0 else np.full(len(res.seeds), np.nan),
        "part_traj": res.part_stratum,
    }
