from __future__ import annotations

import numpy as np

_ALPHAS = np.concatenate([np.linspace(1.01, 10, 400), np.linspace(10.1, 2000, 4000)])


def rdp_gaussian_epsilon(sigma: float, rounds: int, delta: float) -> float:
    a = _ALPHAS
    eps = rounds * a / (2.0 * sigma**2) + np.log(1.0 / delta) / (a - 1.0)
    return float(eps.min())


def noise_multiplier_for_epsilon(target_eps: float, rounds: int, delta: float,
                                 lo: float = 1e-2, hi: float = 1e4, tol: float = 1e-6) -> float:
    for _ in range(200):
        mid = np.sqrt(lo * hi)
        if rdp_gaussian_epsilon(mid, rounds, delta) > target_eps:
            lo = mid
        else:
            hi = mid
        if hi / lo - 1 < tol:
            break
    return float(hi)


def clip_updates(updates: np.ndarray, C: float) -> np.ndarray:
    norms = np.linalg.norm(updates, axis=-1, keepdims=True)
    return updates * np.minimum(1.0, C / np.maximum(norms, 1e-12))


if __name__ == "__main__":
    for e in (0.5, 1.0, 2.0, 5.0):
        s = noise_multiplier_for_epsilon(e, 100, 1e-5)
        print(f"eps={e:>4}: sigma={s:8.3f}  check eps={rdp_gaussian_epsilon(s, 100, 1e-5):.4f}")
