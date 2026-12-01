import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = Path(__file__).resolve().parent.parent / "outputs"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 8.5, "axes.titleweight": "bold", "legend.frameon": False, "savefig.dpi": 300})
Z = np.load(OUT / "main.npz")
g = lambda v, c, k: Z[f"{v}__{c}__{k}"]
LAB = ["<5 ha", "5–50 ha", "50–200 ha", "200–500 ha", ">500 ha"]
COL = ["#0072B2", "#56B4E9", "#009E73", "#E69F00", "#D55E00"]
def mci(x, axis=0):
    x = np.asarray(x, float); n = x.shape[axis]
    return x.mean(axis), 1.96 * x.std(axis, ddof=1) / np.sqrt(n)

# ---------- Fig 4: epsilon sweep ----------
conds = ["baseline", "dp5", "dp2", "dp1", "dp0.5"]; xl = ["no DP", "5", "2", "1", "0.5"]; x = np.arange(5)
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw={"width_ratios": [1.35, 1]})
for k in range(5):
    m, h = zip(*[mci(100 * g("main", c, "part")[:, k]) for c in conds])
    ax[0].errorbar(x + (k - 2) * 0.05, m, yerr=h, color=COL[k], marker="o", ms=3.5, lw=1.2, capsize=2, label=LAB[k])
ax[0].set_xticks(x, xl); ax[0].set_xlabel("Privacy budget ε (smaller = stronger protection)"); ax[0].set_ylabel("Participation, rounds 81–100 (%)")
ax[0].set_title("a  Participation by farm size"); ax[0].legend(ncol=2, fontsize=7, loc="lower right"); ax[0].set_ylim(40, 102)
b = g("main", "baseline", "rmse"); br = g("main", "baseline", "revenue")
mu, hu = zip(*[mci(100 * b / g("main", c, "rmse")) for c in conds]); mr, hr = zip(*[mci(100 * g("main", c, "revenue") / br) for c in conds])
ax[1].errorbar(x, mu, yerr=hu, color="#444444", marker="s", ms=3.5, lw=1.2, capsize=2, label="Relative model utility")
ax[1].errorbar(x, mr, yerr=hr, color="#CC79A7", marker="D", ms=3.5, lw=1.2, capsize=2, label="Revenue index")
ax[1].axhline(100, color="#999999", lw=0.6, ls=":"); ax[1].set_xticks(x, xl); ax[1].set_xlabel("Privacy budget ε")
ax[1].set_ylabel("Index (baseline = 100)"); ax[1].set_title("b  Model utility and revenue"); ax[1].legend(fontsize=7, loc="upper left")
fig.tight_layout(); fig.savefig(OUT / "fig4_eps.pdf"); fig.savefig(OUT / "fig4_eps.png")

# ---------- Fig 5: allocation frontier ----------
ws = [0, 5, 10, 15, 20, 25, 30]
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.7))
for dp, col, lab in [(False, "#0072B2", "no differential privacy"), (True, "#D55E00", "differential privacy, ε = 1")]:
    names = [("dp1_pure" if dp else "pure") if w == 0 else (f"dp1_mod{w}" if dp else f"mod{w}") for w in ws]
    G = [mci(g("main", n, "token_gini")) for n in names]; P = [mci(100 * g("main", n, "part")[:, 0]) for n in names]
    ax[0].errorbar([a[0] for a in G], [a[0] for a in P], xerr=[a[1] for a in G], yerr=[a[1] for a in P], color=col, marker="o", ms=3.5, lw=1.2, capsize=1.5, label=lab)
    for w, a, p in zip(ws, G, P):
        if w in (0, 30): ax[0].annotate(f"ω = {w}%", (a[0], p[0]), textcoords="offset points", xytext={(True,30):(-4,10),(True,0):(6,4),(False,30):(-14,10),(False,0):(6,-10)}[(dp,w)], fontsize=6.5, color=col)
    base = g("main", "dp1" if dp else "baseline", "rmse") if False else g("main", "baseline", "rmse")
    U = [mci(100 * base / g("main", n, "rmse")) for n in names]
    ax[1].errorbar(ws, [u[0] for u in U], yerr=[u[1] for u in U], color=col, marker="o", ms=3.5, lw=1.2, capsize=2, label=lab)
bl = mci(100 * g("main", "baseline", "part")[:, 0])[0]
ax[0].axhline(bl, color="#999999", lw=0.6, ls=":"); ax[0].text(ax[0].get_xlim()[0] if False else 0.415, bl + 0.8, "smallholders, baseline", fontsize=6.5, color="#666666")
ax[0].set_xlabel("Token Gini, round 100 (lower = more equal)"); ax[0].set_ylabel("Smallholder participation (%)")
ax[0].set_title("a  Inequality vs smallholder participation"); ax[0].legend(fontsize=7, loc="lower left")
ax[1].axhline(100, color="#999999", lw=0.6, ls=":"); ax[1].set_xlabel("Diversity-weighted share ω of token pool (%)")
ax[1].set_ylabel("Relative model utility (baseline = 100)"); ax[1].set_title("b  Utility cost of redistribution"); ax[1].legend(fontsize=7)
fig.tight_layout(); fig.savefig(OUT / "fig5_frontier.pdf"); fig.savefig(OUT / "fig5_frontier.png")

# ---------- Fig 6: global sensitivity ----------
A = pd.read_csv(OUT / "gsa_A_indices.csv"); B = pd.read_csv(OUT / "gsa_B_indices.csv")
nice = {"g_alpha": "accuracy-weight gradient", "g_lam": "privacy-weight gradient", "alpha_base": "accuracy weight (level)",
        "lam_base": "privacy weight (level)", "log10_e0": "perceived privacy gain e0", "kappa": "compliance benefit κ",
        "psi": "perceived-noise penalty ψ", "g_mu": "cost gradient", "token_to_cash": "token value", "contribution_cost": "contribution cost",
        "div_slope": "diversity size gradient", "rarity": "rarity exponent", "shapley_q": "coalition size weighting"}
panels = [(A, "gap_change", "a  Smallholder–commercial gap, DP ε = 1"), (A, "overall_change", "b  Overall participation, DP ε = 1"),
          (B, "pure_vs_base_smallholder", "c  Smallholders: proportional vs baseline"),
          (B, "mod_vs_pure_smallholder", "d  Smallholders: diversity vs proportional")]
fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.2)); ax = axs.ravel()
for a, (D, out, title) in zip(ax, panels):
    d = D[D.output == out].sort_values("ST")
    y = np.arange(len(d))
    a.barh(y + 0.18, d.ST, 0.36, xerr=d.ST_conf, color="#0072B2", error_kw=dict(lw=0.6, capsize=1), label="total-order")
    a.barh(y - 0.18, d.S1.clip(lower=0), 0.36, xerr=d.S1_conf, color="#9ecae1", error_kw=dict(lw=0.6, capsize=1), label="first-order")
    a.set_yticks(y, [nice[n] for n in d.parameter], fontsize=7); a.set_title(title.replace("\n", " "), fontsize=7.5, loc="left"); a.set_xlim(0, 1.05)
    a.set_xlabel("Sobol index", fontsize=7)
ax[0].legend(fontsize=6.5, loc="lower right")
fig.tight_layout(h_pad=1.2, w_pad=1.0); fig.savefig(OUT / "fig6_sobol.pdf"); fig.savefig(OUT / "fig6_sobol.png")

# ---------- Fig S1: seed-level distributions ----------
cs = [("baseline", "Baseline"), ("dp1", "DP ε=1"), ("pure", "Contribution-\nproportional"), ("mod", "Diversity-\nweighted"), ("dp1_mod", "DP +\ndiversity")]
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5))
for a, (lab, f) in zip(ax, [("Smallholder participation (%)", lambda c: 100 * g("main", c, "part")[:, 0]),
                            ("Relative model utility", lambda c: 100 * g("main", "baseline", "rmse") / g("main", c, "rmse")),
                            ("Revenue index", lambda c: 100 * g("main", c, "revenue") / g("main", "baseline", "revenue"))]):
    a.violinplot([f(c) for c, _ in cs], showmedians=True); a.set_xticks(range(1, 6), [l for _, l in cs], fontsize=6); a.set_ylabel(lab)
fig.tight_layout(); fig.savefig(OUT / "figS1_seeds.pdf"); fig.savefig(OUT / "figS1_seeds.png")
print("figures written")
