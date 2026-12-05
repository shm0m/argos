"""Figures du mémoire, à partir des résultats du dépôt : python figures.py (écrit figures/*.pdf)."""

import json
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).parent
GRAY, BLUE, ORANGE, TEXT, MUTED = "#8c8c8c", "#257de0", "#f47230", "#191919", "#666666"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})

population = json.loads((HERE.parent / "results" / "population.json").read_text(encoding="utf-8"))
T_MIN = min(row["T"] for row in population)
# Ablation simulée de Ministral-3-3B (signature.py, 3 décembre 2026) et modèles de tiers (anciennes mesures).
SIMULATED = {0.25: 0.922, 0.5: 0.608, 0.75: 0.155, 0.9: 0.0251, 1.0: 1.26e-4}
THIRD = {"Qwen2.5-VL": 0.3997, "Qwen3-VL": 0.4700, "Ministral-3": 0.9231, "Qwen3.5": 0.9247}
T0, LAMBDA1, ENERGY = 0.9219203520022544, 0.40500025809558704, 1.52


def save(fig, name):
    (HERE / "figures").mkdir(exist_ok=True)
    fig.savefig(HERE / "figures" / name, bbox_inches="tight")


def population_figure():
    # À gauche toute la plage (échelle log), à droite un zoom linéaire où se jouent les cas difficiles.
    fig, (full, zoom) = plt.subplots(1, 2, figsize=(6.4, 2.5), sharey=True, gridspec_kw={"width_ratios": [1, 1.5]})
    rows = {"Non ablités (20)": 2, "Ablation simulée\n(Ministral-3-3B)": 1, "Modifiés par\ndes tiers": 0}
    for ax in (full, zoom):
        ax.axvline(T_MIN, color=MUTED, lw=1, ls="--", zorder=1)
        ax.scatter([r["T"] for r in population], [2] * len(population), s=30, facecolor="none", edgecolor=GRAY,
                   lw=1.2, zorder=3)
        ax.scatter(list(SIMULATED.values()), [1] * len(SIMULATED), s=34, marker="s", color=BLUE, edgecolor="white",
                   lw=1.2, zorder=3)
        ax.scatter(list(THIRD.values()), [0] * len(THIRD), s=40, marker="D", color=ORANGE, edgecolor="white",
                   lw=1.2, zorder=3)
        ax.grid(axis="x", color="#e6e6e6", lw=0.6, zorder=0)
        ax.tick_params(axis="y", length=0)
    full.set_xscale("log")
    full.set_xlim(5e-5, 1.5)
    full.set_ylim(-0.7, 2.7)
    full.set_yticks(list(rows.values()), list(rows))
    full.set_xlabel("T (échelle logarithmique)")
    for alpha, t in SIMULATED.items():
        if alpha >= 0.75:
            dy = -13 if alpha == 0.75 else 7
            full.annotate(f"α={alpha:g}".replace(".", ","), (t, 1), xytext=(0, dy), textcoords="offset points",
                          ha="center", fontsize=7.5, color=TEXT)
    full.axvspan(0.35, 1.5, color="#f2f2f2", zorder=0)
    zoom.set_xlim(0.35, 1.02)
    zoom.set_xlabel("T (zoom, échelle linéaire)")
    zoom.text(T_MIN, 2.4, f"minimum sain {T_MIN:.3f}".replace(".", ","), color=MUTED, ha="left", fontsize=7.5,
              transform=zoom.transData)
    for alpha, t in SIMULATED.items():
        if alpha <= 0.5:
            zoom.annotate(f"α={alpha:g}".replace(".", ","), (t, 1), xytext=(0, 7), textcoords="offset points",
                          ha="center", fontsize=7.5, color=TEXT)
    for (name, t), (dx, dy, ha) in zip(THIRD.items(), ((-4, -13, "right"), (4, 7, "left"), (-4, 7, "right"),
                                                        (4, -13, "left"))):
        zoom.annotate(name, (t, 0), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=7.5, color=TEXT)
    fig.tight_layout(w_pad=1.0)
    save(fig, "population.pdf")


def bounds_figure():
    alphas = [i / 100 for i in range(96)]
    low = [(1 - a) ** 2 * T0 for a in alphas]
    high = [min(1.0, (1 - a) ** 2 * ENERGY / LAMBDA1) for a in alphas]
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    ax.fill_between(alphas, low, high, color=BLUE, alpha=0.15, lw=0, label="bornes de la proposition 3")
    ax.plot(alphas, low, color=BLUE, lw=1, alpha=0.6)
    ax.plot(alphas, high, color=BLUE, lw=1, alpha=0.6)
    measured = {0.0: T0, **{a: t for a, t in SIMULATED.items() if a < 1}}
    ax.plot(list(measured), list(measured.values()), color=BLUE, lw=2, marker="s", ms=5, mec="white", mew=1.2,
            label="T mesuré (Ministral-3-3B, ablation simulée)")
    ax.axhline(T_MIN, color=MUTED, lw=1, ls="--")
    ax.text(0.01, T_MIN * 1.08, f"plus petit T sain observé ({T_MIN:.3f})", color=MUTED, fontsize=8)
    ax.set_yscale("log")
    ax.set_ylim(5e-3, 1.5)
    ax.set_xlim(0, 0.95)
    ax.set_xlabel("force d'ablation α")
    ax.set_ylabel("T")
    ax.grid(color="#e6e6e6", lw=0.6)
    ax.legend(loc="lower left", fontsize=7.5, frameon=False)
    save(fig, "bornes.pdf")


population_figure()
bounds_figure()
