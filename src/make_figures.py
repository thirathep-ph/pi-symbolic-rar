"""Three figures, all drawn from results/*.json only.

fig1_pi_space.png    : Pi1 vs Pi2 with the global fit and the three tertile fits
fig2_error_budget.png: each systematic's Delta alpha next to the statistical sigma
fig3_cut_sweep.png   : alpha as a function of the V_obs > k V_bar threshold
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.fit import load_pi

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"


def fig_pi_space() -> None:
    fit = json.loads((RESULTS / "fit.json").read_text(encoding="utf-8"))
    sysd = json.loads((RESULTS / "systematics.json").read_text(encoding="utf-8"))
    df = load_pi()

    fig, (ax, axr) = plt.subplots(1, 2, figsize=(9.0, 3.8), gridspec_kw={"width_ratios": [1.25, 1]})

    ax.scatter(df["Pi2"], df["Pi1"], s=4, alpha=0.25, color="0.45", linewidths=0, label="SPARC rings")

    x = np.logspace(np.log10(df["Pi2"].min()), np.log10(df["Pi2"].max()), 200)
    A = fit["unbinned"]["A"]
    alpha = fit["unbinned"]["alpha"]
    ax.plot(x, A * x ** alpha, "k-", lw=1.8,
            label=rf"global: $\alpha={alpha:.3f}$")

    colors = ["#2b6cb0", "#2f855a", "#c05621"]
    for row, c in zip(sysd["tertile_slopes"]["rows"], colors):
        xs = np.logspace(np.log10(row["pi2_min"]), np.log10(row["pi2_max"]), 50)
        ax.plot(xs, row["A"] * xs ** row["alpha"], color=c, lw=2.0, ls="--",
                label=rf"tertile {row['tertile']}: $\alpha={row['alpha']:.3f}$, $R^2={row['r2']:.2f}$")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\Pi_2 = g_{\rm bar}/a_0$")
    ax.set_ylabel(r"$\Pi_1 = V_{\rm DM}/V_{\rm bar}$")
    ax.legend(fontsize=7, loc="lower left", frameon=False)
    ax.set_title(f"n = {fit['unbinned']['n_points']} rings, "
                 f"{fit['unbinned']['n_galaxies']} galaxies", fontsize=9)

    resid = np.log10(df["Pi1"].values) - np.log10(A * df["Pi2"].values ** alpha)
    axr.scatter(df["Pi2"], resid, s=4, alpha=0.25, color="0.45", linewidths=0)
    axr.axhline(0, color="k", lw=1.2)
    axr.set_xscale("log")
    axr.set_xlabel(r"$\Pi_2$")
    axr.set_ylabel(r"$\log_{10}\Pi_1 - \log_{10}(A\Pi_2^\alpha)$")
    axr.set_title(f"residual scatter = {fit['unbinned']['residual_std_dex']:.2f} dex", fontsize=9)

    fig.tight_layout()
    fig.savefig(FIGURES / "fig1_pi_space.png", dpi=200)
    plt.close(fig)


def fig_error_budget() -> None:
    sysd = json.loads((RESULTS / "systematics.json").read_text(encoding="utf-8"))
    budget = sysd["error_budget"]
    sigma = budget["alpha_statistical_sigma"]

    sources = list(reversed(budget["sources"]))
    labels = [s["source"] for s in sources] + ["statistical (galaxy bootstrap)"]
    values = [s["delta_alpha"] for s in sources] + [sigma]
    colors = ["#c05621"] * len(sources) + ["#2b6cb0"]

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.barh(labels, values, color=colors, height=0.6)
    for y, v in enumerate(values):
        ax.text(v * 1.03, y, f"{v:.3f}  ({v / sigma:.1f}x)", va="center", fontsize=8)
    ax.axvline(sigma, color="#2b6cb0", ls=":", lw=1.2)
    ax.set_xlabel(r"shift in $\alpha$")
    ax.set_xlim(0, max(values) * 1.35)
    ax.set_title(r"Error budget for $\alpha$ in $\Pi_1 = A\Pi_2^{\alpha}$", fontsize=10)
    ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig2_error_budget.png", dpi=200)
    plt.close(fig)


def fig_cut_sweep() -> None:
    """alpha as a function of the V_obs > k V_bar threshold: the largest systematic."""
    sysd = json.loads((RESULTS / "systematics.json").read_text(encoding="utf-8"))
    cut = sysd["selection_cut"]
    sigma = sysd["error_budget"]["alpha_statistical_sigma"]

    k = [r["cut"] for r in cut["rows"]]
    a = [r["alpha"] for r in cut["rows"]]
    n = [r["n_points"] for r in cut["rows"]]
    base = a[0]

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.axhspan(base - sigma, base + sigma, color="#2b6cb0", alpha=0.18,
               label=rf"$\pm1\sigma$ statistical ($\pm{sigma:.3f}$)")
    ax.plot(k, a, "o-", color="#c05621", lw=1.8, ms=5, label=r"$\alpha$ vs threshold")
    for x, y, m in zip(k, a, n):
        ax.annotate(f"{y:.3f}\nn={m}", (x, y), textcoords="offset points",
                    xytext=(0, 9), ha="center", fontsize=7)
    ax.axhline(base, color="0.3", ls=":", lw=1.0)
    ax.set_xlabel(r"selection threshold $k$ in $V_{\rm obs} > k\,V_{\rm bar}$")
    ax.set_ylabel(r"$\alpha$")
    ax.set_title(r"Selection cut moves $\alpha$ by "
                 rf"${cut['alpha_range']:.3f}$ ({cut['alpha_range'] / sigma:.1f}$\times$ stat)",
                 fontsize=10)
    ax.legend(fontsize=7, loc="upper right", frameon=False)
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig3_cut_sweep.png", dpi=200)
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(exist_ok=True)
    fig_pi_space()
    fig_error_budget()
    fig_cut_sweep()
    for name in ("fig1_pi_space.png", "fig2_error_budget.png", "fig3_cut_sweep.png"):
        print(f"wrote {FIGURES / name}")


if __name__ == "__main__":
    main()
