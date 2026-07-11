"""Generate publication-quality figures for the DM-baryon scaling paper."""

import numpy as np
import pandas as pd
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

OUTPUT = Path("output/figures")
OUTPUT.mkdir(parents=True, exist_ok=True)

A0 = 1.2e-10

# Load data
data = pd.read_csv("output/cross_survey_pi.csv")
sparc = data[data.survey == "SPARC"]
manga = data[data.survey == "MaNGA"]

hm = json.load(open("output/hierarchical_model_results.json"))
bm = json.load(open("output/baryonification_results.json"))

# ============================================================
# Fig 1: Universal function — SPARC + MaNGA
# ============================================================
fig, ax = plt.subplots(1, 1, figsize=(7, 5.5))

ax.scatter(sparc.Pi2, sparc.Pi1, s=1, c="C0", alpha=0.15, label=f"SPARC ({len(sparc)} pts)", rasterized=True)
ax.scatter(manga.Pi2, manga.Pi1, s=0.5, c="C1", alpha=0.08, label=f"MaNGA ({len(manga)} pts)", rasterized=True)

# Binned medians
n_bins = 35
for name, grp, color in [("SPARC", sparc, "C0"), ("MaNGA", manga, "C1")]:
    bins = np.logspace(np.log10(grp.Pi2.min() + 1e-10), np.log10(grp.Pi2.max()), n_bins + 1)
    bc, bm1, b16, b84 = [], [], [], []
    for i in range(n_bins):
        mask = (grp.Pi2 >= bins[i]) & (grp.Pi2 < bins[i + 1])
        pts = grp[mask]
        if len(pts) < 5:
            continue
        bc.append(np.sqrt(bins[i] * bins[i + 1]))
        bm1.append(pts.Pi1.median())
        q16, q84 = np.percentile(pts.Pi1, [16, 84])
        b16.append(q16); b84.append(q84)
    if bc:
        ax.errorbar(bc, bm1, yerr=[np.array(bm1) - np.array(b16), np.array(b84) - np.array(bm1)],
                     fmt="o", color=color, markersize=4, capsize=2, label=f"{name} binned")

# Hierarchical model fits
a_hier = hm["alpha"]["mean"]
x_fit = np.logspace(-3, 2, 100)
y_sparc = hm["A_SPARC"]["mean"] * x_fit ** a_hier
y_manga = hm["A_MaNGA"]["mean"] * x_fit ** a_hier
ax.plot(x_fit, y_sparc, "k-", lw=2, label=f"Hierarchical SPARC")
ax.plot(x_fit, y_manga, "k--", lw=1.5, label=f"Hierarchical MaNGA")

# SPARC-only power law (for reference)
ax.plot(x_fit, 0.746 * x_fit**(-0.298), "gray", lw=1, ls=":")

ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel(r"$\Pi_2 = g_{\rm bar} / a_0$", fontsize=13)
ax.set_ylabel(r"$\Pi_1 = V_{\rm DM} / V_{\rm bar}$", fontsize=13)
ax.set_title("Universal Dark Matter-Baryon Scaling Relation", fontsize=12)
ax.legend(fontsize=8, loc="upper right")
ax.set_xlim(5e-4, 200); ax.set_ylim(5e-4, 30)

# Annotation
ax.text(0.03, 0.03, f"$\\alpha = {a_hier:.3f} \\pm {hm['alpha']['std']:.3f}$ (shared)\n"
                    f"$A_{{\\rm SPARC}} = {hm['A_SPARC']['mean']:.3f}$\n"
                    f"$A_{{\\rm MaNGA}} = {hm['A_MaNGA']['mean']:.3f}$",
        transform=ax.transAxes, fontsize=9, va="bottom", ha="left",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.8))

plt.tight_layout()
fig.savefig(OUTPUT / "fig1_universal.pdf", bbox_inches="tight")
fig.savefig(OUTPUT / "fig1_universal.png", dpi=200, bbox_inches="tight")
print("Saved fig1_universal")

# ============================================================
# Fig 2: Baryonification model comparison
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5))
plt.subplots_adjust(wspace=0.35)

ax = axes[0]
# Combined SPARC+MaNGA scatter + bins
ax.scatter(manga.Pi2, manga.Pi1, s=0.3, c="C1", alpha=0.04, rasterized=True)
ax.scatter(sparc.Pi2, sparc.Pi1, s=0.8, c="C0", alpha=0.1, rasterized=True)

# Binned
for name, grp, color in [("SPARC", sparc, "C0"), ("MaNGA", manga, "C1")]:
    bins = np.logspace(np.log10(grp.Pi2.min() + 1e-10), np.log10(grp.Pi2.max()), n_bins + 1)
    bc, bm_vals = [], []
    for i in range(n_bins):
        mask = (grp.Pi2 >= bins[i]) & (grp.Pi2 < bins[i + 1])
        pts = grp[mask]
        if len(pts) < 5:
            continue
        bc.append(np.sqrt(bins[i] * bins[i + 1]))
        bm_vals.append(pts.Pi1.median())
    ax.scatter(bc, bm_vals, s=8, color=color, marker="o", label=f"{name} binned", zorder=3)

# Baryonification model
ax.plot(x_fit, bm["predicted_full_grid"]["A"] * x_fit ** bm["predicted_full_grid"]["alpha"],
        "C3-", lw=2.5, label=r"Baryonification: $\alpha_{\rm pred} = " + f"{bm['predicted_full_grid']['alpha']:.2f}$")
ax.plot(x_fit, bm["observed"]["A"] * x_fit ** bm["observed"]["alpha"],
        "k-", lw=2, label=r"Observed all: $\alpha_{\rm obs} = " + f"{bm['observed']['alpha']:.2f}$")

ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel(r"$\Pi_2 = g_{\rm bar} / a_0$", fontsize=12)
ax.set_ylabel(r"$\Pi_1 = V_{\rm DM} / V_{\rm bar}$", fontsize=12)
ax.set_title("(a) Model vs. Data", fontsize=11)
ax.legend(fontsize=8)
ax.set_xlim(5e-4, 200); ax.set_ylim(5e-4, 30)

# Panel (b): Residuals
ax = axes[1]
# Compute model prediction at each Pi2
logPi2_obs = np.log10(data.Pi2.values)
logPi1_obs = np.log10(data.Pi1.values)
logPi1_pred = np.log10(bm["predicted_full_grid"]["A"]) + bm["predicted_full_grid"]["alpha"] * logPi2_obs
residual = logPi1_obs - logPi1_pred

ax.hexbin(logPi2_obs, residual, gridsize=40, cmap="Blues", mincnt=1, bins="log")
ax.axhline(0, color="k", ls="--", lw=1)
ax.set_xlabel(r"$\log_{10}(\Pi_2)$", fontsize=12)
ax.set_ylabel(r"$\log_{10}(\Pi_1^{\rm obs} / \Pi_1^{\rm model})$", fontsize=12)
ax.set_title("(b) Model Residuals", fontsize=11)
ax.set_xlim(-3, 2.5); ax.set_ylim(-2, 2)

plt.tight_layout()
fig.savefig(OUTPUT / "fig2_baryonification.pdf", bbox_inches="tight")
fig.savefig(OUTPUT / "fig2_baryonification.png", dpi=200, bbox_inches="tight")
print("Saved fig2_baryonification")
