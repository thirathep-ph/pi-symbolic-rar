"""Generate SPARC-only baryonification figure (Fig 2)."""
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

data = pd.read_csv("output/cross_survey_pi.csv")
sparc = data[data.survey == "SPARC"].copy()

bm = json.load(open("output/baryonification_results.json"))
bs = json.load(open("output/bootstrap_powerlaw_results.json"))
n_bins = 35

# Use SPARC bootstrap results for the observed fit (not baryonification "observed")
sparc_A = bs["full_data"]["A"]
sparc_alpha = bs["full_data"]["alpha"]

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5))
plt.subplots_adjust(wspace=0.35)

ax = axes[0]
ax.scatter(sparc.Pi2, sparc.Pi1, s=0.8, c="C0", alpha=0.1, rasterized=True)

bins = np.logspace(np.log10(sparc.Pi2.min() + 1e-10), np.log10(sparc.Pi2.max()), n_bins + 1)
bc, bm_vals = [], []
for i in range(n_bins):
    mask = (sparc.Pi2 >= bins[i]) & (sparc.Pi2 < bins[i + 1])
    pts = sparc[mask]
    if len(pts) < 5:
        continue
    bc.append(np.sqrt(bins[i] * bins[i + 1]))
    bm_vals.append(pts.Pi1.median())
ax.scatter(bc, bm_vals, s=8, color="C0", marker="o", label="SPARC binned", zorder=3)

x_fit = np.logspace(-3, 2, 100)
ax.plot(x_fit, bm["predicted_full_grid"]["A"] * x_fit ** bm["predicted_full_grid"]["alpha"],
        "C3-", lw=2.5, label=rf"Baryonification: $\alpha_{{\rm pred}} = {bm['predicted_full_grid']['alpha']:.2f}$")
ax.plot(x_fit, sparc_A * x_fit ** sparc_alpha,
        "k-", lw=2, label=rf"SPARC: $\alpha = {sparc_alpha:.3f}$")

ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel(r"$\Pi_2 = g_{\rm bar} / a_0$", fontsize=12)
ax.set_ylabel(r"$\Pi_1 = V_{\rm DM} / V_{\rm bar}$", fontsize=12)
ax.set_title("(a) Model vs. Data", fontsize=11)
ax.legend(fontsize=8)
ax.set_xlim(5e-4, 200); ax.set_ylim(5e-4, 30)

ax = axes[1]
logPi2 = np.log10(sparc.Pi2.values)
logPi1 = np.log10(sparc.Pi1.values)
model_pred = bm["predicted_full_grid"]["A"] * sparc.Pi2.values ** bm["predicted_full_grid"]["alpha"]
residual = np.log10(sparc.Pi1.values) - np.log10(model_pred)

bins_res = np.logspace(np.log10(sparc.Pi2.min() + 1e-10), np.log10(sparc.Pi2.max()), n_bins + 1)
bc_r, bm_r, b16_r, b84_r = [], [], [], []
for i in range(n_bins):
    mask = (sparc.Pi2 >= bins_res[i]) & (sparc.Pi2 < bins_res[i + 1])
    r = residual[mask]
    if len(r) < 5:
        continue
    bc_r.append(np.sqrt(bins_res[i] * bins_res[i + 1]))
    bm_r.append(np.median(r))
    q16, q84 = np.percentile(r, [16, 84])
    b16_r.append(q16); b84_r.append(q84)

ax.scatter(sparc.Pi2, residual, s=0.5, c="C0", alpha=0.08, rasterized=True)
ax.errorbar(bc_r, bm_r, yerr=[np.array(bm_r) - np.array(b16_r), np.array(b84_r) - np.array(bm_r)],
            fmt="o", color="C3", markersize=4, capsize=2, label="Binned residual")
ax.axhline(0, color="gray", ls="--", lw=1)
ax.set_xscale("log")
ax.set_xlabel(r"$\Pi_2 = g_{\rm bar} / a_0$", fontsize=12)
ax.set_ylabel(r"$\Delta \log_{10} \Pi_1$", fontsize=12)
ax.set_title("(b) Residuals", fontsize=11)
ax.legend(fontsize=8)
ax.set_xlim(5e-4, 200)

plt.tight_layout()
fig.savefig(OUTPUT / "fig2_baryonification.png", dpi=200, bbox_inches="tight")
fig.savefig(OUTPUT / "fig2_baryonification.pdf", bbox_inches="tight")
print("Saved fig2_baryonification")
