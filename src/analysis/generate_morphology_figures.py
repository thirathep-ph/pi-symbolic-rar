"""
Generate figures for morphology-enhanced SPARC analysis.

Fig 1: Pi1-Pi2 colored by morphology (early/intermediate/late)
Fig 3: Per-galaxy residuals vs T-type, Vflat, Q-flag
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy import stats

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.load_sparc import load_sparc_with_metadata

OUTPUT_DIR = PROJECT_ROOT / "output" / "figures"
A0 = 1.2e-10
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def fig1_morphology_scatter():
    """Pi1-Pi2 colored by morphology class with global fit."""
    df = load_sparc_with_metadata(
        str(PROJECT_ROOT / "data" / "sparc" / "MassModels_Lelli2016c.mrt"),
        str(PROJECT_ROOT / "data" / "sparc" / "SPARC_Lelli2016c.mrt"),
    )
    valid = (df["Pi1"] > 0) & (df["Pi2"] > 0) & np.isfinite(df["Pi1"]) & np.isfinite(df["Pi2"])
    df = df[valid].copy()

    A_global, alpha_global = 0.746, -0.298

    # Binned data
    log_bins = np.linspace(np.log10(df["Pi2"].min()), np.log10(df["Pi2"].max()), 35)
    df["bin"] = np.digitize(np.log10(df["Pi2"]), log_bins)
    binned = df.groupby("bin").agg(
        Pi2_med=("Pi2", "median"), Pi1_med=("Pi1", "median"),
        Pi2_std=("Pi2", "std"), Pi1_std=("Pi1", "std"), n=("Pi1", "count")
    ).query("n >= 3")

    colors = {"early": "#1f77b4", "intermediate": "#2ca02c", "late": "#ff7f0e"}
    labels = {"early": "Early-type (T$\\leq$2)", "intermediate": "Intermediate (3$\\leq$T$\\leq$6)", "late": "Late-type (T$\\geq$7)"}

    fig, ax = plt.subplots(figsize=(8, 6))

    for cls in ["early", "intermediate", "late"]:
        subset = df[df["class"] == cls]
        ax.scatter(subset["Pi2"], subset["Pi1"], s=3, alpha=0.4,
                   color=colors[cls], label=labels[cls], rasterized=True)

    ax.errorbar(binned["Pi2_med"], binned["Pi1_med"],
                xerr=binned["Pi2_std"], yerr=binned["Pi1_std"],
                fmt="o", color="k", markersize=4, capsize=2, label="Binned median")

    x_fit = np.logspace(np.log10(df["Pi2"].min()), np.log10(df["Pi2"].max()), 100)
    y_fit = A_global * x_fit ** alpha_global
    ax.plot(x_fit, y_fit, "k--", linewidth=1.5,
            label=rf"$\Pi_1 = {A_global:.3f}\,\Pi_2^{{{alpha_global:.3f}}}$")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\Pi_2 = g_{\mathrm{bar}} / a_0$", fontsize=14)
    ax.set_ylabel(r"$\Pi_1 = V_{\mathrm{DM}} / V_{\mathrm{bar}}$", fontsize=14)
    ax.legend(fontsize=10, markerscale=3)
    ax.set_xlim(3e-4, 3e1)
    ax.set_ylim(5e-2, 2e1)
    ax.tick_params(labelsize=11)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "fig1_universal.png", dpi=200, bbox_inches="tight")
    fig.savefig(OUTPUT_DIR / "fig1_universal.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {OUTPUT_DIR / 'fig1_universal.png'}")


def fig3_residual_panels():
    """Three-panel residuals figure: Delta(log Pi1) vs T, Vflat, Q."""
    df = load_sparc_with_metadata(
        str(PROJECT_ROOT / "data" / "sparc" / "MassModels_Lelli2016c.mrt"),
        str(PROJECT_ROOT / "data" / "sparc" / "SPARC_Lelli2016c.mrt"),
    )
    valid = (df["Pi1"] > 0) & (df["Pi2"] > 0) & np.isfinite(df["Pi1"]) & np.isfinite(df["Pi2"])
    df = df[valid].copy()

    A_global, alpha_global = 0.746, -0.298
    df["residual"] = np.log(df["Pi1"]) - np.log(A_global) - alpha_global * np.log(df["Pi2"])

    gal = df.groupby("ID").agg(
        residual_mean=("residual", "mean"),
        T=("T", "first"), Q=("Q", "first"),
        Vflat=("Vflat", "first"),
    ).dropna().reset_index()

    panels = [
        ("T", "Hubble type $T$", (-2, 12)),
        ("Vflat", r"$V_{\mathrm{flat}}$ (km/s)", (0, 400)),
        ("Q", "Quality flag $Q$", (0.5, 3.5)),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

    for ax, (prop, xlabel, xlim) in zip(axes, panels):
        ax.scatter(gal[prop], gal["residual_mean"], s=20, alpha=0.5, color="grey", edgecolors="k", linewidths=0.3)
        r, p = stats.pearsonr(gal[prop], gal["residual_mean"])
        slope, intercept, r_val, p_val, std_err = stats.linregress(gal[prop], gal["residual_mean"])
        x_line = np.linspace(xlim[0], xlim[1], 100)
        ax.plot(x_line, slope * x_line + intercept, "r-", linewidth=1)
        ax.axhline(0, color="grey", linestyle="--", linewidth=0.5)
        ax.set_xlabel(xlabel, fontsize=12)
        ax.set_ylabel(r"$\Delta \ln \Pi_1$", fontsize=12) if ax == axes[0] else None
        ax.set_xlim(xlim)
        sig = "p < 0.001" if p < 0.001 else f"p = {p:.4f}"
        ax.text(0.95, 0.95, f"$r = {r:.3f}$, {sig}", transform=ax.transAxes,
                ha="right", va="top", fontsize=10, bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))
        ax.tick_params(labelsize=10)

    axes[0].set_ylabel(r"$\Delta \ln \Pi_1$", fontsize=12)
    axes[1].set_ylabel("")
    axes[2].set_ylabel("")

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "fig3_residuals.png", dpi=200, bbox_inches="tight")
    fig.savefig(OUTPUT_DIR / "fig3_residuals.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {OUTPUT_DIR / 'fig3_residuals.png'}")


if __name__ == "__main__":
    print("=" * 60)
    print("Generating morphology figures for SPARC paper")
    print("=" * 60)
    fig1_morphology_scatter()
    fig3_residual_panels()
    print("Done.")
