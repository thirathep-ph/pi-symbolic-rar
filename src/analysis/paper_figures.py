"""
[LEGACY - superseded by generate_paper_figures.py + supplementary_figures.py]
Paper Figures Generator - exploratory 6-figure set, kept for history.
Canonical paper figures are now generate_paper_figures.py (Figs 1-2) &
supplementary_figures.py (S1-S3) + sim_rar_comparison.py (Fig 8).

Generates publication-quality figures for the SPARC RAR paper.

Figures:
  1. Universal Function (Pi1 vs Pi2) with binned data and best-fit curves
  2. MOND Comparison (data vs MOND deep-limit and interpolation)
  3. Per-galaxy universal function test (by cluster)
  4. RAR in dimensionless form (g_obs/g_bar vs g_bar/a0)

Usage:
    python src/analysis/paper_figures.py
"""

import json
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Global matplotlib style – publication quality
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 11,
    "axes.labelsize": 13,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linewidth": 0.5,
    "lines.linewidth": 1.4,
    "lines.markersize": 3,
})

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "sparc" / "MassModels_Lelli2016c.mrt"
UNIVERSAL_FITS_PATH = PROJECT_ROOT / "output" / "universal_function_fits.json"
PER_GALAXY_RAR_PATH = PROJECT_ROOT / "output" / "per_galaxy_rar.csv"
NOVELTY_PATH = PROJECT_ROOT / "output" / "per_galaxy_novelty_results.json"
OUTPUT_DIR = PROJECT_ROOT / "output" / "figures"

# Physical constants
A0 = 1.2e-10  # MOND acceleration scale (m/s^2)
ML_DISK = 0.47
ML_BUL = 1.04

# Cluster name mapping
CLUSTER_NAMES = {
    "cluster_0": "MOND-like",
    "cluster_1": "Transition",
    "cluster_2": "Newton-like",
}
CLUSTER_COLORS = {
    "cluster_0": "#E63946",
    "cluster_1": "#F4A261",
    "cluster_2": "#2A9D8F",
}


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------
def load_sparc_and_compute_pi():
    """Load SPARC data, compute Pi1 & Pi2, return DataFrame with ID, Pi1, Pi2."""
    sys.path.insert(0, str(PROJECT_ROOT))
    from src.data.load_sparc import parse_mass_models, compute_derived_quantities

    df = parse_mass_models(str(DATA_PATH))
    df = compute_derived_quantities(df, ml_disk=ML_DISK, ml_bul=ML_BUL)

    # Keep valid DM points
    mask = df["Vdm"].notna() & (df["Vdm"] > 0)
    dm = df[mask].copy()

    Vdm = dm["Vdm"].values
    Vb = dm["Vbar"].values
    g_bar = dm["g_bar"].values

    Pi1 = Vdm / (Vb + 1e-30)
    Pi2 = g_bar / A0

    valid = (
        np.isfinite(Pi1) & np.isfinite(Pi2)
        & (Pi1 > 0) & (Pi2 > 0)
        & (Pi1 < 50)
    )

    return pd.DataFrame({
        "ID": dm["ID"].values[valid],
        "Pi1": Pi1[valid],
        "Pi2": Pi2[valid],
        "g_obs": dm["g_obs"].values[valid],
        "g_bar": g_bar[valid],
        "Vdm": Vdm[valid],
        "Vbar": Vb[valid],
    })


def load_universal_fits():
    """Load universal function fit results."""
    with open(UNIVERSAL_FITS_PATH) as f:
        return json.load(f)


def load_per_galaxy_rar():
    """Load per-galaxy RAR results with cluster assignments."""
    return pd.read_csv(PER_GALAXY_RAR_PATH)


def load_novelty_results():
    """Load per-galaxy novelty/cluster results."""
    with open(NOVELTY_PATH) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Model functions for overlay
# ---------------------------------------------------------------------------
def mond_deep_limit(Pi2):
    """MOND deep-limit: Pi1 = Pi2^(-1/4)."""
    return Pi2 ** (-0.25)


def mond_newton_limit(Pi2):
    """MOND Newton-limit: Pi1 = 1."""
    return np.ones_like(Pi2)


def power_law_curve(Pi2, A, alpha):
    return A * Pi2 ** alpha


def mond_interp_curve(Pi2, A):
    return A * Pi2 ** (-0.25) * (1.0 + Pi2 ** 0.5) ** (-0.5)


def generalized_curve(Pi2, A, alpha, beta, gamma):
    return A * Pi2 ** (-alpha) * (1.0 + Pi2 ** beta) ** gamma


# ---------------------------------------------------------------------------
# Figure 1: Universal Function (Pi1 vs Pi2)
# ---------------------------------------------------------------------------
def make_figure1(data_df, fits):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))

    # Scatter – colored by galaxy (use a discrete colormap trick)
    # To avoid creating 175 legend entries, plot all points in grey with low alpha
    ax.scatter(
        data_df["Pi2"], data_df["Pi1"],
        c="grey", alpha=0.12, s=4, edgecolors="none", zorder=1,
        label="All data",
    )

    # Overlay binned mean ± std
    binned = fits["binned_data"]
    pi2_c = np.array(binned["Pi2_bin_center"])
    pi1_m = np.array(binned["Pi1_mean"])
    pi1_s = np.array(binned["Pi1_std"])

    ax.errorbar(
        pi2_c, pi1_m, yerr=pi1_s,
        fmt="ko", ms=3.5, capsize=2, capthick=0.8,
        ecolor="black", elinewidth=0.8, zorder=3,
        label="Binned mean ± std",
    )

    # Smooth curves for fits
    Pi2_smooth = np.logspace(np.log10(pi2_c.min() * 0.7),
                              np.log10(pi2_c.max() * 1.4), 300)

    # Power law
    pl = fits["fits"]["power_law"]["params"]
    ax.plot(Pi2_smooth, power_law_curve(Pi2_smooth, pl["A"], pl["alpha"]),
            "--", color="#457B9D", lw=1.6, zorder=4,
            label=f"Power law ($R^2$={fits['fits']['power_law']['r2']:.4f})")

    # MOND interpolation
    mi = fits["fits"]["mond_interpolation"]["params"]
    ax.plot(Pi2_smooth, mond_interp_curve(Pi2_smooth, mi["A"]),
            "-.", color="#E63946", lw=1.6, zorder=4,
            label=f"MOND interp ($R^2$={fits['fits']['mond_interpolation']['r2']:.4f})")

    # Generalized (best)
    gl = fits["fits"]["generalized"]["params"]
    ax.plot(Pi2_smooth, generalized_curve(Pi2_smooth, gl["A"], gl["alpha"],
                                            gl["beta"], gl["gamma"]),
            "-", color="#2A9D8F", lw=2.0, zorder=5,
            label=f"Generalized ($R^2$={fits['fits']['generalized']['r2']:.4f})")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\Pi_2 = g_{\rm bar} / a_0$")
    ax.set_ylabel(r"$\Pi_1 = V_{\rm DM} / V_{\rm bar}$")
    ax.set_title("Universal Function: $\\Pi_1$ vs $\\Pi_2$")
    ax.legend(loc="upper right", framealpha=0.9)
    ax.set_xlim(5e-3, 30)
    ax.set_ylim(0.05, 15)

    fig.savefig(OUTPUT_DIR / "fig1_universal_function.png")
    plt.close(fig)
    print("  Saved fig1_universal_function.png")


# ---------------------------------------------------------------------------
# Figure 2: MOND Comparison
# ---------------------------------------------------------------------------
def make_figure2(data_df, fits):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))

    # Scatter all data
    ax.scatter(
        data_df["Pi2"], data_df["Pi1"],
        c="grey", alpha=0.10, s=4, edgecolors="none", zorder=1,
        label="All data",
    )

    # Binned mean ± std
    binned = fits["binned_data"]
    pi2_c = np.array(binned["Pi2_bin_center"])
    pi1_m = np.array(binned["Pi1_mean"])
    pi1_s = np.array(binned["Pi1_std"])

    ax.errorbar(
        pi2_c, pi1_m, yerr=pi1_s,
        fmt="ko", ms=3.5, capsize=2, capthick=0.8,
        ecolor="black", elinewidth=0.8, zorder=3,
        label="Binned mean ± std",
    )

    Pi2_smooth = np.logspace(np.log10(pi2_c.min() * 0.5),
                              np.log10(pi2_c.max() * 1.5), 300)

    # MOND deep-limit
    ax.plot(Pi2_smooth, mond_deep_limit(Pi2_smooth),
            "--", color="#E63946", lw=1.8, zorder=4,
            label="MOND deep-limit ($\\Pi_1 = \\Pi_2^{-1/4}$)")

    # MOND Newton-limit
    ax.plot(Pi2_smooth, mond_newton_limit(Pi2_smooth),
            ":", color="#457B9D", lw=1.8, zorder=4,
            label="MOND Newton-limit ($\\Pi_1 = 1$)")

    # MOND interpolation (best-fit)
    mi = fits["fits"]["mond_interpolation"]["params"]
    ax.plot(Pi2_smooth, mond_interp_curve(Pi2_smooth, mi["A"]),
            "-.", color="#F4A261", lw=1.8, zorder=4,
            label=f"MOND interpolation (A={mi['A']:.3f})")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\Pi_2 = g_{\rm bar} / a_0$")
    ax.set_ylabel(r"$\Pi_1 = V_{\rm DM} / V_{\rm bar}$")
    ax.set_title("MOND Comparison")
    ax.legend(loc="upper right", framealpha=0.9)
    ax.set_xlim(5e-3, 30)
    ax.set_ylim(0.05, 15)

    fig.savefig(OUTPUT_DIR / "fig2_mond_comparison.png")
    plt.close(fig)
    print("  Saved fig2_mond_comparison.png")


# ---------------------------------------------------------------------------
# Figure 3: Per-galaxy universal function test (by cluster)
# ---------------------------------------------------------------------------
def make_figure3(data_df, per_galaxy_df):
    """
    For each cluster (MOND-like, Transition, Newton-like),
    plot Pi1 vs Pi2 for its galaxies, overlaying the universal curve.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), sharey=True)

    # Merge cluster info into data_df
    # per_galaxy_df has 'ID' and 'cluster' columns
    cluster_map = dict(zip(per_galaxy_df["ID"], per_galaxy_df["cluster"]))
    data_df = data_df.copy()
    data_df["cluster"] = data_df["ID"].map(cluster_map)

    # Load fits for universal curve overlay
    fits = load_universal_fits()
    gl = fits["fits"]["generalized"]["params"]
    Pi2_smooth = np.logspace(-2.5, 1.5, 300)

    for idx, (cluster_key, cluster_name) in enumerate(CLUSTER_NAMES.items()):
        ax = axes[idx]
        color = CLUSTER_COLORS[cluster_key]

        cluster_data = data_df[data_df["cluster"] == cluster_key]
        if len(cluster_data) == 0:
            # Try parsing the cluster field from per_galaxy_rar differently
            continue

        ax.scatter(
            cluster_data["Pi2"], cluster_data["Pi1"],
            c=color, alpha=0.15, s=5, edgecolors="none", zorder=1,
        )

        # Bin this cluster's data
        if len(cluster_data) > 10:
            pi2_vals = cluster_data["Pi2"].values
            pi1_vals = cluster_data["Pi1"].values
            lo = max(pi2_vals.min(), 1e-4)
            hi = pi2_vals.max()
            edges = np.logspace(np.log10(lo), np.log10(hi), 16)
            centres, means, stds = [], [], []
            for i in range(len(edges) - 1):
                m = (pi2_vals >= edges[i]) & (pi2_vals < edges[i + 1])
                if m.sum() < 3:
                    continue
                centres.append(np.sqrt(edges[i] * edges[i + 1]))
                means.append(np.mean(pi1_vals[m]))
                stds.append(np.std(pi1_vals[m]))
            centres = np.array(centres)
            means = np.array(means)
            stds = np.array(stds)
            ax.errorbar(
                centres, means, yerr=stds,
                fmt="o", color=color, ms=4, capsize=2, capthick=0.8,
                ecolor=color, elinewidth=0.8, zorder=3,
                label=f"{cluster_name} binned",
            )

        # Overlay universal generalized fit
        ax.plot(Pi2_smooth, generalized_curve(Pi2_smooth, gl["A"], gl["alpha"],
                                                gl["beta"], gl["gamma"]),
                "-k", lw=1.8, zorder=4, label="Universal fit")

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(r"$\Pi_2 = g_{\rm bar} / a_0$")
        if idx == 0:
            ax.set_ylabel(r"$\Pi_1 = V_{\rm DM} / V_{\rm bar}$")
        ax.set_title(f"{cluster_name} (N={len(cluster_data)})")
        ax.legend(loc="upper right", framealpha=0.9)
        ax.set_xlim(5e-3, 30)
        ax.set_ylim(0.05, 15)

    fig.suptitle("Per-galaxy Universal Function Test", fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "fig3_per_galaxy.png")
    plt.close(fig)
    print("  Saved fig3_per_galaxy.png")


# ---------------------------------------------------------------------------
# Figure 4: RAR in dimensionless form (g_obs/g_bar vs g_bar/a0)
# ---------------------------------------------------------------------------
def make_figure4(data_df, fits):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))

    # Compute g_obs/g_bar and g_bar/a0
    g_obs = data_df["g_obs"].values
    g_bar = data_df["g_bar"].values
    ratio = g_obs / g_bar
    x_dimless = g_bar / A0

    valid = np.isfinite(ratio) & np.isfinite(x_dimless) & (ratio > 0) & (x_dimless > 0) & (ratio < 20)
    ratio = ratio[valid]
    x_dimless = x_dimless[valid]

    # Scatter
    ax.scatter(
        x_dimless, ratio,
        c="grey", alpha=0.10, s=4, edgecolors="none", zorder=1,
        label="All data",
    )

    # Bin by x
    lo = max(x_dimless.min(), 1e-4)
    hi = x_dimless.max()
    edges = np.logspace(np.log10(lo), np.log10(hi), 35)
    centres, means, stds = [], [], []
    for i in range(len(edges) - 1):
        m = (x_dimless >= edges[i]) & (x_dimless < edges[i + 1])
        if m.sum() < 3:
            continue
        centres.append(np.sqrt(edges[i] * edges[i + 1]))
        means.append(np.mean(ratio[m]))
        stds.append(np.std(ratio[m]))
    centres = np.array(centres)
    means = np.array(means)
    stds = np.array(stds)

    ax.errorbar(
        centres, means, yerr=stds,
        fmt="ko", ms=3.5, capsize=2, capthick=0.8,
        ecolor="black", elinewidth=0.8, zorder=3,
        label="Binned mean ± std",
    )

    # MOND prediction: g_obs/g_bar = 1 + sqrt(a0/g_bar) in deep limit
    # More precisely: g_obs = g_bar + sqrt(a0 * g_bar)  =>  g_obs/g_bar = 1 + sqrt(a0/g_bar)
    # In dimensionless form: g_obs/g_bar = 1 + 1/sqrt(g_bar/a0) = 1 + 1/sqrt(x)
    x_smooth = np.logspace(np.log10(centres.min() * 0.7),
                           np.log10(centres.max() * 1.4), 300)
    mond_pred = 1.0 + 1.0 / np.sqrt(x_smooth)
    ax.plot(x_smooth, mond_pred, "--", color="#E63946", lw=1.8, zorder=4,
            label="MOND prediction")

    # Power-law fit to binned data: ratio = 1 + C * x^beta
    # Fit in log-space for the excess: (ratio - 1) vs x
    from scipy.optimize import curve_fit

    def power_law_rar(x, C, beta):
        return 1.0 + C * x ** beta

    try:
        popt, _ = curve_fit(power_law_rar, centres, means,
                            p0=[1.0, -0.5],
                            bounds=([0, -2], [10, 2]),
                            maxfev=20000)
        ax.plot(x_smooth, power_law_rar(x_smooth, *popt),
                "-.", color="#457B9D", lw=1.6, zorder=4,
                label=f"Power law fit ($C$={popt[0]:.3f}, $\\beta$={popt[1]:.3f})")
    except Exception as e:
        print(f"  Power-law fit failed: {e}")

    # Newton limit line
    ax.axhline(1.0, color="k", ls=":", lw=1.0, alpha=0.5, label="Newton limit ($g_{\\rm obs}/g_{\\rm bar}=1$)")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$g_{\rm bar} / a_0$")
    ax.set_ylabel(r"$g_{\rm obs} / g_{\rm bar}$")
    ax.set_title("Radial Acceleration Relation (Dimensionless)")
    ax.legend(loc="upper right", framealpha=0.9)
    ax.set_xlim(5e-3, 30)
    ax.set_ylim(0.8, 20)

    fig.savefig(OUTPUT_DIR / "fig4_rar_dimensionless.png")
    plt.close(fig)
    print("  Saved fig4_rar_dimensionless.png")


# ---------------------------------------------------------------------------
# Figure 5: DM Profile Distribution (bar chart)
# ---------------------------------------------------------------------------
def make_figure5():
    fig, ax = plt.subplots(figsize=(5, 4))

    profiles = ["Burkert", "SIDM", "Einasto", "NFW"]
    percentages = [58.7, 15.6, 13.2, 12.6]
    colors = ["#2A9D8F", "#457B9D", "#F4A261", "#E63946"]

    bars = ax.bar(profiles, percentages, color=colors, edgecolor="black", linewidth=0.8, width=0.6)
    ax.set_ylabel("Percentage of galaxies")
    ax.set_title("Best-Fit DM Halo Profiles")

    for bar, pct in zip(bars, percentages):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f"{pct:.1f}%", ha="center", va="bottom", fontsize=10)

    ax.set_ylim(0, 72)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "fig5_dm_profiles.png")
    plt.close(fig)
    print("  Saved fig5_dm_profiles.png")


# ---------------------------------------------------------------------------
# Figure 6: Per-Galaxy RAR Exponent Distribution
# ---------------------------------------------------------------------------
def make_figure6(per_galaxy_df):
    fig, ax = plt.subplots(figsize=(6, 4))

    exponents = per_galaxy_df["exponent"].dropna().values
    ax.hist(exponents, bins=30, color="#457B9D", edgecolor="black",
            linewidth=0.5, alpha=0.7, density=True)
    ax.axvline(exponents.mean(), color="#E63946", ls="--", lw=1.5,
               label=f"Mean = {exponents.mean():.3f}")
    ax.axvline(exponents.mean() + exponents.std(), color="#E63946", ls=":", lw=1.0)
    ax.axvline(exponents.mean() - exponents.std(), color="#E63946", ls=":", lw=1.0,
               label=f"$\\pm 1\\sigma$ = {exponents.std():.3f}")

    ax.set_xlabel("RAR exponent $\\alpha$")
    ax.set_ylabel("Probability density")
    ax.set_title("Per-Galaxy RAR Exponent Distribution")
    ax.legend(framealpha=0.9)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "fig6_per_galaxy_exponents.png")
    plt.close(fig)
    print("  Saved fig6_per_galaxy_exponents.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("=" * 60)
    print("Paper Figures Generator")
    print("=" * 60)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load data
    print("\n[1/5] Loading SPARC data and computing Pi groups...")
    data_df = load_sparc_and_compute_pi()
    print(f"  Total data points: {len(data_df)}")

    print("\n[2/5] Loading universal function fits...")
    fits = load_universal_fits()

    print("\n[3/5] Loading per-galaxy RAR results...")
    per_galaxy_df = load_per_galaxy_rar()
    print(f"  Galaxies: {len(per_galaxy_df)}")

    # Check cluster column
    if "cluster" not in per_galaxy_df.columns:
        print("  WARNING: 'cluster' column not found in per_galaxy_rar.csv")
        print(f"  Available columns: {list(per_galaxy_df.columns)}")
        novelty = load_novelty_results()
        def assign_cluster(row):
            exp = row["exponent"]
            if exp < 0.6:
                return "cluster_0"
            elif exp < 1.2:
                return "cluster_1"
            else:
                return "cluster_2"
        per_galaxy_df["cluster"] = per_galaxy_df.apply(assign_cluster, axis=1)
        print(f"  Assigned clusters: {per_galaxy_df['cluster'].value_counts().to_dict()}")

    # Generate figures
    print("\n[4/5] Generating figures...")
    print("  Figure 1: Universal Function...")
    make_figure1(data_df, fits)

    print("  Figure 2: MOND Comparison...")
    make_figure2(data_df, fits)

    print("  Figure 3: Per-galaxy test...")
    make_figure3(data_df, per_galaxy_df)

    print("  Figure 4: RAR dimensionless...")
    make_figure4(data_df, fits)

    print("  Figure 5: DM profiles...")
    make_figure5()

    print("  Figure 6: Per-galaxy exponents...")
    make_figure6(per_galaxy_df)

    print("\n[5/5] Done! All figures saved to:", OUTPUT_DIR)
    print("=" * 60)


if __name__ == "__main__":
    main()
