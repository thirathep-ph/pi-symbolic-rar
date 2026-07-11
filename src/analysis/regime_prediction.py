"""
Regime Prediction Test: Buckingham Pi Prediction
=================================================
Predicts that per-galaxy RAR exponent varies because each galaxy
samples a different range of Π₂ = g_bar/a₀ on the same universal curve.

Prediction:
  Low Π₂  (g_bar << a₀) → exponent → 0.5  (deep-MOND regime)
  High Π₂ (g_bar >> a₀) → exponent → 1.0  (Newtonian regime)
"""

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.load_sparc import parse_mass_models, compute_derived_quantities

A0 = 1.2e-10


def main():
    data_path = PROJECT_ROOT / "data" / "sparc" / "MassModels_Lelli2016c.mrt"

    print("=" * 70)
    print("Regime Prediction Test")
    print("=" * 70)

    df = parse_mass_models(str(data_path))
    df_ml = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)

    mask = df_ml["Vdm"].notna() & (df_ml["Vdm"] > 0)
    dm = df_ml[mask].copy()

    print(f"\nData points with valid V_DM: {len(dm)}")
    print(f"Galaxies: {dm['ID'].nunique()}")

    # Per-galaxy analysis
    galaxies = dm.groupby("ID")
    results = []

    for name, group in galaxies:
        x = np.log10(group["g_bar"].values)
        y = np.log10(group["g_obs"].values)
        pi2 = group["g_bar"].values / A0

        if len(x) < 10:
            continue

        # RAR exponent fit
        A = np.vstack([x, np.ones_like(x)]).T
        slope, intercept = np.linalg.lstsq(A, y, rcond=None)[0]
        y_pred = slope * x + intercept
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0

        results.append({
            "ID": name,
            "n_points": len(x),
            "exponent": float(slope),
            "intercept": float(intercept),
            "r2": float(r2),
            "pi2_mean": float(np.median(pi2)),
            "pi2_min": float(pi2.min()),
            "pi2_max": float(pi2.max()),
            "g_bar_mean": float(np.median(group["g_bar"].values)),
        })

    results_df = pd.DataFrame(results)

    # Quality filter
    qf = results_df[results_df["r2"] > 0.3].copy()
    print(f"\nQuality-filtered galaxies (R² > 0.3): {len(qf)}")

    # Bin by Π₂
    pi2_bins = [0, 0.03, 0.1, 0.3, 1.0, np.inf]
    pi2_labels = ["<0.03", "0.03-0.1", "0.1-0.3", "0.3-1.0", ">1.0"]

    qf["pi2_bin"] = pd.cut(qf["pi2_mean"], bins=pi2_bins, labels=pi2_labels)

    print(f"\n{'Pi2 Range':<20s} {'N':>5s} {'Mean a':>8s} {'Std a':>8s} {'Prediction':>15s}")
    print("-" * 66)

    bin_stats = {}
    for label in pi2_labels:
        subset = qf[qf["pi2_bin"] == label]
        n = len(subset)
        if n < 3:
            continue
        mean_exp = subset["exponent"].mean()
        std_exp = subset["exponent"].std()

        if label == "<0.03":
            pred = "deep-MOND (0.5)"
        elif label == ">1.0":
            pred = "Newton (1.0)"
        else:
            pred = "transition"

        bin_stats[label] = {
            "n": int(n),
            "mean_exponent": float(mean_exp),
            "std_exponent": float(std_exp),
        }

        print(f"{label:<20s} {n:>5d} {mean_exp:>8.3f} {std_exp:>8.3f} {pred:>15s}")

    # Correlation test
    from scipy.stats import pearsonr, spearmanr

    r_pearson, p_pearson = pearsonr(
        np.log10(qf["pi2_mean"].values + 1e-30), qf["exponent"].values
    )
    r_spearman, p_spearman = spearmanr(qf["pi2_mean"].values, qf["exponent"].values)

    print(f"\nCorrelation analysis:")
    print(f"  Pearson r = {r_pearson:.4f}, p = {p_pearson:.2e}")
    print(f"  Spearman r = {r_spearman:.4f}, p = {p_spearman:.2e}")

    # Save
    output = {
        "metadata": {
            "description": "Regime prediction test: Per-galaxy RAR exponent vs Π₂",
            "prediction": "Low Π₂ → α→0.5, High Π₂ → α→1.0",
            "a0": A0,
            "n_galaxies_total": len(results_df),
            "n_galaxies_quality": len(qf),
        },
        "bin_stats": bin_stats,
        "correlation": {
            "pearson_r": float(r_pearson),
            "pearson_p": float(p_pearson),
            "spearman_r": float(r_spearman),
            "spearman_p": float(p_spearman),
        },
        "per_galaxy": qf.to_dict(orient="records"),
    }

    output_path = PROJECT_ROOT / "output" / "regime_prediction_results.json"
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nSaved to: {output_path}")

    print("=" * 70)


if __name__ == "__main__":
    main()
