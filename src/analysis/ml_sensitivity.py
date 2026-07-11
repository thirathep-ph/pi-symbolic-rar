"""
M/L Sensitivity Analysis for Universal Function Parameters
=========================================================
Tests how the universal function parameters (A, alpha) change with different
M/L ratios (ml_disk, ml_bul).

For each combination of (ml_disk, ml_bul):
  a. Compute Vbar, Vdm, g_bar with the given M/L
  b. Compute Pi1 = Vdm/Vbar, Pi2 = g_bar/a0
  c. Bin by Pi2 (30 log-spaced bins)
  d. Fit power law: Pi1 = A * Pi2^alpha
  e. Record A, alpha, R2

Results are saved to output/ml_sensitivity_results.json.
"""

import json
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

warnings.filterwarnings("ignore")

# Ensure project root is on path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.load_sparc import parse_mass_models, compute_derived_quantities  # noqa: E402

# MOND acceleration scale
A0 = 1.2e-10  # m/s^2


def r_squared(y_obs: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute coefficient of determination R^2."""
    ss_res = np.sum((y_obs - y_pred) ** 2)
    ss_tot = np.sum((y_obs - np.mean(y_obs)) ** 2)
    if ss_tot == 0:
        return 0.0
    return 1.0 - ss_res / ss_tot


def bin_by_pi2(Pi2: np.ndarray, Pi1: np.ndarray, n_bins: int = 30):
    """Bin data by Pi2 (log-spaced) and return bin centres, mean Pi1, counts."""
    lo = max(Pi2.min(), 1e-30)
    hi = Pi2.max()
    edges = np.logspace(np.log10(lo), np.log10(hi), n_bins + 1)

    centres, means, counts = [], [], []
    for i in range(n_bins):
        m = (Pi2 >= edges[i]) & (Pi2 < edges[i + 1])
        if m.sum() < 3:
            continue
        centres.append(np.sqrt(edges[i] * edges[i + 1]))  # geometric mean
        means.append(np.mean(Pi1[m]))
        counts.append(int(m.sum()))

    return (
        np.array(centres),
        np.array(means),
        np.array(counts),
    )


def fit_power_law(Pi2_c: np.ndarray, Pi1_m: np.ndarray):
    """Fit Pi1 = A * Pi2^alpha and return (A, alpha, R2)."""

    def fn(x, A, alpha):
        return A * x ** alpha

    popt, _ = curve_fit(fn, Pi2_c, Pi1_m, p0=[1.0, 0.5], maxfev=20000)
    pred = fn(Pi2_c, *popt)
    r2 = float(r_squared(Pi1_m, pred))
    return float(popt[0]), float(popt[1]), r2


def run_sensitivity(df_raw: pd.DataFrame, ml_disk: float, ml_bul: float):
    """
    Run the full pipeline for one (ml_disk, ml_bul) pair.

    Returns
    -------
    dict with keys: ml_disk, ml_bul, A, alpha, r2, n_points, n_bins
    """
    # Compute derived quantities
    df_ml = compute_derived_quantities(df_raw, ml_disk=ml_disk, ml_bul=ml_bul)

    # Keep only points with valid DM velocity
    mask = df_ml["Vdm"].notna() & (df_ml["Vdm"] > 0)
    dm = df_ml[mask].copy()

    Vdm = dm["Vdm"].values
    Vb = dm["Vbar"].values
    g_bar = dm["g_bar"].values

    # Dimensionless Pi groups
    Pi1 = Vdm / (Vb + 1e-30)
    Pi2 = g_bar / A0

    # Filter valid
    valid = (
        np.isfinite(Pi1)
        & np.isfinite(Pi2)
        & (Pi1 > 0)
        & (Pi2 > 0)
        & (Pi1 < 50)
    )
    Pi1 = Pi1[valid]
    Pi2 = Pi2[valid]

    # Bin by Pi2
    Pi2_c, Pi1_m, counts = bin_by_pi2(Pi2, Pi1, n_bins=30)

    if len(Pi2_c) < 3:
        return {
            "ml_disk": ml_disk,
            "ml_bul": ml_bul,
            "A": None,
            "alpha": None,
            "r2": None,
            "n_points": int(len(Pi1)),
            "n_bins": int(len(Pi2_c)),
            "error": "Too few bins with sufficient data",
        }

    # Fit power law
    A, alpha, r2 = fit_power_law(Pi2_c, Pi1_m)

    return {
        "ml_disk": ml_disk,
        "ml_bul": ml_bul,
        "A": A,
        "alpha": alpha,
        "r2": r2,
        "n_points": int(len(Pi1)),
        "n_bins": int(len(Pi2_c)),
    }


def main():
    data_path = PROJECT_ROOT / "data" / "sparc" / "MassModels_Lelli2016c.mrt"

    print("=" * 70)
    print("M/L Sensitivity Analysis for Universal Function Parameters")
    print("=" * 70)

    # Load raw data once
    print("\nLoading SPARC data...")
    df_raw = parse_mass_models(str(data_path))
    print(f"  Loaded {len(df_raw)} data points from {df_raw['ID'].nunique()} galaxies")

    # M/L grid
    ml_disk_values = [0.3, 0.4, 0.47, 0.5, 0.6]
    ml_bul_values = [0.8, 0.9, 1.04, 1.2, 1.3]

    print(f"\nM/L grid: ml_disk={ml_disk_values}, ml_bul={ml_bul_values}")
    print(f"Total combinations: {len(ml_disk_values) * len(ml_bul_values)}")

    results = []
    for i, ml_disk in enumerate(ml_disk_values):
        for j, ml_bul in enumerate(ml_bul_values):
            print(f"\n--- (ml_disk={ml_disk}, ml_bul={ml_bul}) [{i*len(ml_bul_values)+j+1}/{len(ml_disk_values)*len(ml_bul_values)}] ---")
            res = run_sensitivity(df_raw, ml_disk, ml_bul)
            results.append(res)

            if res["A"] is not None:
                print(f"  Points: {res['n_points']}, Bins: {res['n_bins']}")
                print(f"  A = {res['A']:.6f}")
                print(f"  alpha = {res['alpha']:.6f}")
                print(f"  R^2 = {res['r2']:.6f}")
            else:
                print(f"  SKIPPED: {res.get('error', 'unknown')}")

    # Print summary table
    print("\n" + "=" * 70)
    print("SUMMARY TABLE")
    print("=" * 70)
    print(f"{'ml_disk':>8s} {'ml_bul':>8s} {'A':>12s} {'alpha':>12s} {'R^2':>12s} {'N_bins':>8s}")
    print("-" * 70)
    for r in results:
        A_str = f"{r['A']:.6f}" if r["A"] is not None else "N/A"
        alpha_str = f"{r['alpha']:.6f}" if r["alpha"] is not None else "N/A"
        r2_str = f"{r['r2']:.6f}" if r["r2"] is not None else "N/A"
        print(f"{r['ml_disk']:>8.3f} {r['ml_bul']:>8.3f} {A_str:>12s} {alpha_str:>12s} {r2_str:>12s} {r['n_bins']:>8d}")

    # Find best fit
    valid_results = [r for r in results if r["r2"] is not None]
    if valid_results:
        best = max(valid_results, key=lambda r: r["r2"])
        print(f"\nBest fit: ml_disk={best['ml_disk']}, ml_bul={best['ml_bul']}")
        print(f"  A={best['A']:.6f}, alpha={best['alpha']:.6f}, R^2={best['r2']:.6f}")

    # Save results
    output = {
        "metadata": {
            "a0": A0,
            "n_ml_disk": len(ml_disk_values),
            "n_ml_bul": len(ml_bul_values),
            "ml_disk_values": ml_disk_values,
            "ml_bul_values": ml_bul_values,
            "n_bins": 30,
        },
        "results": results,
    }

    output_path = PROJECT_ROOT / "output" / "ml_sensitivity_results.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nResults saved to: {output_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
