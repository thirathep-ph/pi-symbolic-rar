"""
Per-Galaxy Universal Function Test
==================================
Tests whether the universal function works per-galaxy.

Universal function: Pi1 = A * Pi2^(-alpha) * (1 + Pi2^beta)^gamma
where Pi1 = V_DM/V_baryon, Pi2 = g_bar/a0

Best fit parameters (generalized):
  A=0.8106, alpha=0.2883, beta=2.743, gamma=-0.0370

The script:
1. Loads SPARC data
2. For each galaxy with >= 10 data points:
   a. Computes Pi1 and Pi2
   b. Fits the universal function (fixing alpha, beta, gamma; only fitting A)
   c. Computes R-squared per galaxy
3. Splits galaxies into 3 clusters based on per_galaxy_rar.csv exponents
4. Reports mean R² per cluster, fraction with R² > 0.5, overall mean R²
5. Saves results to output/per_galaxy_universal_test.json
"""

import json
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.optimize import curve_fit

# Add project root to path (d:/pysr_sparc)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.data.load_sparc import load_sparc_data, compute_derived_quantities

# Constants
A0 = 1.2e-10  # m/s^2 (acceleration scale)
KPC_TO_M = 3.08567758128e19  # 1 kpc in meters
KM_S_TO_M_S = 1000.0  # 1 km/s in m/s

# Global fit parameters from universal_function_fits.json
GLOBAL_ALPHA = 0.28826739433420745
GLOBAL_BETA = 2.743096250930311
GLOBAL_GAMMA = -0.036971630976272964
GLOBAL_A = 0.8105526434896354

MIN_POINTS = 10


def universal_function(Pi2, A, alpha, beta, gamma):
    """Pi1 = A * Pi2^(-alpha) * (1 + Pi2^beta)^gamma"""
    return A * Pi2**(-alpha) * (1.0 + Pi2**beta)**gamma


def universal_function_fixed(Pi2, A):
    """Universal function with alpha, beta, gamma fixed to global values."""
    return A * Pi2**(-GLOBAL_ALPHA) * (1.0 + Pi2**GLOBAL_BETA)**GLOBAL_GAMMA


def compute_r_squared(y_true, y_pred):
    """Compute R-squared."""
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot == 0:
        return 0.0
    return 1.0 - ss_res / ss_tot


def classify_cluster(exponent):
    """Classify galaxy into cluster based on RAR exponent."""
    if exponent < 0.6:
        return "MOND-like"
    elif exponent < 1.0:
        return "Transition"
    else:
        return "Newton-like"


def main():
    print("=" * 70)
    print("Per-Galaxy Universal Function Test")
    print("=" * 70)

    # 1. Load SPARC data
    print("\n[1] Loading SPARC data...")
    mass_models_path = Path(__file__).resolve().parent.parent.parent / "data" / "sparc" / "MassModels_Lelli2016c.mrt"
    df, summary = load_sparc_data(str(mass_models_path))

    # 2. Load per_galaxy_rar.csv for exponent-based clustering
    print("\n[2] Loading per-galaxy RAR exponents...")
    rar_csv_path = Path(__file__).resolve().parent.parent.parent / "output" / "per_galaxy_rar.csv"
    rar_df = pd.read_csv(rar_csv_path)
    print(f"    Loaded {len(rar_df)} galaxies from per_galaxy_rar.csv")

    # Build exponent lookup
    exponent_map = dict(zip(rar_df['ID'], rar_df['exponent']))

    # 3. Process each galaxy
    print(f"\n[3] Processing galaxies (min {MIN_POINTS} points)...")
    results = []

    galaxy_ids = df['ID'].unique()
    n_skipped_points = 0
    n_processed = 0

    for gid in galaxy_ids:
        gdf = df[df['ID'] == gid].copy()

        # Filter: at least 10 data points with valid Vdm and g_bar
        gdf = gdf.dropna(subset=['Vdm', 'g_bar'])
        gdf = gdf[gdf['g_bar'] > 0]
        gdf = gdf[gdf['Vdm'] > 0]

        if len(gdf) < MIN_POINTS:
            n_skipped_points += 1
            continue

        # Compute Pi1 and Pi2
        # Pi1 = V_DM / V_baryon
        # Pi2 = g_bar / a0
        Pi1 = gdf['Vdm'].values / gdf['Vbar'].values
        Pi2 = gdf['g_bar'].values / A0

        # Filter out invalid values
        valid = np.isfinite(Pi1) & np.isfinite(Pi2) & (Pi2 > 0) & (Pi1 > 0)
        Pi1 = Pi1[valid]
        Pi2 = Pi2[valid]

        if len(Pi1) < MIN_POINTS:
            n_skipped_points += 1
            continue

        # Fit universal function (only A, fixing alpha, beta, gamma)
        try:
            popt, pcov = curve_fit(
                universal_function_fixed,
                Pi2,
                Pi1,
                p0=[GLOBAL_A],
                bounds=([0.01], [10.0]),
                maxfev=10000
            )
            A_fit = popt[0]
            Pi1_pred = universal_function_fixed(Pi2, A_fit)
            r2 = compute_r_squared(Pi1, Pi1_pred)
        except (RuntimeError, ValueError) as e:
            print(f"    Warning: Fit failed for {gid}: {e}")
            n_skipped_points += 1
            continue

        # Get exponent for this galaxy
        exponent = exponent_map.get(gid, None)
        cluster = classify_cluster(exponent) if exponent is not None else "Unknown"

        results.append({
            'ID': gid,
            'n_points': len(Pi1),
            'A_fit': float(A_fit),
            'r2': float(r2),
            'exponent': float(exponent) if exponent is not None else None,
            'cluster': cluster,
            'Pi1_mean': float(np.mean(Pi1)),
            'Pi2_mean': float(np.mean(Pi2)),
        })
        n_processed += 1

    print(f"    Processed: {n_processed} galaxies")
    print(f"    Skipped:   {n_skipped_points} galaxies (insufficient data or fit failure)")

    if not results:
        print("\nERROR: No galaxies successfully processed!")
        return

    results_df = pd.DataFrame(results)

    # 4. Compute cluster statistics
    print("\n[4] Cluster statistics:")
    clusters = ["MOND-like", "Transition", "Newton-like"]
    cluster_stats = {}

    for cluster_name in clusters:
        cdf = results_df[results_df['cluster'] == cluster_name]
        if len(cdf) == 0:
            cluster_stats[cluster_name] = {
                'n_galaxies': 0,
                'mean_r2': None,
                'median_r2': None,
                'frac_r2_gt_0.5': None,
            }
            print(f"    {cluster_name:15s}: 0 galaxies")
            continue

        mean_r2 = float(cdf['r2'].mean())
        median_r2 = float(cdf['r2'].median())
        frac_gt_05 = float((cdf['r2'] > 0.5).mean())

        cluster_stats[cluster_name] = {
            'n_galaxies': int(len(cdf)),
            'mean_r2': mean_r2,
            'median_r2': median_r2,
            'frac_r2_gt_0.5': frac_gt_05,
        }

        print(f"    {cluster_name:15s}: {len(cdf):3d} galaxies, "
              f"mean R² = {mean_r2:.4f}, "
              f"median R² = {median_r2:.4f}, "
              f"frac(R²>0.5) = {frac_gt_05:.2%}")

    # Overall statistics
    overall_mean_r2 = float(results_df['r2'].mean())
    overall_median_r2 = float(results_df['r2'].median())
    overall_frac_gt_05 = float((results_df['r2'] > 0.5).mean())

    print(f"\n    Overall:        {len(results_df):3d} galaxies, "
          f"mean R² = {overall_mean_r2:.4f}, "
          f"median R² = {overall_median_r2:.4f}, "
          f"frac(R²>0.5) = {overall_frac_gt_05:.2%}")

    # 5. Save results
    print("\n[5] Saving results...")
    output_path = Path(__file__).resolve().parent.parent.parent / "output" / "per_galaxy_universal_test.json"

    output = {
        'metadata': {
            'description': 'Per-galaxy universal function test',
            'universal_function': 'Pi1 = A * Pi2^(-alpha) * (1 + Pi2^beta)^gamma',
            'Pi1_definition': 'V_DM / V_baryon',
            'Pi2_definition': 'g_bar / a0',
            'a0': A0,
            'global_params': {
                'A': GLOBAL_A,
                'alpha': GLOBAL_ALPHA,
                'beta': GLOBAL_BETA,
                'gamma': GLOBAL_GAMMA,
            },
            'fitting_method': 'Fix alpha, beta, gamma to global values; fit only A',
            'min_points': MIN_POINTS,
            'n_galaxies_processed': n_processed,
            'n_galaxies_skipped': n_skipped_points,
        },
        'cluster_stats': cluster_stats,
        'overall_stats': {
            'n_galaxies': int(len(results_df)),
            'mean_r2': overall_mean_r2,
            'median_r2': overall_median_r2,
            'frac_r2_gt_0.5': overall_frac_gt_05,
        },
        'per_galaxy_results': results_df.to_dict(orient='records'),
    }

    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2)

    print(f"    Results saved to: {output_path}")
    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)


if __name__ == '__main__':
    main()
