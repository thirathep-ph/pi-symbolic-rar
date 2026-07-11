"""
Per-Galaxy M/L Optimization and Universal Function Test
=====================================================
For each galaxy with >= 10 data points:
  1. Grid search over ml_disk and ml_bul
  2. For each (ml_disk, ml_bul), compute Vbar, Vdm, g_bar
  3. Compute Pi1 = Vdm/Vbar, Pi2 = g_bar/a0
  4. Fit power law Pi1 = A * Pi2^alpha to binned data (20 log-spaced bins)
  5. Record best-fit alpha and R^2

Reports:
  - Distribution of best alpha across galaxies
  - Fraction of galaxies where alpha is in [-0.35, -0.25] (MOND range)
  - Comparison with global alpha = -0.30

Saves results to output/per_galaxy_ml_results.json
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy.optimize import curve_fit
from scipy import stats
import json
import sys
import warnings
import time

warnings.filterwarnings('ignore')

sys.path.insert(0, str(Path(__file__).parent.parent))
from data.load_sparc import parse_mass_models, compute_derived_quantities

# Physical constants
KPC_TO_M = 3.08567758128e19  # 1 kpc in meters
KM_S_TO_M_S = 1000.0  # 1 km/s in m/s
A0 = 1.2e-10  # m/s^2 (MOND acceleration constant)


def compute_pipi_relations(galaxy_data, ml_disk, ml_bul):
    """
    Compute Pi1 and Pi2 for a given galaxy with specific M/L values.

    Pi1 = Vdm / Vbar
    Pi2 = g_bar / a0

    Parameters
    ----------
    galaxy_data : pd.DataFrame
        Raw data for a single galaxy (from parse_mass_models)
    ml_disk : float
        Mass-to-light ratio for disk
    ml_bul : float
        Mass-to-light ratio for bulge

    Returns
    -------
    dict with keys 'Pi1', 'Pi2', 'g_bar', 'Vdm', 'Vbar' (arrays)
    """
    df_ml = compute_derived_quantities(galaxy_data, ml_disk=ml_disk, ml_bul=ml_bul)

    # Filter: only points with valid Vdm and positive g_bar
    mask = df_ml['Vdm'].notna() & (df_ml['g_bar'] > 0) & (df_ml['Vbar'] > 0)
    df_valid = df_ml[mask]

    if len(df_valid) < 5:
        return None

    Pi1 = df_valid['Vdm'].values / df_valid['Vbar'].values
    Pi2 = df_valid['g_bar'].values / A0

    # Filter out non-finite values
    finite_mask = np.isfinite(Pi1) & np.isfinite(Pi2) & (Pi2 > 0) & (Pi1 > 0)
    Pi1 = Pi1[finite_mask]
    Pi2 = Pi2[finite_mask]

    if len(Pi1) < 5:
        return None

    return {'Pi1': Pi1, 'Pi2': Pi2}


def fit_power_law_binned(Pi1, Pi2, n_bins=20):
    """
    Fit power law Pi1 = A * Pi2^alpha to binned data.

    Uses log-spaced bins in Pi2, computes mean Pi1 and Pi2 in each bin,
    then fits log(Pi1) = log(A) + alpha * log(Pi2).

    Parameters
    ----------
    Pi1 : np.ndarray
        Vdm/Vbar ratio values
    Pi2 : np.ndarray
        g_bar/a0 values
    n_bins : int
        Number of log-spaced bins

    Returns
    -------
    dict with keys 'alpha', 'log_A', 'A', 'r2', 'n_bins_used', 'bin_centers', 'bin_means'
    """
    # Log-spaced bins
    log_Pi2 = np.log10(Pi2)
    log_Pi1 = np.log10(Pi1)

    bin_edges = np.linspace(log_Pi2.min(), log_Pi2.max(), n_bins + 1)
    bin_centers = []
    bin_means_Pi1 = []
    bin_means_Pi2 = []

    for i in range(n_bins):
        in_bin = (log_Pi2 >= bin_edges[i]) & (log_Pi2 < bin_edges[i + 1])
        if i == n_bins - 1:  # include right edge in last bin
            in_bin = (log_Pi2 >= bin_edges[i]) & (log_Pi2 <= bin_edges[i + 1])
        if np.sum(in_bin) < 2:
            continue
        bin_centers.append(0.5 * (bin_edges[i] + bin_edges[i + 1]))
        bin_means_Pi1.append(np.mean(log_Pi1[in_bin]))
        bin_means_Pi2.append(np.mean(log_Pi2[in_bin]))

    if len(bin_centers) < 3:
        return None

    bin_centers = np.array(bin_centers)
    bin_means_Pi1 = np.array(bin_means_Pi1)
    bin_means_Pi2 = np.array(bin_means_Pi2)

    # Linear fit in log space: log(Pi1) = log(A) + alpha * log(Pi2)
    A_matrix = np.vstack([bin_means_Pi2, np.ones_like(bin_means_Pi2)]).T
    coeffs, residuals, rank, s = np.linalg.lstsq(A_matrix, bin_means_Pi1, rcond=None)

    alpha = coeffs[0]
    log_A = coeffs[1]
    A_val = 10**log_A

    # R^2
    predicted = A_matrix @ coeffs
    ss_res = np.sum((bin_means_Pi1 - predicted) ** 2)
    ss_tot = np.sum((bin_means_Pi1 - np.mean(bin_means_Pi1)) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    return {
        'alpha': float(alpha),
        'log_A': float(log_A),
        'A': float(A_val),
        'r2': float(r2),
        'n_bins_used': len(bin_centers),
        'bin_centers': bin_centers.tolist(),
        'bin_means_Pi1': bin_means_Pi1.tolist(),
        'bin_means_Pi2': bin_means_Pi2.tolist(),
    }


def optimize_galaxy(galaxy_data, ml_disk_vals, ml_bul_vals, n_bins=20):
    """
    For a single galaxy, grid search over (ml_disk, ml_bul) and find
    the combination that gives the best power-law fit (highest R^2).

    Parameters
    ----------
    galaxy_data : pd.DataFrame
        Raw data for a single galaxy
    ml_disk_vals : list or array
        M/L_disk values to try
    ml_bul_vals : list or array
        M/L_bul values to try
    n_bins : int
        Number of bins for power-law fit

    Returns
    -------
    dict with best-fit results for this galaxy
    """
    best_r2 = -np.inf
    best_result = None

    for ml_d in ml_disk_vals:
        for ml_b in ml_bul_vals:
            pipi = compute_pipi_relations(galaxy_data, ml_d, ml_b)
            if pipi is None:
                continue

            fit_result = fit_power_law_binned(pipi['Pi1'], pipi['Pi2'], n_bins=n_bins)
            if fit_result is None:
                continue

            if fit_result['r2'] > best_r2:
                best_r2 = fit_result['r2']
                best_result = {
                    'ml_disk': float(ml_d),
                    'ml_bul': float(ml_b),
                    'alpha': fit_result['alpha'],
                    'log_A': fit_result['log_A'],
                    'A': fit_result['A'],
                    'r2': fit_result['r2'],
                    'n_bins_used': fit_result['n_bins_used'],
                    'n_points': len(pipi['Pi1']),
                }

    return best_result


def run_per_galaxy_optimization(df, min_points=10):
    """
    Run M/L optimization for all galaxies with >= min_points data points.

    Parameters
    ----------
    df : pd.DataFrame
        Full SPARC dataset from parse_mass_models()
    min_points : int
        Minimum number of data points required per galaxy

    Returns
    -------
    list of dict
        Per-galaxy optimization results
    """
    ml_disk_vals = [0.2, 0.3, 0.4, 0.47, 0.5, 0.6, 0.7]
    ml_bul_vals = [0.5, 0.7, 0.9, 1.04, 1.2, 1.5]

    galaxy_ids = df['ID'].unique()
    n_galaxies = len(galaxy_ids)

    # Filter to galaxies with enough data points
    valid_galaxies = []
    for gal_id in galaxy_ids:
        gal = df[df['ID'] == gal_id]
        if len(gal) >= min_points:
            valid_galaxies.append(gal_id)

    print(f"Total galaxies: {n_galaxies}")
    print(f"Galaxies with >= {min_points} points: {len(valid_galaxies)}")
    print(f"M/L grid: {len(ml_disk_vals)} x {len(ml_bul_vals)} = {len(ml_disk_vals) * len(ml_bul_vals)} combinations")
    print()

    results = []
    start_time = time.time()

    for i, gal_id in enumerate(valid_galaxies):
        gal_data = df[df['ID'] == gal_id]
        result = optimize_galaxy(gal_data, ml_disk_vals, ml_bul_vals, n_bins=20)

        if result is not None:
            result['ID'] = gal_id
            results.append(result)

        # Progress
        if (i + 1) % 10 == 0 or (i + 1) == len(valid_galaxies):
            elapsed = time.time() - start_time
            rate = (i + 1) / elapsed if elapsed > 0 else 0
            remaining = (len(valid_galaxies) - i - 1) / rate if rate > 0 else 0
            print(f"  [{i+1}/{len(valid_galaxies)}] {gal_id}: "
                  f"alpha={result['alpha']:.3f}, R^2={result['r2']:.3f}, "
                  f"ML_d={result['ml_disk']:.2f}, ML_b={result['ml_bul']:.2f}"
                  f"  ({elapsed:.1f}s elapsed, ~{remaining:.0f}s remaining)" if result else
                  f"  [{i+1}/{len(valid_galaxies)}] {gal_id}: no valid fit")

    total_time = time.time() - start_time
    print(f"\nOptimization completed in {total_time:.1f}s")

    return results


def report_results(results):
    """
    Report statistics on the per-galaxy alpha distribution.

    Parameters
    ----------
    results : list of dict
        Per-galaxy optimization results

    Returns
    -------
    dict
        Summary statistics
    """
    if not results:
        print("No results to report!")
        return {}

    alphas = np.array([r['alpha'] for r in results])
    r2s = np.array([r['r2'] for r in results])

    print("\n" + "=" * 70)
    print("PER-GALAXY M/L OPTIMIZATION RESULTS")
    print("=" * 70)

    print(f"\nNumber of galaxies analyzed: {len(results)}")

    print(f"\n--- Alpha (power-law exponent) Distribution ---")
    print(f"  Mean:   {np.mean(alphas):.4f}")
    print(f"  Std:    {np.std(alphas):.4f}")
    print(f"  Median: {np.median(alphas):.4f}")
    print(f"  Min:    {np.min(alphas):.4f}")
    print(f"  Max:    {np.max(alphas):.4f}")

    # MOND range: alpha in [-0.35, -0.25]
    mond_mask = (alphas >= -0.35) & (alphas <= -0.25)
    frac_mond = np.sum(mond_mask) / len(alphas)
    print(f"\n--- MOND Range Test (alpha in [-0.35, -0.25]) ---")
    print(f"  Galaxies in MOND range: {np.sum(mond_mask)}/{len(alphas)} ({100*frac_mond:.1f}%)")

    # Compare with global alpha = -0.30
    global_alpha = -0.30
    residuals = alphas - global_alpha
    print(f"\n--- Comparison with Global alpha = {global_alpha} ---")
    print(f"  Mean alpha - global: {np.mean(residuals):.4f}")
    print(f"  Std of residuals:    {np.std(residuals):.4f}")
    print(f"  RMS of residuals:    {np.sqrt(np.mean(residuals**2)):.4f}")

    # t-test: is mean significantly different from -0.30?
    t_stat, p_value = stats.ttest_1samp(alphas, global_alpha)
    print(f"  t-test (H0: mean={global_alpha}): t={t_stat:.3f}, p={p_value:.4f}")
    print(f"  Significant at 5%? {'YES' if p_value < 0.05 else 'NO'}")

    # R^2 distribution
    print(f"\n--- R^2 Distribution ---")
    print(f"  Mean:   {np.mean(r2s):.4f}")
    print(f"  Std:    {np.std(r2s):.4f}")
    print(f"  Median: {np.median(r2s):.4f}")
    print(f"  Min:    {np.min(r2s):.4f}")
    print(f"  Max:    {np.max(r2s):.4f}")

    # M/L distribution
    ml_disks = np.array([r['ml_disk'] for r in results])
    ml_buls = np.array([r['ml_bul'] for r in results])
    print(f"\n--- Best M/L Distribution ---")
    print(f"  M/L_disk: mean={np.mean(ml_disks):.3f}, median={np.median(ml_disks):.3f}, "
          f"std={np.std(ml_disks):.3f}")
    print(f"  M/L_bul:  mean={np.mean(ml_buls):.3f}, median={np.median(ml_buls):.3f}, "
          f"std={np.std(ml_buls):.3f}")

    # Alpha bins
    print(f"\n--- Alpha Histogram ---")
    bins = [-1.0, -0.5, -0.35, -0.25, 0.0, 0.5, 1.0, 2.0]
    labels = ['<-0.5', '-0.5~-0.35', '-0.35~-0.25', '-0.25~0.0', '0.0~0.5', '0.5~1.0', '>1.0']
    for i in range(len(labels)):
        count = np.sum((alphas >= bins[i]) & (alphas < bins[i + 1]))
        bar = '#' * int(30 * count / len(alphas))
        print(f"  {labels[i]:>12}: {count:>3} ({100*count/len(alphas):.1f}%) {bar}")

    # Conclusion
    print(f"\n{'='*70}")
    print("CONCLUSION")
    print(f"{'='*70}")
    if frac_mond > 0.5:
        print(f"  Majority ({100*frac_mond:.1f}%) of galaxies have alpha consistent with MOND.")
        print(f"  The universal function appears ROBUST across galaxies.")
    else:
        print(f"  Only {100*frac_mond:.1f}% of galaxies have alpha in MOND range.")
        print(f"  The universal function may VARY across galaxies.")

    if p_value < 0.05:
        print(f"  Mean alpha is SIGNIFICANTLY different from global alpha=-0.30 (p={p_value:.4f}).")
    else:
        print(f"  Mean alpha is CONSISTENT with global alpha=-0.30 (p={p_value:.4f}).")

    summary = {
        'n_galaxies': len(results),
        'alpha_mean': float(np.mean(alphas)),
        'alpha_std': float(np.std(alphas)),
        'alpha_median': float(np.median(alphas)),
        'alpha_min': float(np.min(alphas)),
        'alpha_max': float(np.max(alphas)),
        'frac_in_mond_range': float(frac_mond),
        'global_alpha_ttest': {
            't_stat': float(t_stat),
            'p_value': float(p_value),
            'significant_5pct': bool(p_value < 0.05),
        },
        'r2_mean': float(np.mean(r2s)),
        'r2_std': float(np.std(r2s)),
        'ml_disk_mean': float(np.mean(ml_disks)),
        'ml_disk_median': float(np.median(ml_disks)),
        'ml_bul_mean': float(np.mean(ml_buls)),
        'ml_bul_median': float(np.median(ml_buls)),
    }

    return summary


def plot_results(results, output_dir):
    """
    Create diagnostic plots for per-galaxy M/L optimization.
    """
    sns.set_style("whitegrid")
    sns.set_context("paper", font_scale=1.2)

    alphas = np.array([r['alpha'] for r in results])
    r2s = np.array([r['r2'] for r in results])
    ml_disks = np.array([r['ml_disk'] for r in results])
    ml_buls = np.array([r['ml_bul'] for r in results])

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    # 1. Alpha histogram
    ax = axes[0, 0]
    ax.hist(alphas, bins=30, alpha=0.7, color='steelblue', edgecolor='black')
    ax.axvline(x=-0.30, color='red', linestyle='--', linewidth=2, label='Global alpha=-0.30')
    ax.axvspan(-0.35, -0.25, alpha=0.2, color='orange', label='MOND range')
    ax.axvline(x=np.mean(alphas), color='green', linestyle=':', linewidth=2,
               label=f'Mean={np.mean(alphas):.3f}')
    ax.set_xlabel('Alpha (power-law exponent)')
    ax.set_ylabel('Number of Galaxies')
    ax.set_title('(a) Per-Galaxy Alpha Distribution')
    ax.legend(fontsize=8)

    # 2. R^2 histogram
    ax = axes[0, 1]
    ax.hist(r2s, bins=30, alpha=0.7, color='coral', edgecolor='black')
    ax.axvline(x=np.mean(r2s), color='red', linestyle='--', label=f'Mean={np.mean(r2s):.3f}')
    ax.set_xlabel('R^2')
    ax.set_ylabel('Number of Galaxies')
    ax.set_title('(b) Fit Quality Distribution')
    ax.legend(fontsize=9)

    # 3. Alpha vs R^2
    ax = axes[0, 2]
    ax.scatter(alphas, r2s, alpha=0.5, s=20, c='steelblue')
    ax.axvline(x=-0.30, color='red', linestyle='--', alpha=0.5)
    ax.axvspan(-0.35, -0.25, alpha=0.1, color='orange')
    ax.set_xlabel('Alpha')
    ax.set_ylabel('R^2')
    ax.set_title('(c) Alpha vs Fit Quality')

    # 4. Best M/L_disk distribution
    ax = axes[1, 0]
    ax.hist(ml_disks, bins=[0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75],
            alpha=0.7, color='purple', edgecolor='black')
    ax.set_xlabel('Best M/L_disk')
    ax.set_ylabel('Number of Galaxies')
    ax.set_title('(d) Best M/L_disk Distribution')

    # 5. Best M/L_bul distribution
    ax = axes[1, 1]
    ax.hist(ml_buls, bins=[0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6],
            alpha=0.7, color='teal', edgecolor='black')
    ax.set_xlabel('Best M/L_bul')
    ax.set_ylabel('Number of Galaxies')
    ax.set_title('(e) Best M/L_bul Distribution')

    # 6. Alpha vs M/L_disk
    ax = axes[1, 2]
    ax.scatter(ml_disks, alphas, alpha=0.5, s=20, c='steelblue')
    ax.axhline(y=-0.30, color='red', linestyle='--', label='Global alpha=-0.30')
    ax.axhspan(-0.35, -0.25, alpha=0.1, color='orange', label='MOND range')
    ax.set_xlabel('Best M/L_disk')
    ax.set_ylabel('Alpha')
    ax.set_title('(f) Alpha vs M/L_disk')
    ax.legend(fontsize=9)

    plt.tight_layout()
    fig_path = Path(output_dir) / 'figures' / 'per_galaxy_ml_optimization.png'
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    print(f"\nFigure saved: {fig_path}")
    plt.close()


def main():
    """Main entry point."""
    base_dir = Path(__file__).parent.parent.parent
    data_path = base_dir / 'data' / 'sparc' / 'MassModels_Lelli2016c.mrt'
    output_dir = base_dir / 'output'
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("Per-Galaxy M/L Optimization and Universal Function Test")
    print("=" * 70)

    # Load data
    print(f"\nLoading SPARC data from {data_path}...")
    df = parse_mass_models(str(data_path))
    print(f"Loaded {len(df)} data points from {df['ID'].nunique()} galaxies")

    # Run per-galaxy optimization
    results = run_per_galaxy_optimization(df, min_points=10)

    # Report
    summary = report_results(results)

    # Plot
    plot_results(results, str(output_dir))

    # Save results
    output_data = {
        'summary': summary,
        'per_galaxy_results': results,
        'parameters': {
            'ml_disk_values': [0.2, 0.3, 0.4, 0.47, 0.5, 0.6, 0.7],
            'ml_bul_values': [0.5, 0.7, 0.9, 1.04, 1.2, 1.5],
            'n_bins': 20,
            'min_points': 10,
            'a0': A0,
        }
    }

    output_path = output_dir / 'per_galaxy_ml_results.json'
    with open(output_path, 'w') as f:
        json.dump(output_data, f, indent=2, default=str)
    print(f"\nResults saved to {output_path}")

    return results, summary


if __name__ == '__main__':
    results, summary = main()
