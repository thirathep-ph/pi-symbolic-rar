"""
Per-Galaxy Multi-Feature Analysis
==================================
Run per-galaxy analysis with the cosmological equation:
log10(g_obs) = -16.43 - 66.33 / (log10(g_bar) - gas_frac)

Compare with single-feature per-galaxy results.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import r2_score
from scipy import stats
import json
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from data.load_sparc import parse_mass_models, compute_derived_quantities


def multi_feature_log_predict(log_g_bar, gas_frac):
    """Cosmological equation prediction in log space."""
    return -16.43 - 66.33 / (log_g_bar - gas_frac)


def analyze_per_galaxy_multi(df, output_dir):
    """Per-galaxy analysis with multi-feature equation."""
    print("=" * 70)
    print("Per-Galaxy Multi-Feature Analysis")
    print("=" * 70)
    
    df_ml = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)
    
    results = []
    for gal_id in df_ml['ID'].unique():
        gal = df_ml[df_ml['ID'] == gal_id]
        mask = (gal['g_bar'] > 1e-13) & (gal['g_obs'] > 1e-13)
        gal = gal[mask]
        
        if len(gal) < 10:
            continue
        
        log_g_bar = np.log10(gal['g_bar'].values)
        log_g_obs = np.log10(gal['g_obs'].values)
        gas_frac = gal['Vgas']**2 / (gal['Vobs']**2 + 1e-10)
        
        # Single-feature fit (per-galaxy)
        A = np.vstack([log_g_bar, np.ones_like(log_g_bar)]).T
        coeffs, _, _, _ = np.linalg.lstsq(A, log_g_obs, rcond=None)
        log_single_fit = A @ coeffs
        r2_single_fit = r2_score(log_g_obs, log_single_fit)
        
        # Single-feature global
        log_single_global = 0.664 * log_g_bar - 3.128
        r2_single_global = r2_score(log_g_obs, log_single_global)
        
        # Multi-feature (cosmological equation)
        log_multi = multi_feature_log_predict(log_g_bar, gas_frac)
        r2_multi = r2_score(log_g_obs, log_multi)
        
        results.append({
            'ID': gal_id,
            'n_points': len(gal),
            'r2_single_fit': r2_single_fit,
            'r2_single_global': r2_single_global,
            'r2_multi': r2_multi,
            'improvement_vs_global': r2_multi - r2_single_global,
            'improvement_vs_fit': r2_multi - r2_single_fit,
            'mean_gas_frac': float(np.mean(gas_frac)),
        })
    
    results_df = pd.DataFrame(results)
    
    print(f"\nGalaxies: {len(results_df)}")
    print(f"\n{'Metric':<30} {'Value':<12}")
    print("-" * 42)
    print(f"{'Mean R² (single per-galaxy fit):':<30} {results_df['r2_single_fit'].mean():<12.4f}")
    print(f"{'Mean R² (single global):':<30} {results_df['r2_single_global'].mean():<12.4f}")
    print(f"{'Mean R² (multi-feature):':<30} {results_df['r2_multi'].mean():<12.4f}")
    print(f"{'Mean improvement vs global:':<30} {results_df['improvement_vs_global'].mean():<+12.4f}")
    
    n_improved = (results_df['improvement_vs_global'] > 0).sum()
    print(f"\nGalaxies improved by multi-feature: {n_improved}/{len(results_df)} ({100*n_improved/len(results_df):.1f}%)")
    
    # Plot
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    ax = axes[0, 0]
    ax.scatter(results_df['r2_single_global'], results_df['r2_multi'], alpha=0.5, s=20)
    min_r2 = min(results_df['r2_single_global'].min(), results_df['r2_multi'].min())
    max_r2 = max(results_df['r2_single_global'].max(), results_df['r2_multi'].max())
    ax.plot([min_r2, max_r2], [min_r2, max_r2], 'k--', lw=1)
    ax.set_xlabel('R² Single-Feature (global)')
    ax.set_ylabel('R² Multi-Feature')
    ax.set_title('Per-Galaxy R²: Single vs Multi')
    
    ax = axes[0, 1]
    ax.hist(results_df['improvement_vs_global'], bins=30, alpha=0.7, edgecolor='black')
    ax.axvline(x=0, color='r', linestyle='--')
    ax.set_xlabel('ΔR² (Multi - Single)')
    ax.set_ylabel('N galaxies')
    ax.set_title(f'Improvement Distribution (n_improved={n_improved})')
    
    ax = axes[1, 0]
    ax.scatter(results_df['mean_gas_frac'], results_df['improvement_vs_global'], alpha=0.5, s=20)
    ax.set_xlabel('Mean Gas Fraction')
    ax.set_ylabel('ΔR²')
    ax.set_title('Improvement vs Gas Fraction')
    
    ax = axes[1, 1]
    ax.scatter(results_df['n_points'], results_df['improvement_vs_global'], alpha=0.5, s=20)
    ax.set_xlabel('N data points')
    ax.set_ylabel('ΔR²')
    ax.set_title('Improvement vs Data Quality')
    
    plt.tight_layout()
    fig_path = Path(output_dir) / 'figures' / 'fig23_per_galaxy_multi.png'
    plt.savefig(fig_path, dpi=150)
    print(f"\nSaved: {fig_path}")
    plt.close()
    
    return results_df


def main():
    base_dir = Path(__file__).parent.parent.parent
    data_path = base_dir / 'data' / 'sparc' / 'MassModels_Lelli2016c.mrt'
    output_dir = base_dir / 'output'
    
    print("Loading SPARC data...")
    df = parse_mass_models(str(data_path))
    
    results = analyze_per_galaxy_multi(df, output_dir)
    
    # Save
    results.to_csv(output_dir / 'per_galaxy_multi_comparison.csv', index=False)
    
    summary = {
        'n_galaxies': len(results),
        'mean_r2_single_fit': float(results['r2_single_fit'].mean()),
        'mean_r2_single_global': float(results['r2_single_global'].mean()),
        'mean_r2_multi': float(results['r2_multi'].mean()),
        'mean_improvement': float(results['improvement_vs_global'].mean()),
        'n_improved': int((results['improvement_vs_global'] > 0).sum()),
    }
    
    with open(output_dir / 'per_galaxy_multi_results.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved to {output_dir / 'per_galaxy_multi_results.json'}")
    
    return results


if __name__ == '__main__':
    results = main()
