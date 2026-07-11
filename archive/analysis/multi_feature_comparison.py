"""
Multi-Feature Comparison: Single vs Multi-Feature Analysis
===========================================================
Re-run all analyses with multi-feature and compare results.
"""

import numpy as np
import pandas as pd
import json
from pathlib import Path
from sklearn.metrics import r2_score
from scipy import stats
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from data.load_sparc import parse_mass_models, compute_derived_quantities

A0 = 1.2e-10


def single_feature_predict(g_bar):
    """Single-feature RAR prediction."""
    return 10**(-3.128) * g_bar**0.664


def multi_feature_predict(g_bar, gas_frac):
    """Multi-feature cosmological equation prediction."""
    log_g_bar = np.log10(g_bar)
    log_g_obs = -16.43 - 66.33 / (log_g_bar - gas_frac)
    return 10**log_g_obs


def compare_global_rar(df):
    """Compare single vs multi-feature global RAR."""
    print("=" * 70)
    print("1. Global RAR: Single vs Multi-Feature")
    print("=" * 70)
    
    df_ml = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)
    mask = (df_ml['g_bar'] > 1e-13) & (df_ml['g_obs'] > 1e-13)
    df_fit = df_ml[mask].copy()
    
    g_bar = df_fit['g_bar'].values
    g_obs = df_fit['g_obs'].values
    gas_frac = df_fit['Vgas']**2 / (df_fit['Vobs']**2 + 1e-10)
    
    # Predictions
    g_obs_single = single_feature_predict(g_bar)
    g_obs_multi = multi_feature_predict(g_bar, gas_frac)
    
    # In log space
    log_go = np.log10(g_obs)
    log_single = np.log10(g_obs_single)
    log_multi = np.log10(g_obs_multi)
    
    r2_single = r2_score(log_go, log_single)
    r2_multi = r2_score(log_go, log_multi)
    rmse_single = np.sqrt(np.mean((log_go - log_single)**2))
    rmse_multi = np.sqrt(np.mean((log_go - log_multi)**2))
    
    print(f"\n{'Metric':<20} {'Single-feature':<18} {'Multi-feature':<18} {'Improvement':<12}")
    print("-" * 70)
    print(f"{'R²':<20} {r2_single:<18.4f} {r2_multi:<18.4f} {r2_multi-r2_single:<+12.4f}")
    print(f"{'RMSE':<20} {rmse_single:<18.4f} {rmse_multi:<18.4f} {rmse_single-rmse_multi:<+12.4f}")
    
    return {
        'single': {'r2': r2_single, 'rmse': rmse_single},
        'multi': {'r2': r2_multi, 'rmse': rmse_multi},
    }


def compare_per_galaxy(df):
    """Compare single vs multi-feature per-galaxy."""
    print("\n" + "=" * 70)
    print("2. Per-Galaxy: Single vs Multi-Feature")
    print("=" * 70)
    
    df_ml = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)
    
    results = []
    for gal_id in df_ml['ID'].unique():
        gal = df_ml[df_ml['ID'] == gal_id]
        mask = (gal['g_bar'] > 1e-13) & (gal['g_obs'] > 1e-13)
        gal = gal[mask]
        
        if len(gal) < 10:
            continue
        
        g_bar = gal['g_bar'].values
        g_obs = gal['g_obs'].values
        gas_frac = gal['Vgas']**2 / (gal['Vobs']**2 + 1e-10)
        
        log_go = np.log10(g_obs)
        log_single = np.log10(single_feature_predict(g_bar))
        log_multi = np.log10(multi_feature_predict(g_bar, gas_frac))
        
        r2_single = r2_score(log_go, log_single)
        r2_multi = r2_score(log_go, log_multi)
        
        results.append({
            'ID': gal_id,
            'n_points': len(gal),
            'r2_single': r2_single,
            'r2_multi': r2_multi,
            'improvement': r2_multi - r2_single,
        })
    
    results_df = pd.DataFrame(results)
    
    print(f"\nGalaxies analyzed: {len(results_df)}")
    print(f"Mean R² single: {results_df['r2_single'].mean():.4f}")
    print(f"Mean R² multi:  {results_df['r2_multi'].mean():.4f}")
    print(f"Mean improvement: {results_df['improvement'].mean():.4f}")
    
    n_improved = (results_df['improvement'] > 0).sum()
    print(f"\nGalaxies improved: {n_improved}/{len(results_df)} ({100*n_improved/len(results_df):.1f}%)")
    
    return results_df


def compare_regime(df):
    """Compare single vs multi-feature by regime."""
    print("\n" + "=" * 70)
    print("3. Regime Analysis: Single vs Multi-Feature")
    print("=" * 70)
    
    df_ml = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)
    mask = (df_ml['g_bar'] > 1e-13) & (df_ml['g_obs'] > 1e-13)
    df_fit = df_ml[mask].copy()
    
    g_bar = df_fit['g_bar'].values
    g_obs = df_fit['g_obs'].values
    gas_frac = df_fit['Vgas']**2 / (df_fit['Vobs']**2 + 1e-10)
    
    regimes = [
        ('Low (DM dominated)', g_bar < 1e-11),
        ('Mid (transition)', (g_bar >= 1e-11) & (g_bar < 1e-10)),
        ('High (baryon dominated)', g_bar >= 1e-10),
    ]
    
    print(f"\n{'Regime':<25} {'N':<8} {'Single R²':<12} {'Multi R²':<12} {'Improve':<10}")
    print("-" * 65)
    
    for name, reg_mask in regimes:
        if reg_mask.sum() < 10:
            continue
        
        log_go = np.log10(g_obs[reg_mask])
        log_single = np.log10(single_feature_predict(g_bar[reg_mask]))
        log_multi = np.log10(multi_feature_predict(g_bar[reg_mask], gas_frac[reg_mask]))
        
        r2_s = r2_score(log_go, log_single)
        r2_m = r2_score(log_go, log_multi)
        
        print(f"{name:<25} {reg_mask.sum():<8} {r2_s:<12.4f} {r2_m:<12.4f} {r2_m-r2_s:<+10.4f}")


def main():
    base_dir = Path(__file__).parent.parent.parent
    data_path = base_dir / 'data' / 'sparc' / 'MassModels_Lelli2016c.mrt'
    output_dir = base_dir / 'output'
    
    print("Loading SPARC data...")
    df = parse_mass_models(str(data_path))
    
    # 1. Global comparison
    global_results = compare_global_rar(df)
    
    # 2. Per-galaxy comparison
    per_galaxy_results = compare_per_galaxy(df)
    
    # 3. Regime comparison
    compare_regime(df)
    
    # Save
    summary = {
        'global': global_results,
        'per_galaxy': {
            'n_galaxies': len(per_galaxy_results),
            'mean_r2_single': float(per_galaxy_results['r2_single'].mean()),
            'mean_r2_multi': float(per_galaxy_results['r2_multi'].mean()),
            'mean_improvement': float(per_galaxy_results['improvement'].mean()),
            'n_improved': int((per_galaxy_results['improvement'] > 0).sum()),
        },
    }
    
    with open(output_dir / 'multi_feature_comparison.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved to {output_dir / 'multi_feature_comparison.json'}")
    
    return global_results, per_galaxy_results


if __name__ == '__main__':
    global_results, per_galaxy_results = main()
