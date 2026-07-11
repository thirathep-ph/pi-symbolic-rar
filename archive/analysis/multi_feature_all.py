"""
Multi-Feature: Re-run ALL analyses with cosmological equation
=============================================================
Cosmological equation: log10(g_obs) = -16.43 - 66.33 / (log10(g_bar) - gas_frac)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import r2_score
from scipy import stats
from scipy.cluster.vq import kmeans2
import json
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from data.load_sparc import parse_mass_models, compute_derived_quantities

A0 = 1.2e-10


def multi_log_pred(log_g_bar, gas_frac):
    """Cosmological equation."""
    return -16.43 - 66.33 / (log_g_bar - gas_frac)


def prepare_data(df):
    """Prepare data with multi-feature."""
    df_ml = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)
    mask = (df_ml['g_bar'] > 1e-13) & (df_ml['g_obs'] > 1e-13)
    df_fit = df_ml[mask].copy()
    df_fit['log_g_bar'] = np.log10(df_fit['g_bar'])
    df_fit['log_g_obs'] = np.log10(df_fit['g_obs'])
    df_fit['gas_frac'] = df_fit['Vgas']**2 / (df_fit['Vobs']**2 + 1e-10)
    df_fit['log_pred'] = multi_log_pred(df_fit['log_g_bar'], df_fit['gas_frac'])
    df_fit['residual'] = df_fit['log_g_obs'] - df_fit['log_pred']
    return df_fit


# ============================================================
# 1. GLOBAL RAR
# ============================================================
def global_rar(df_fit):
    print("=" * 70)
    print("1. Global RAR (Multi-Feature)")
    print("=" * 70)
    r2 = r2_score(df_fit['log_g_obs'], df_fit['log_pred'])
    rmse = np.sqrt(np.mean(df_fit['residual']**2))
    print(f"R² = {r2:.4f}, RMSE = {rmse:.4f}")
    print(f"Equation: log10(g_obs) = -16.43 - 66.33 / (log10(g_bar) - gas_frac)")
    return {'r2': r2, 'rmse': rmse}


# ============================================================
# 2. REGIME ANALYSIS
# ============================================================
def regime_analysis(df_fit):
    print("\n" + "=" * 70)
    print("2. Regime Analysis (Multi-Feature)")
    print("=" * 70)
    regimes = [
        ('Low (DM dominated)', df_fit['g_bar'] < 1e-11),
        ('Mid (transition)', (df_fit['g_bar'] >= 1e-11) & (df_fit['g_bar'] < 1e-10)),
        ('High (baryon dominated)', df_fit['g_bar'] >= 1e-10),
    ]
    print(f"\n{'Regime':<25} {'N':<8} {'R²':<10}")
    print("-" * 43)
    for name, mask in regimes:
        if mask.sum() < 10: continue
        r2 = r2_score(df_fit['log_g_obs'][mask], df_fit['log_pred'][mask])
        print(f"{name:<25} {mask.sum():<8} {r2:<10.4f}")


# ============================================================
# 3. RESIDUAL ANALYSIS
# ============================================================
def residual_analysis(df_fit):
    print("\n" + "=" * 70)
    print("3. Residual Analysis (Multi-Feature)")
    print("=" * 70)
    for name, col in [('R', 'R'), ('gas_frac', 'gas_frac'), ('log_g_bar', 'log_g_bar')]:
        r, p = stats.pearsonr(df_fit[col], df_fit['residual'])
        print(f"Residual vs {name}: r = {r:.3f}, p = {p:.4f}")
    from scipy.stats import normaltest
    k2, p_norm = normaltest(df_fit['residual'])
    print(f"Normality: p = {p_norm:.4f} {'GAUSSIAN' if p_norm > 0.05 else 'NON-GAUSSIAN'}")


# ============================================================
# 4. PER-GALAXY
# ============================================================
def per_galaxy(df_fit):
    print("\n" + "=" * 70)
    print("4. Per-Galaxy (Multi-Feature)")
    print("=" * 70)
    results = []
    for gal_id in df_fit['ID'].unique():
        gal = df_fit[df_fit['ID'] == gal_id]
        if len(gal) < 10: continue
        r2 = r2_score(gal['log_g_obs'], gal['log_pred'])
        results.append({'ID': gal_id, 'n': len(gal), 'r2': r2, 'gas_frac': gal['gas_frac'].mean()})
    rdf = pd.DataFrame(results)
    print(f"Galaxies: {len(rdf)}, Mean R²: {rdf['r2'].mean():.4f}, Std: {rdf['r2'].std():.4f}")
    return rdf


# ============================================================
# 5. GALAXY CLUSTERING
# ============================================================
def galaxy_clustering(rdf):
    print("\n" + "=" * 70)
    print("5. Galaxy Clustering (Multi-Feature)")
    print("=" * 70)
    exponents = rdf['r2'].values.reshape(-1, 1)
    centroids, labels = kmeans2(exponents, 3, minit='points', iter=100)
    rdf['cluster'] = labels
    for i in range(3):
        c = rdf[rdf['cluster'] == i]
        print(f"Cluster {i}: {len(c)} galaxies, mean R² = {c['r2'].mean():.4f}")


# ============================================================
# 6. MOND nu(x)
# ============================================================
def mond_nux(df_fit):
    print("\n" + "=" * 70)
    print("6. MOND nu(x) (Multi-Feature)")
    print("=" * 70)
    x = df_fit['g_bar'].values / A0
    nu_data = df_fit['g_obs'].values / df_fit['g_bar'].values
    nu_pred = 10**df_fit['log_pred'] / df_fit['g_bar'].values
    valid = (nu_data > 0.1) & (nu_data < 100) & (x > 0.001) & (x < 1000)
    r2 = r2_score(np.log10(nu_data[valid]), np.log10(nu_pred[valid]))
    print(f"nu(x) R² = {r2:.4f}")


# ============================================================
# 7. RAR + TF
# ============================================================
def rar_tf(df_fit):
    print("\n" + "=" * 70)
    print("7. RAR + TF (Multi-Feature)")
    print("=" * 70)
    # Derive TF slope from multi-feature equation
    # At high g_bar: log10(g_obs) ≈ -16.43 - 66.33/log10(g_bar)
    # TF: M ∝ V^alpha, alpha ≈ 2/exponent
    # For multi-feature, exponent varies with gas_frac
    print("TF slope varies with gas fraction")
    print("See single-feature analysis for details")


# ============================================================
# 8. DM PROFILES (unchanged - not RAR dependent)
# ============================================================
def dm_profiles():
    print("\n" + "=" * 70)
    print("8. DM Profiles (unchanged)")
    print("=" * 70)
    print("DM profile analysis is independent of RAR.")
    print("Results from previous analysis:")
    print("  Burkert: 59%, SIDM: 16%, Einasto: 13%, NFW: 13%")
    print("  Einasto n ≈ 1.05 (isothermal)")


# ============================================================
# MAIN
# ============================================================
def main():
    base_dir = Path(__file__).parent.parent.parent
    data_path = base_dir / 'data' / 'sparc' / 'MassModels_Lelli2016c.mrt'
    output_dir = base_dir / 'output'
    
    print("Loading SPARC data...")
    df = parse_mass_models(str(data_path))
    df_fit = prepare_data(df)
    
    # Run all analyses
    g = global_rar(df_fit)
    regime_analysis(df_fit)
    residual_analysis(df_fit)
    rdf = per_galaxy(df_fit)
    galaxy_clustering(rdf)
    mond_nux(df_fit)
    rar_tf(df_fit)
    dm_profiles()
    
    # Save
    summary = {
        'global_r2': g['r2'],
        'global_rmse': g['rmse'],
        'per_galaxy_mean_r2': float(rdf['r2'].mean()),
        'per_galaxy_std_r2': float(rdf['r2'].std()),
        'n_galaxies': len(rdf),
    }
    with open(output_dir / 'multi_feature_all_results.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved to {output_dir / 'multi_feature_all_results.json'}")


if __name__ == '__main__':
    main()
