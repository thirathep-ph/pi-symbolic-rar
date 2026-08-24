"""
Robustness Checks for SPARC + PySR Paper
=========================================
1. Cross-validation for model comparison (not just BIC)
2. DM-baryon coupling robustness (is it real or artifact?)
3. Per-galaxy quality filtering
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy import stats
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_squared_error
import sys
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.data.load_sparc import parse_mass_models, compute_derived_quantities

A0 = 1.2e-10


# ============================================================
# 1. CROSS-VALIDATION MODEL COMPARISON
# ============================================================

def cross_validate_models(df, n_folds=5):
    """Compare models using k-fold cross-validation (by galaxy)."""
    print("=" * 70)
    print("1. Cross-Validation Model Comparison")
    print("=" * 70)
    
    df_ml = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)
    mask = (df_ml['g_bar'] > 1e-13) & (df_ml['g_obs'] > 1e-13)
    df_fit = df_ml[mask].copy()
    
    # Split by galaxy
    galaxies = df_fit['ID'].unique()
    np.random.seed(42)
    np.random.shuffle(galaxies)
    
    fold_size = len(galaxies) // n_folds
    folds = [galaxies[i:i+fold_size] for i in range(0, len(galaxies), fold_size)]
    
    models = {
        'Power-Law': lambda g_bar, a, b: a * g_bar**b,
        'McGaugh+2016': lambda g_bar, g_d: g_bar / (1 - np.exp(-np.sqrt(g_bar / g_d))),
        'MOND Simple': lambda g_bar, a0: g_bar * (0.5 + np.sqrt(0.25 + a0 / g_bar)),
    }
    
    results = {name: {'r2': [], 'rmse': []} for name in models}
    
    for fold_idx, test_galaxies in enumerate(folds):
        train_galaxies = [g for g in galaxies if g not in test_galaxies]
        
        train_data = df_fit[df_fit['ID'].isin(train_galaxies)]
        test_data = df_fit[df_fit['ID'].isin(test_galaxies)]
        
        g_bar_train = train_data['g_bar'].values
        g_obs_train = train_data['g_obs'].values
        g_bar_test = test_data['g_bar'].values
        g_obs_test = test_data['g_obs'].values
        
        for name, func in models.items():
            try:
                if name == 'Power-Law':
                    # Fit in log space
                    log_gb = np.log10(g_bar_train)
                    log_go = np.log10(g_obs_train)
                    A = np.vstack([log_gb, np.ones_like(log_gb)]).T
                    coeffs, _, _, _ = np.linalg.lstsq(A, log_go, rcond=None)
                    a = 10**coeffs[1]
                    b = coeffs[0]
                    g_obs_pred = func(g_bar_test, a, b)
                elif name == 'McGaugh+2016':
                    from scipy.optimize import curve_fit
                    popt, _ = curve_fit(func, g_bar_train, g_obs_train, 
                                        p0=[1.2e-10], bounds=([1e-12], [1e-8]),
                                        maxfev=5000)
                    g_obs_pred = func(g_bar_test, *popt)
                elif name == 'MOND Simple':
                    from scipy.optimize import curve_fit
                    popt, _ = curve_fit(func, g_bar_train, g_obs_train,
                                        p0=[1.2e-10], bounds=([1e-12], [1e-8]),
                                        maxfev=5000)
                    g_obs_pred = func(g_bar_test, *popt)
                
                # Metrics in log space
                log_go_test = np.log10(g_obs_test)
                log_go_pred = np.log10(g_obs_pred)
                
                r2 = r2_score(log_go_test, log_go_pred)
                rmse = np.sqrt(mean_squared_error(log_go_test, log_go_pred))
                
                results[name]['r2'].append(r2)
                results[name]['rmse'].append(rmse)
                
            except Exception as e:
                results[name]['r2'].append(-np.inf)
                results[name]['rmse'].append(np.inf)
    
    # Print results
    print(f"\n{'Model':<20} {'Mean R2':<12} {'Std R2':<12} {'Mean RMSE':<12} {'Std RMSE':<12}")
    print("-" * 70)
    
    for name in models:
        r2_mean = np.mean(results[name]['r2'])
        r2_std = np.std(results[name]['r2'])
        rmse_mean = np.mean(results[name]['rmse'])
        rmse_std = np.std(results[name]['rmse'])
        print(f"{name:<20} {r2_mean:<12.4f} {r2_std:<12.4f} {rmse_mean:<12.4f} {rmse_std:<12.4f}")
    
    # Paired t-test
    print(f"\nPaired t-test (Power-Law vs others):")
    for name in models:
        if name == 'Power-Law':
            continue
        t_stat, p_val = stats.ttest_rel(results['Power-Law']['r2'], results[name]['r2'])
        print(f"  Power-Law vs {name}: t = {t_stat:.3f}, p = {p_val:.4f}")
    
    return results


# ============================================================
# 2. DM-BARYON COUPLING ROBUSTNESS
# ============================================================

def check_dm_baryon_robustness(df, output_dir):
    """Check if DM-baryon coupling is robust or an artifact."""
    print("\n" + "=" * 70)
    print("2. DM-Baryon Coupling Robustness Check")
    print("=" * 70)
    
    df_ml = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)
    mask = df_ml['Vdm'].notna() & (df_ml['Vdm'] > 0)
    df_dm = df_ml[mask].copy()
    
    # Test 1: Correlation with M/L assumptions
    print("\nTest 1: Sensitivity to M/L assumptions")
    for ml_d in [0.3, 0.47, 0.7]:
        for ml_b in [0.7, 1.04, 1.3]:
            df_test = compute_derived_quantities(df, ml_disk=ml_d, ml_bul=ml_b)
            mask2 = df_test['Vdm'].notna() & (df_test['Vdm'] > 0)
            df_test = df_test[mask2]
            
            logR = np.log10(df_test['R'])
            logVdisk = np.log10(np.maximum(df_test['Vdisk'], 1e-10))
            logVdm = np.log10(df_test['Vdm'])
            
            # Fit: logVdm = a*(logR + logVdisk) + b
            A = np.vstack([logR + logVdisk, np.ones_like(logR)]).T
            coeffs, _, _, _ = np.linalg.lstsq(A, logVdm, rcond=None)
            
            r2 = r2_score(logVdm, A @ coeffs)
            print(f"  M/L=({ml_d:.2f},{ml_b:.2f}): slope={coeffs[0]:.3f}, R2={r2:.3f}")
    
    # Test 2: Is it just R vs Vdm correlation?
    print("\nTest 2: Is it just R vs Vdm?")
    logR = np.log10(df_dm['R'])
    logVdm = np.log10(df_dm['Vdm'])
    r_r_vdm = np.corrcoef(logR, logVdm)[0, 1]
    print(f"  Correlation: logR vs logVdm: r = {r_r_vdm:.3f}")
    
    # Test 3: Partial correlation (controlling for Vdisk)
    print("\nTest 3: Partial correlation (controlling for Vdisk)")
    logVdisk = np.log10(np.maximum(df_dm['Vdisk'], 1e-10))
    
    # Residual of logVdm after removing logR
    A = np.vstack([logR, np.ones_like(logR)]).T
    coeffs, _, _, _ = np.linalg.lstsq(A, logVdm, rcond=None)
    res_vdm = logVdm - A @ coeffs
    
    # Residual of logVdisk after removing logR
    coeffs2, _, _, _ = np.linalg.lstsq(A, logVdisk, rcond=None)
    res_vdisk = logVdisk - A @ coeffs2
    
    partial_r = np.corrcoef(res_vdm, res_vdisk)[0, 1]
    print(f"  Partial correlation (controlling for R): r = {partial_r:.3f}")
    
    # Test 4: Random shuffle (null hypothesis)
    print("\nTest 4: Random shuffle test")
    n_shuffles = 1000
    shuffled_r = []
    for _ in range(n_shuffles):
        shuffled = np.random.permutation(logVdisk)
        A = np.vstack([logR + shuffled, np.ones_like(logR)]).T
        coeffs, _, _, _ = np.linalg.lstsq(A, logVdm, rcond=None)
        shuffled_r.append(coeffs[0])
    
    shuffled_r = np.array(shuffled_r)
    # Actual slope
    A = np.vstack([logR + logVdisk, np.ones_like(logR)]).T
    coeffs, _, _, _ = np.linalg.lstsq(A, logVdm, rcond=None)
    actual_slope = coeffs[0]
    
    percentile = stats.percentileofscore(shuffled_r, actual_slope)
    print(f"  Actual slope: {actual_slope:.3f}")
    print(f"  Shuffled slope: mean={np.mean(shuffled_r):.3f}, std={np.std(shuffled_r):.3f}")
    print(f"  Percentile: {percentile:.1f}%")
    print(f"  Significant? {'YES' if percentile > 95 or percentile < 5 else 'NO'}")
    
    return {
        'partial_r': partial_r,
        'actual_slope': actual_slope,
        'shuffled_mean': np.mean(shuffled_r),
        'shuffled_std': np.std(shuffled_r),
        'percentile': percentile,
    }


# ============================================================
# 3. PER-GALAXY QUALITY FILTERING
# ============================================================

def per_galaxy_quality_filter(df, min_points=10, min_r2=0.3, output_dir=None):
    """Per-galaxy RAR analysis with quality filtering."""
    if output_dir is None:
        output_dir = Path(__file__).parent.parent.parent / 'output'
    print("\n" + "=" * 70)
    print("3. Per-Galaxy RAR with Quality Filtering")
    print("=" * 70)
    
    df_ml = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)
    
    all_results = []
    
    for gal_id in df_ml['ID'].unique():
        gal = df_ml[df_ml['ID'] == gal_id]
        mask = (gal['g_bar'] > 1e-13) & (gal['g_obs'] > 1e-13)
        gal = gal[mask]
        
        if len(gal) < min_points:
            continue
        
        log_g_bar = np.log10(gal['g_bar'].values)
        log_g_obs = np.log10(gal['g_obs'].values)
        
        A = np.vstack([log_g_bar, np.ones_like(log_g_bar)]).T
        coeffs, _, _, _ = np.linalg.lstsq(A, log_g_obs, rcond=None)
        
        slope = coeffs[0]
        intercept = coeffs[1]
        r2 = r2_score(log_g_obs, A @ coeffs)
        
        all_results.append({
            'ID': gal_id,
            'n_points': len(gal),
            'exponent': slope,
            'intercept': intercept,
            'r2': r2,
        })
    
    results_df = pd.DataFrame(all_results)
    
    # Before filtering
    print(f"\nBefore filtering (min {min_points} points):")
    print(f"  N galaxies: {len(results_df)}")
    print(f"  Mean exponent: {results_df['exponent'].mean():.4f}")
    print(f"  Std exponent: {results_df['exponent'].std():.4f}")
    print(f"  Median exponent: {results_df['exponent'].median():.4f}")
    
    # After filtering by R2
    good = results_df[results_df['r2'] > min_r2]
    print(f"\nAfter filtering (R2 > {min_r2}):")
    print(f"  N galaxies: {len(good)}")
    print(f"  Mean exponent: {good['exponent'].mean():.4f}")
    print(f"  Std exponent: {good['exponent'].std():.4f}")
    print(f"  Median exponent: {good['exponent'].median():.4f}")
    
    # After filtering by both
    very_good = results_df[(results_df['r2'] > min_r2) & (results_df['n_points'] >= 20)]
    print(f"\nAfter filtering (R2 > {min_r2}, N >= 20):")
    print(f"  N galaxies: {len(very_good)}")
    print(f"  Mean exponent: {very_good['exponent'].mean():.4f}")
    print(f"  Std exponent: {very_good['exponent'].std():.4f}")
    print(f"  Median exponent: {very_good['exponent'].median():.4f}")
    
    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    ax = axes[0]
    ax.scatter(results_df['n_points'], results_df['exponent'], alpha=0.5, s=20, label='All')
    ax.scatter(good['n_points'], good['exponent'], alpha=0.7, s=30, 
               c='green', label=f'R2>{min_r2}')
    ax.axhline(y=0.664, color='red', linestyle='--', label='Global (0.664)')
    ax.set_xlabel('N points')
    ax.set_ylabel('Exponent')
    ax.set_title('Per-Galaxy Exponent vs Data Quality')
    ax.legend(fontsize=9)
    
    ax = axes[1]
    ax.hist(results_df['exponent'], bins=30, alpha=0.5, label=f'All (n={len(results_df)})')
    ax.hist(good['exponent'], bins=30, alpha=0.7, label=f'Good (n={len(good)})')
    ax.axvline(x=0.664, color='red', linestyle='--', label='Global')
    ax.set_xlabel('Exponent')
    ax.set_ylabel('N galaxies')
    ax.set_title('Exponent Distribution')
    ax.legend(fontsize=9)
    
    plt.tight_layout()
    fig_path = Path(output_dir) / 'figures' / 'fig9_robustness.png'
    plt.savefig(fig_path, dpi=150)
    print(f"\nSaved: {fig_path}")
    plt.close()
    
    return results_df, good, very_good


# ============================================================
# MAIN
# ============================================================

def main():
    base_dir = Path(__file__).parent.parent.parent
    data_path = base_dir / 'data' / 'sparc' / 'MassModels_Lelli2016c.mrt'
    output_dir = base_dir / 'output'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("Loading SPARC data...")
    df = parse_mass_models(str(data_path))
    
    # 1. Cross-validation
    cv_results = cross_validate_models(df)
    
    # 2. DM-baryon robustness
    dm_results = check_dm_baryon_robustness(df, output_dir)
    
    # 3. Per-galaxy quality filtering
    all_gal, good_gal, very_good_gal = per_galaxy_quality_filter(df, output_dir=output_dir)
    
    # Save results
    import json
    
    def convert(obj):
        if isinstance(obj, (np.ndarray,)):
            return obj.tolist()
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (bool, np.bool_)):
            return bool(obj)
        return obj
    
    summary = {
        'cross_validation': {
            name: {
                'r2_mean': convert(np.mean(v['r2'])),
                'r2_std': convert(np.std(v['r2'])),
                'rmse_mean': convert(np.mean(v['rmse'])),
            }
            for name, v in cv_results.items()
        },
        'dm_baryon': {
            'partial_r': convert(dm_results['partial_r']),
            'actual_slope': convert(dm_results['actual_slope']),
            'shuffled_percentile': convert(dm_results['percentile']),
            'significant': convert(dm_results['percentile'] > 95 or dm_results['percentile'] < 5),
        },
        'per_galaxy': {
            'all_n': len(all_gal),
            'all_mean': convert(all_gal['exponent'].mean()),
            'all_std': convert(all_gal['exponent'].std()),
            'good_n': len(good_gal),
            'good_mean': convert(good_gal['exponent'].mean()),
            'good_std': convert(good_gal['exponent'].std()),
        },
    }
    
    with open(output_dir / 'robustness_checks_results.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\nResults saved to {output_dir / 'robustness_checks_results.json'}")
    
    return cv_results, dm_results


if __name__ == '__main__':
    cv_results, dm_results = main()
