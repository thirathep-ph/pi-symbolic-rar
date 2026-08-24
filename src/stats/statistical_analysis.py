"""
Statistical Analysis for SPARC + PySR Paper
============================================
- BIC/AIC comparison of RAR models
- Bootstrap uncertainty of PySR exponent
- Per-galaxy RAR analysis
- Model comparison: Newton+DM, MOND, emergent gravity, f(R)
"""

import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from scipy.optimize import minimize, curve_fit
import sys
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.data.load_sparc import load_sparc_data, compute_derived_quantities, parse_mass_models

A0 = 1.2e-10  # m/s^2 (MOND scale)


# ============================================================
# RAR MODELS
# ============================================================

def model_pysr_powerlaw(g_bar, a, b):
    """PySR power-law: g_obs = a * g_bar^b"""
    return a * g_bar**b


def model_pysr_log(log_g_bar, slope, intercept):
    """PySR in log space: log10(g_obs) = slope * log10(g_bar) + intercept"""
    return slope * log_g_bar + intercept


def model_mcgaug(g_bar, g_dagger):
    """McGaugh+2016: g_obs = g_bar / (1 - exp(-sqrt(g_bar/g_dagger)))"""
    x = np.sqrt(g_bar / g_dagger)
    return g_bar / (1 - np.exp(-x))


def model_mond_simple(g_bar, a0):
    """MOND simple interpolation: g_obs = g_bar * (1/2 + sqrt(1/4 + a0/g_bar))"""
    x = g_bar / a0
    return g_bar * (0.5 + np.sqrt(0.25 + 1.0/x))


def model_mond_standard(g_bar, a0):
    """MOND standard: g_obs = g_bar / sqrt(1 + (a0/g_bar)^2)"""
    return g_bar / np.sqrt(1 + (a0 / g_bar)**2)


def model_emergent_gravity(g_bar, a0):
    """Verlinde emergent gravity: g_obs = g_bar + sqrt(g_bar * a0)"""
    return g_bar + np.sqrt(g_bar * a0)


def model_fR(g_bar, a0, n):
    """f(R) motivated: g_obs = g_bar * [1 + (a0/g_bar)^n]^(1/(2n))"""
    x = g_bar / a0
    return g_bar * (1 + x**(-n))**(1.0/(2*n))


# ============================================================
# FITTING FUNCTIONS
# ============================================================

def fit_model(g_bar, g_obs, model_func, p0, bounds=None):
    """Fit a model to RAR data."""
    try:
        popt, pcov = curve_fit(model_func, g_bar, g_obs, p0=p0, bounds=bounds, maxfev=10000)
        g_obs_pred = model_func(g_bar, *popt)
        residuals = g_obs - g_obs_pred
        n_params = len(popt)
        n_data = len(g_bar)
        
        # Log-likelihood (assuming Gaussian errors)
        sigma2 = np.var(residuals)
        log_likelihood = -0.5 * n_data * np.log(2 * np.pi * sigma2) - np.sum(residuals**2) / (2 * sigma2)
        
        # BIC and AIC
        bic = -2 * log_likelihood + n_params * np.log(n_data)
        aic = -2 * log_likelihood + 2 * n_params
        
        r2 = 1 - np.sum(residuals**2) / np.sum((g_obs - np.mean(g_obs))**2)
        rmse = np.sqrt(np.mean(residuals**2))
        
        return {
            'params': popt,
            'r2': r2,
            'rmse': rmse,
            'bic': bic,
            'aic': aic,
            'log_likelihood': log_likelihood,
            'n_params': n_params,
            'converged': True,
        }
    except Exception as e:
        return {
            'params': None,
            'r2': -np.inf,
            'rmse': np.inf,
            'bic': np.inf,
            'aic': np.inf,
            'log_likelihood': -np.inf,
            'n_params': 0,
            'converged': False,
            'error': str(e),
        }


def compare_all_models(df):
    """Compare all RAR models using BIC/AIC."""
    print("=" * 70)
    print("RAR Model Comparison (BIC/AIC)")
    print("=" * 70)
    
    # Prepare data
    df_ml = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)
    mask = (df_ml['g_bar'] > 1e-13) & (df_ml['g_obs'] > 1e-13)
    g_bar = df_ml['g_bar'][mask].values
    g_obs = df_ml['g_obs'][mask].values
    
    print(f"Data points: {len(g_bar)}")
    print(f"g_bar range: [{g_bar.min():.2e}, {g_bar.max():.2e}]")
    print()
    
    # Define models to test
    models = {
        'PySR Power-Law': {
            'func': model_pysr_powerlaw,
            'p0': [5e-4, 0.666],
            'bounds': ([1e-10, 0.1], [1, 2]),
        },
        'McGaugh+2016': {
            'func': model_mcgaug,
            'p0': [1.2e-10],
            'bounds': ([1e-12], [1e-8]),
        },
        'MOND Simple': {
            'func': model_mond_simple,
            'p0': [1.2e-10],
            'bounds': ([1e-12], [1e-8]),
        },
        'MOND Standard': {
            'func': model_mond_standard,
            'p0': [1.2e-10],
            'bounds': ([1e-12], [1e-8]),
        },
        'Emergent Gravity': {
            'func': model_emergent_gravity,
            'p0': [1.2e-10],
            'bounds': ([1e-12], [1e-8]),
        },
        'f(R) Motivated': {
            'func': model_fR,
            'p0': [1.2e-10, 1.0],
            'bounds': ([1e-12, 0.1], [1e-8, 5]),
        },
    }
    
    results = []
    
    for name, cfg in models.items():
        result = fit_model(g_bar, g_obs, cfg['func'], cfg['p0'], cfg['bounds'])
        result['name'] = name
        results.append(result)
    
    # Sort by BIC
    results.sort(key=lambda x: x['bic'])
    
    # Print table
    print(f"{'Model':<25} {'Params':<8} {'R2':<10} {'RMSE':<12} {'BIC':<12} {'DBIC':<10} {'AIC':<12}")
    print("-" * 90)
    
    best_bic = results[0]['bic']
    
    for r in results:
        if r['converged']:
            dbic = r['bic'] - best_bic
            print(f"{r['name']:<25} {r['n_params']:<8} {r['r2']:<10.4f} {r['rmse']:<12.2e} "
                  f"{r['bic']:<12.1f} {dbic:<10.1f} {r['aic']:<12.1f}")
        else:
            print(f"{r['name']:<25} {'FAILED':<8}")
    
    print("-" * 90)
    print(f"\nBIC Interpretation:")
    print(f"  DBIC < 2:  No significant difference")
    print(f"  DBIC 2-6: Positive evidence against higher BIC")
    print(f"  DBIC 6-10: Strong evidence")
    print(f"  DBIC > 10: Very strong evidence")
    
    return results


def compare_in_log_space(df):
    """Compare models in log space (where PySR was trained)."""
    print("\n" + "=" * 70)
    print("RAR Model Comparison (Log Space)")
    print("=" * 70)
    
    df_ml = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)
    mask = (df_ml['g_bar'] > 1e-13) & (df_ml['g_obs'] > 1e-13)
    g_bar = df_ml['g_bar'][mask].values
    g_obs = df_ml['g_obs'][mask].values
    
    log_g_bar = np.log10(g_bar)
    log_g_obs = np.log10(g_obs)
    
    print(f"Data points: {len(g_bar)}")
    print()
    
    # Models in log space
    models = {
        'PySR Power-Law (log)': {
            'func': lambda x, a, b: a * x + b,
            'p0': [0.666, -3.25],
            'bounds': ([-2, -10], [2, 10]),
            'x': log_g_bar,
            'y': log_g_obs,
        },
        'McGaugh+2016 (log)': {
            'func': lambda x, g_dagger: np.log10(model_mcgaug(10**x, g_dagger)),
            'p0': [1.2e-10],
            'bounds': ([1e-12], [1e-8]),
            'x': log_g_bar,
            'y': log_g_obs,
        },
        'MOND Simple (log)': {
            'func': lambda x, a0: np.log10(model_mond_simple(10**x, a0)),
            'p0': [1.2e-10],
            'bounds': ([1e-12], [1e-8]),
            'x': log_g_bar,
            'y': log_g_obs,
        },
        'MOND Standard (log)': {
            'func': lambda x, a0: np.log10(model_mond_standard(10**x, a0)),
            'p0': [1.2e-10],
            'bounds': ([1e-12], [1e-8]),
            'x': log_g_bar,
            'y': log_g_obs,
        },
        'Emergent Gravity (log)': {
            'func': lambda x, a0: np.log10(model_emergent_gravity(10**x, a0)),
            'p0': [1.2e-10],
            'bounds': ([1e-12], [1e-8]),
            'x': log_g_bar,
            'y': log_g_obs,
        },
    }
    
    results = []
    
    for name, cfg in models.items():
        try:
            popt, pcov = curve_fit(cfg['func'], cfg['x'], cfg['y'],
                                    p0=cfg['p0'], bounds=cfg['bounds'], maxfev=10000)
            y_pred = cfg['func'](cfg['x'], *popt)
            residuals = cfg['y'] - y_pred
            n_params = len(popt)
            n_data = len(cfg['x'])
            
            sigma2 = np.var(residuals)
            log_likelihood = -0.5 * n_data * np.log(2 * np.pi * sigma2) - np.sum(residuals**2) / (2 * sigma2)
            bic = -2 * log_likelihood + n_params * np.log(n_data)
            aic = -2 * log_likelihood + 2 * n_params
            r2 = 1 - np.sum(residuals**2) / np.sum((cfg['y'] - np.mean(cfg['y']))**2)
            rmse = np.sqrt(np.mean(residuals**2))
            
            results.append({
                'name': name,
                'n_params': n_params,
                'r2': r2,
                'rmse': rmse,
                'bic': bic,
                'aic': aic,
                'converged': True,
                'params': popt,
            })
        except Exception as e:
            results.append({
                'name': name,
                'converged': False,
                'error': str(e),
            })
    
    results.sort(key=lambda x: x.get('bic', np.inf))
    
    print(f"{'Model':<30} {'Params':<8} {'R2':<10} {'RMSE':<12} {'BIC':<14} {'DBIC':<10}")
    print("-" * 85)
    
    best_bic = results[0]['bic']
    
    for r in results:
        if r.get('converged', False):
            dbic = r['bic'] - best_bic
            print(f"{r['name']:<30} {r['n_params']:<8} {r['r2']:<10.4f} {r['rmse']:<12.4f} "
                  f"{r['bic']:<14.1f} {dbic:<10.1f}")
        else:
            print(f"{r['name']:<30} {'FAILED':<8}")
    
    print("-" * 85)
    
    return results


# ============================================================
# BOOTSTRAP ANALYSIS
# ============================================================

def bootstrap_pysr_exponent(df, n_bootstrap=1000):
    """Bootstrap the PySR power-law exponent to get uncertainty."""
    print("\n" + "=" * 70)
    print("Bootstrap Analysis: PySR Exponent")
    print("=" * 70)
    
    df_ml = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)
    mask = (df_ml['g_bar'] > 1e-13) & (df_ml['g_obs'] > 1e-13)
    g_bar = df_ml['g_bar'][mask].values
    g_obs = df_ml['g_obs'][mask].values
    
    log_g_bar = np.log10(g_bar)
    log_g_obs = np.log10(g_obs)
    
    n_data = len(log_g_bar)
    exponents = []
    intercepts = []
    
    np.random.seed(42)
    
    for i in range(n_bootstrap):
        # Resample with replacement
        idx = np.random.randint(0, n_data, n_data)
        lg_bar_boot = log_g_bar[idx]
        lg_obs_boot = log_g_obs[idx]
        
        # Linear fit
        A = np.vstack([lg_bar_boot, np.ones_like(lg_bar_boot)]).T
        coeffs, _, _, _ = np.linalg.lstsq(A, lg_obs_boot, rcond=None)
        
        exponents.append(coeffs[0])
        intercepts.append(coeffs[1])
    
    exponents = np.array(exponents)
    intercepts = np.array(intercepts)
    
    # Statistics
    exp_mean = np.mean(exponents)
    exp_std = np.std(exponents)
    exp_median = np.median(exponents)
    exp_ci = np.percentile(exponents, [16, 84])  # 68% CI (1-sigma)
    exp_ci_95 = np.percentile(exponents, [2.5, 97.5])  # 95% CI
    
    print(f"\nExponent (slope):")
    print(f"  Mean:     {exp_mean:.4f}")
    print(f"  Std:      {exp_std:.4f}")
    print(f"  Median:   {exp_median:.4f}")
    print(f"  68% CI:   [{exp_ci[0]:.4f}, {exp_ci[1]:.4f}]")
    print(f"  95% CI:   [{exp_ci_95[0]:.4f}, {exp_ci_95[1]:.4f}]")
    
    # Test against specific values
    for test_val, label in [(0.5, 'MOND deep regime'), 
                             (1.0, 'Newtonian'),
                             (2/3, '2/3 power-law')]:
        z = (exp_mean - test_val) / exp_std
        p = 2 * (1 - stats.norm.cdf(abs(z)))  # two-tailed
        print(f"\n  Test vs {label} ({test_val}):")
        print(f"    z = {z:.2f}, p = {p:.4f} {'(significant)' if p < 0.05 else '(not significant)'}")
    
    # Intercept statistics
    int_mean = np.mean(intercepts)
    int_std = np.std(intercepts)
    print(f"\nIntercept:")
    print(f"  Mean:     {int_mean:.4f}")
    print(f"  Std:      {int_std:.4f}")
    
    # Convert to physical units
    a_phys = 10**int_mean
    a_phys_std = a_phys * int_std * np.log(10)
    print(f"\nPhysical form: g_obs = {a_phys:.2e} * g_bar^{exp_mean:.3f}")
    print(f"  a uncertainty: ±{a_phys_std:.1e}")
    
    return {
        'exponent_mean': exp_mean,
        'exponent_std': exp_std,
        'exponent_median': exp_median,
        'exponent_ci_68': exp_ci,
        'exponent_ci_95': exp_ci_95,
        'intercept_mean': int_mean,
        'intercept_std': int_std,
    }


# ============================================================
# PER-GALAXY ANALYSIS
# ============================================================

def per_galaxy_rar(df):
    """Fit RAR to each galaxy individually."""
    print("\n" + "=" * 70)
    print("Per-Galaxy RAR Analysis")
    print("=" * 70)
    
    df_ml = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)
    
    results = []
    
    for gal_id in df_ml['ID'].unique():
        gal = df_ml[df_ml['ID'] == gal_id]
        mask = (gal['g_bar'] > 1e-13) & (gal['g_obs'] > 1e-13)
        gal = gal[mask]
        
        if len(gal) < 5:
            continue
        
        log_g_bar = np.log10(gal['g_bar'].values)
        log_g_obs = np.log10(gal['g_obs'].values)
        
        # Linear fit
        A = np.vstack([log_g_bar, np.ones_like(log_g_bar)]).T
        coeffs, residuals, rank, s = np.linalg.lstsq(A, log_g_obs, rcond=None)
        
        slope = coeffs[0]
        intercept = coeffs[1]
        r2 = 1 - np.sum((log_g_obs - (slope * log_g_bar + intercept))**2) / \
                 np.sum((log_g_obs - np.mean(log_g_obs))**2)
        
        results.append({
            'ID': gal_id,
            'n_points': len(gal),
            'exponent': slope,
            'intercept': intercept,
            'r2': r2,
            'g_bar_range': f"{gal['g_bar'].min():.2e} - {gal['g_bar'].max():.2e}",
        })
    
    results_df = pd.DataFrame(results)
    
    # Statistics
    print(f"\nGalaxies with good fit (R² > 0.5): {(results_df['r2'] > 0.5).sum()}/{len(results_df)}")
    print(f"Galaxies with good fit (R² > 0.8): {(results_df['r2'] > 0.8).sum()}/{len(results_df)}")
    
    print(f"\nExponent distribution:")
    print(f"  Mean:     {results_df['exponent'].mean():.4f}")
    print(f"  Std:      {results_df['exponent'].std():.4f}")
    print(f"  Median:   {results_df['exponent'].median():.4f}")
    print(f"  16-84%:   [{results_df['exponent'].quantile(0.16):.4f}, {results_df['exponent'].quantile(0.84):.4f}]")
    
    # Test if per-galaxy exponents cluster around 0.666
    exp_values = results_df['exponent'].values
    t_stat, p_val = stats.ttest_1samp(exp_values, 2/3)
    print(f"\nT-test vs 2/3: t = {t_stat:.3f}, p = {p_val:.4f}")
    
    # Correlation with galaxy properties
    print("\nCorrelation with galaxy properties:")
    for prop in ['n_points', 'r2']:
        corr = results_df['exponent'].corr(results_df[prop])
        print(f"  exponent vs {prop}: r = {corr:.3f}")
    
    return results_df


# ============================================================
# MOND A0 FROM DATA
# ============================================================

def mond_a0_from_data(df):
    """Determine MOND a0 directly from SPARC data."""
    print("\n" + "=" * 70)
    print("MOND a0 from SPARC Data")
    print("=" * 70)
    
    df_ml = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)
    mask = (df_ml['g_bar'] > 1e-13) & (df_ml['g_obs'] > 1e-13)
    g_bar = df_ml['g_bar'][mask].values
    g_obs = df_ml['g_obs'][mask].values
    
    # Fit MOND simple
    result_simple = fit_model(g_bar, g_obs, model_mond_simple, [1.2e-10], ([1e-12], [1e-8]))
    # Fit MOND standard
    result_standard = fit_model(g_bar, g_obs, model_mond_standard, [1.2e-10], ([1e-12], [1e-8]))
    
    print(f"\nMOND Simple: a0 = {result_simple['params'][0]:.2e} m/s², R² = {result_simple['r2']:.4f}")
    print(f"MOND Standard: a0 = {result_standard['params'][0]:.2e} m/s², R² = {result_standard['r2']:.4f}")
    print(f"Expected a0 (Milgrom): 1.2e-10 m/s²")
    
    return result_simple, result_standard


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
    print(f"Loaded {len(df)} data points from {df['ID'].nunique()} galaxies\n")
    
    # 1. Model comparison
    model_results = compare_all_models(df)
    
    # 2. Bootstrap
    bootstrap_results = bootstrap_pysr_exponent(df, n_bootstrap=1000)
    
    # 3. Per-galaxy analysis
    per_galaxy_results = per_galaxy_rar(df)
    
    # 4. MOND a0
    mond_simple, mond_standard = mond_a0_from_data(df)
    
    # Save results
    import json
    
    # Convert numpy types to native Python types
    def convert(obj):
        if isinstance(obj, (np.ndarray,)):
            return obj.tolist()
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.integer,)):
            return int(obj)
        return obj
    
    summary = {
        'model_comparison': [
            {
                'name': r['name'],
                'n_params': r['n_params'],
                'r2': convert(r['r2']),
                'rmse': convert(r['rmse']),
                'bic': convert(r['bic']),
                'aic': convert(r['aic']),
                'converged': r['converged'],
            }
            for r in model_results
        ],
        'bootstrap': {
            'exponent_mean': convert(bootstrap_results['exponent_mean']),
            'exponent_std': convert(bootstrap_results['exponent_std']),
            'exponent_ci_68': convert(bootstrap_results['exponent_ci_68']),
            'exponent_ci_95': convert(bootstrap_results['exponent_ci_95']),
        },
        'mond_a0': {
            'simple': convert(mond_simple['params'][0]) if mond_simple['converged'] else None,
            'standard': convert(mond_standard['params'][0]) if mond_standard['converged'] else None,
        },
        'per_galaxy': {
            'n_galaxies': len(per_galaxy_results),
            'mean_exponent': convert(per_galaxy_results['exponent'].mean()),
            'std_exponent': convert(per_galaxy_results['exponent'].std()),
        },
    }
    
    results_path = output_dir / 'statistical_analysis_results.json'
    with open(results_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\nResults saved to {results_path}")
    
    return model_results, bootstrap_results, per_galaxy_results


if __name__ == '__main__':
    model_results, bootstrap_results, per_galaxy_results = main()
