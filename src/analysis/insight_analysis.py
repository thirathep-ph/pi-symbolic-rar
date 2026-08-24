"""
Insight Analysis: RAR Residual, Regime Analysis, MOND nu(x)
============================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy import stats
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.data.load_sparc import parse_mass_models, compute_derived_quantities

A0 = 1.2e-10


def residual_analysis(df, output_dir):
    """Idea 1: RAR residual structure."""
    print("=" * 70)
    print("Idea 1: RAR Residual Structure")
    print("=" * 70)
    
    df_ml = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)
    mask = (df_ml['g_bar'] > 1e-13) & (df_ml['g_obs'] > 1e-13)
    df_fit = df_ml[mask].copy()
    
    log_g_bar = np.log10(df_fit['g_bar'])
    log_g_obs = np.log10(df_fit['g_obs'])
    
    # Global RAR fit
    A = np.vstack([log_g_bar, np.ones_like(log_g_bar)]).T
    coeffs, _, _, _ = np.linalg.lstsq(A, log_g_obs, rcond=None)
    
    # Residual
    residual = log_g_obs - (coeffs[0] * log_g_bar + coeffs[1])
    df_fit['residual'] = residual
    
    # Test 1: Residual vs R
    r_r, p_r = stats.pearsonr(np.log10(df_fit['R']), residual)
    print(f"Residual vs log(R): r = {r_r:.3f}, p = {p_r:.4f}")
    
    # Test 2: Residual vs galaxy type (gas fraction proxy)
    gas_frac = df_fit['Vgas']**2 / (df_fit['Vobs']**2 + 1e-10)
    r_g, p_g = stats.pearsonr(gas_frac, residual)
    print(f"Residual vs gas fraction: r = {r_g:.3f}, p = {p_g:.4f}")
    
    # Test 3: Residual vs DM fraction
    f_dm = df_fit['Vdm'] / df_fit['Vobs']
    valid = f_dm.notna()
    r_d, p_d = stats.pearsonr(f_dm[valid], residual[valid])
    print(f"Residual vs DM fraction: r = {r_d:.3f}, p = {p_d:.4f}")
    
    # Test 4: Is residual Gaussian?
    from scipy.stats import normaltest
    k2, p_norm = normaltest(residual)
    print(f"\nNormality test: statistic = {k2:.2f}, p = {p_norm:.4f}")
    print(f"Residual is {'GAUSSIAN' if p_norm > 0.05 else 'NON-GAUSSIAN'}")
    
    # Plot
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    ax = axes[0, 0]
    ax.scatter(df_fit['R'], residual, alpha=0.2, s=3)
    ax.set_xscale('log')
    ax.set_xlabel('R (kpc)')
    ax.set_ylabel('Residual')
    ax.set_title(f'Residual vs R (r={r_r:.3f}, p={p_r:.4f})')
    ax.axhline(y=0, color='k', linestyle='-', lw=1)
    
    ax = axes[0, 1]
    ax.scatter(gas_frac, residual, alpha=0.2, s=3)
    ax.set_xlabel('Gas Fraction')
    ax.set_ylabel('Residual')
    ax.set_title(f'Residual vs Gas Fraction (r={r_g:.3f}, p={p_g:.4f})')
    ax.axhline(y=0, color='k', linestyle='-', lw=1)
    
    ax = axes[1, 0]
    ax.scatter(f_dm[valid], residual[valid], alpha=0.2, s=3)
    ax.set_xlabel('DM Fraction')
    ax.set_ylabel('Residual')
    ax.set_title(f'Residual vs DM Fraction (r={r_d:.3f}, p={p_d:.4f})')
    ax.axhline(y=0, color='k', linestyle='-', lw=1)
    
    ax = axes[1, 1]
    ax.hist(residual, bins=50, alpha=0.7, density=True)
    from scipy.stats import norm
    x = np.linspace(residual.min(), residual.max(), 100)
    ax.plot(x, norm.pdf(x, residual.mean(), residual.std()), 'r-', lw=2)
    ax.set_xlabel('Residual')
    ax.set_ylabel('Density')
    ax.set_title(f'Residual Distribution (p_norm={p_norm:.4f})')
    
    plt.tight_layout()
    fig_path = Path(output_dir) / 'figures' / 'fig19_residual_analysis.png'
    plt.savefig(fig_path, dpi=150)
    print(f"Saved: {fig_path}")
    plt.close()
    
    return {'r_R': r_r, 'p_R': p_r, 'r_gas': r_g, 'p_gas': p_g, 'p_norm': p_norm}


def regime_analysis(df, output_dir):
    """Idea 2: RAR in different acceleration regimes."""
    print("\n" + "=" * 70)
    print("Idea 2: RAR in Different Regimes")
    print("=" * 70)
    
    df_ml = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)
    mask = (df_ml['g_bar'] > 1e-13) & (df_ml['g_obs'] > 1e-13)
    df_fit = df_ml[mask].copy()
    
    # Define regimes
    low_mask = df_fit['g_bar'] < 1e-11
    mid_mask = (df_fit['g_bar'] >= 1e-11) & (df_fit['g_bar'] < 1e-10)
    high_mask = df_fit['g_bar'] >= 1e-10
    
    regimes = [
        ('Low (DM dominated)', low_mask),
        ('Mid (transition)', mid_mask),
        ('High (baryon dominated)', high_mask),
    ]
    
    print(f"\n{'Regime':<25} {'N points':<12} {'Exponent':<12} {'Intercept':<12} {'R2':<10}")
    print("-" * 70)
    
    results = []
    for name, reg_mask in regimes:
        reg_data = df_fit[reg_mask]
        if len(reg_data) < 10:
            continue
        
        log_gb = np.log10(reg_data['g_bar'])
        log_go = np.log10(reg_data['g_obs'])
        
        A = np.vstack([log_gb, np.ones_like(log_gb)]).T
        coeffs, residuals, _, _ = np.linalg.lstsq(A, log_go, rcond=None)
        
        ss_res = np.sum(residuals)
        ss_tot = np.sum((log_go - np.mean(log_go))**2)
        r2 = 1 - ss_res / ss_tot
        
        print(f"{name:<25} {len(reg_data):<12} {coeffs[0]:<12.4f} {coeffs[1]:<12.4f} {r2:<10.4f}")
        results.append({'regime': name, 'n': len(reg_data), 'exponent': coeffs[0], 'r2': r2})
    
    # Test: are exponents different?
    if len(results) >= 2:
        print(f"\nExponent ranges from {min(r['exponent'] for r in results):.3f} "
              f"to {max(r['exponent'] for r in results):.3f}")
        print(f"Difference: {max(r['exponent'] for r in results) - min(r['exponent'] for r in results):.3f}")
    
    # Plot
    fig, ax = plt.subplots(figsize=(10, 8))
    
    colors = ['blue', 'green', 'red']
    for (name, reg_mask), color in zip(regimes, colors):
        reg_data = df_fit[reg_mask]
        ax.scatter(reg_data['g_bar'], reg_data['g_obs'], 
                  c=color, alpha=0.2, s=3, label=name)
    
    # Global fit
    g_bar_all = np.logspace(-13, -7, 100)
    g_obs_global = 10**(-3.128) * g_bar_all**0.664
    ax.plot(g_bar_all, g_obs_global, 'k-', lw=2, label='Global RAR')
    
    # MOND prediction
    g_obs_mond = g_bar_all * (0.5 + np.sqrt(0.25 + A0 / g_bar_all))
    ax.plot(g_bar_all, g_obs_mond, 'k--', lw=2, label='MOND')
    
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel(r'$g_{\rm bar}$ (m/s$^2$)')
    ax.set_ylabel(r'$g_{\rm obs}$ (m/s$^2$)')
    ax.set_title('RAR in Different Acceleration Regimes')
    ax.legend()
    
    # Regime boundaries
    for boundary in [1e-11, 1e-10]:
        ax.axvline(x=boundary, color='gray', linestyle=':', alpha=0.5)
    
    plt.tight_layout()
    fig_path = Path(output_dir) / 'figures' / 'fig20_regime_analysis.png'
    plt.savefig(fig_path, dpi=150)
    print(f"Saved: {fig_path}")
    plt.close()
    
    return results


def mond_nux_analysis(df, output_dir):
    """Idea 3: MOND interpolation function nu(x) from data."""
    print("\n" + "=" * 70)
    print("Idea 3: MOND Interpolation Function nu(x)")
    print("=" * 70)
    
    df_ml = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)
    mask = (df_ml['g_bar'] > 1e-13) & (df_ml['g_obs'] > 1e-13)
    df_fit = df_ml[mask].copy()
    
    # MOND: g_obs = g_bar * nu(g_bar/a0)
    # nu(x) = g_obs / g_bar
    # x = g_bar / a0
    
    x = df_fit['g_bar'].values / A0
    nu = df_fit['g_obs'].values / df_fit['g_bar'].values
    
    # Remove extreme values
    valid = (nu > 0.1) & (nu < 100) & (x > 0.001) & (x < 1000)
    x = x[valid]
    nu = nu[valid]
    
    # MOND predictions
    x_smooth = np.logspace(-3, 3, 100)
    
    # MOND simple: nu = 1/2 + sqrt(1/4 + 1/x)
    nu_simple = 0.5 + np.sqrt(0.25 + 1.0 / x_smooth)
    
    # MOND standard: nu = 1/sqrt(1 + 1/x^2)
    nu_standard = 1.0 / np.sqrt(1 + 1.0 / x_smooth**2)
    
    # McGaugh+2016: nu = 1/(1 - exp(-sqrt(x)))
    nu_mcgaug = 1.0 / (1 - np.exp(-np.sqrt(x_smooth)))
    
    # Our RAR: nu = 7.44e-4 * (a0 * x)^(0.664) / (a0 * x) = 7.44e-4 * a0^(0.664-1) * x^(0.664-1)
    # nu = 7.44e-4 * (A0 * x)^(0.664-1)
    nu_ours = 7.44e-4 * (A0 * x_smooth)**(0.664 - 1)
    
    # Binned nu(x)
    x_bins = np.logspace(-2, 2, 20)
    nu_median = []
    nu_std = []
    x_center = []
    
    for i in range(len(x_bins)-1):
        in_bin = (x >= x_bins[i]) & (x < x_bins[i+1])
        if in_bin.sum() > 10:
            nu_median.append(np.median(nu[in_bin]))
            nu_std.append(np.std(nu[in_bin]))
            x_center.append(np.sqrt(x_bins[i] * x_bins[i+1]))
    
    nu_median = np.array(nu_median)
    nu_std = np.array(nu_std)
    x_center = np.array(x_center)
    
    print(f"Data points: {len(x)}")
    print(f"Bins: {len(x_center)}")
    print(f"\nx range: [{x.min():.3f}, {x.max():.3f}]")
    print(f"nu range: [{nu.min():.3f}, {nu.max():.3f}]")
    
    # Plot
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Data
    ax.scatter(x, nu, alpha=0.1, s=2, c='gray', label='SPARC data')
    ax.errorbar(x_center, nu_median, yerr=nu_std, fmt='o', color='black', 
               markersize=5, capsize=3, label='Binned median')
    
    # Models
    ax.plot(x_smooth, nu_simple, 'b-', lw=2, label='MOND simple')
    ax.plot(x_smooth, nu_standard, 'g-', lw=2, label='MOND standard')
    ax.plot(x_smooth, nu_mcgaug, 'r--', lw=2, label='McGaugh+2016')
    ax.plot(x_smooth, nu_ours, 'purple', lw=2, label='PySR power-law')
    
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel(r'$x = g_{\rm bar} / a_0$')
    ax.set_ylabel(r'$\nu(x) = g_{\rm obs} / g_{\rm bar}$')
    ax.set_title('MOND Interpolation Function from SPARC Data')
    ax.legend()
    ax.set_xlim(1e-2, 1e2)
    ax.set_ylim(0.3, 30)
    
    plt.tight_layout()
    fig_path = Path(output_dir) / 'figures' / 'fig21_mond_nux.png'
    plt.savefig(fig_path, dpi=150)
    print(f"Saved: {fig_path}")
    plt.close()
    
    # Chi-squared comparison
    print(f"\nModel comparison (chi-squared with binned data):")
    for name, nu_model in [('MOND simple', nu_simple), ('MOND standard', nu_standard),
                           ('McGaugh+2016', nu_mcgaug), ('PySR power-law', nu_ours)]:
        # Interpolate model to x_center
        nu_model_interp = np.interp(x_center, x_smooth, nu_model)
        chi2 = np.sum((nu_median - nu_model_interp)**2 / nu_std**2)
        dof = len(nu_median) - 1
        print(f"  {name:<20}: chi2 = {chi2:.1f}, dof = {dof}, chi2/dof = {chi2/dof:.2f}")
    
    return {'x': x, 'nu': nu, 'x_center': x_center, 'nu_median': nu_median, 'nu_std': nu_std}


def main():
    base_dir = Path(__file__).parent.parent.parent
    data_path = base_dir / 'data' / 'sparc' / 'MassModels_Lelli2016c.mrt'
    output_dir = base_dir / 'output'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("Loading SPARC data...")
    df = parse_mass_models(str(data_path))
    
    # 1. Residual analysis
    res_results = residual_analysis(df, output_dir)
    
    # 2. Regime analysis
    reg_results = regime_analysis(df, output_dir)
    
    # 3. MOND nu(x)
    nux_results = mond_nux_analysis(df, output_dir)
    
    # Summary
    print("\n" + "=" * 70)
    print("INSIGHT SUMMARY")
    print("=" * 70)
    
    print(f"\n1. Residual Analysis:")
    print(f"   - Residual vs R: p = {res_results['p_R']:.4f}")
    print(f"   - Residual vs gas: p = {res_results['p_gas']:.4f}")
    print(f"   - Residual Gaussian? {'YES' if res_results['p_norm'] > 0.05 else 'NO'}")
    
    print(f"\n2. Regime Analysis:")
    for r in reg_results:
        print(f"   - {r['regime']}: exponent = {r['exponent']:.4f}")
    
    print(f"\n3. MOND nu(x):")
    print(f"   - See fig21_mond_nux.png for visual comparison")
    
    return res_results, reg_results, nux_results


if __name__ == '__main__':
    res_results, reg_results, nux_results = main()
