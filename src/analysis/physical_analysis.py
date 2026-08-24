"""
Physical Analysis of RAR Exponent Variation
============================================
1. DM fraction model
2. Baryonic surface density
3. Bulge-to-disk ratio
4. TF residual connection
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy import stats
import sys
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.data.load_sparc import parse_mass_models, compute_derived_quantities

A0 = 1.2e-10


def compute_per_galaxy_data(df):
    """Compute per-galaxy exponents and physical parameters."""
    df_ml = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)
    
    results = []
    for gal_id in df_ml['ID'].unique():
        gal = df_ml[df_ml['ID'] == gal_id]
        mask = (gal['g_bar'] > 1e-13) & (gal['g_obs'] > 1e-13)
        gal = gal[mask]
        
        if len(gal) < 15:
            continue
        
        log_g_bar = np.log10(gal['g_bar'].values)
        log_g_obs = np.log10(gal['g_obs'].values)
        
        A = np.vstack([log_g_bar, np.ones_like(log_g_bar)]).T
        coeffs, residuals, _, _ = np.linalg.lstsq(A, log_g_obs, rcond=None)
        
        exponent = coeffs[0]
        ss_res = np.sum(residuals)
        ss_tot = np.sum((log_g_obs - np.mean(log_g_obs))**2)
        r2 = 1 - ss_res / ss_tot
        
        # Physical parameters
        vflat = gal['Vobs'].max()
        vbar_max = gal['Vbar'].max()
        vdm_max = gal['Vdm'].max() if gal['Vdm'].notna().any() else 0
        
        # DM fraction (at maximum radius)
        vdm_at_maxR = gal['Vdm'].iloc[-1] if gal['Vdm'].notna().any() else 0
        vobs_at_maxR = gal['Vobs'].iloc[-1]
        f_dm = vdm_at_maxR / vobs_at_maxR if vobs_at_maxR > 0 else 0
        
        # Mean DM fraction
        f_dm_mean = np.mean(gal['Vdm'] / gal['Vobs']) if gal['Vdm'].notna().any() else 0
        
        # Surface brightness (baryonic surface density proxy)
        sb_disk = gal['SBdisk'].iloc[0]
        sb_bul = gal['SBbul'].iloc[0]
        
        # Baryonic surface density (proportional to SB * M/L)
        sigma_bar = sb_disk * 0.47 + sb_bul * 1.04
        
        # Bulge-to-disk ratio (in velocity squared)
        vbul_max = gal['Vbul'].max()
        vdisk_max = gal['Vdisk'].max()
        bd_ratio = vbul_max**2 / (vdisk_max**2 + 1e-10)
        
        # Gas fraction
        gas_frac = np.mean(gal['Vgas']**2) / np.mean(gal['Vobs']**2 + 1e-10)
        
        # TF residual
        # TF: M_bar ∝ Vflat^alpha, alpha ≈ 3.5 (baryonic)
        # log(M_bar) = alpha * log(Vflat) + const
        # We use Vbar_max as mass proxy
        log_vflat = np.log10(vflat)
        log_vbar = np.log10(vbar_max + 1e-10)
        # Residual from mean TF relation
        # Simple: residual = log_vbar - 3.5 * log_vflat
        tf_residual = log_vbar - 3.5 * log_vflat
        
        # Distance (environment proxy)
        distance = gal['D'].iloc[0]
        
        results.append({
            'ID': gal_id,
            'exponent': exponent,
            'r2': r2,
            'n_points': len(gal),
            'vflat': vflat,
            'vbar_max': vbar_max,
            'vdm_max': vdm_max,
            'f_dm': f_dm,
            'f_dm_mean': f_dm_mean,
            'sb_disk': sb_disk,
            'sigma_bar': sigma_bar,
            'bd_ratio': bd_ratio,
            'gas_fraction': gas_frac,
            'tf_residual': tf_residual,
            'distance': distance,
        })
    
    results_df = pd.DataFrame(results)
    good = results_df[(results_df['r2'] > 0.3) & (results_df['n_points'] >= 15)]
    
    return results_df, good


def analyze_dm_fraction(good, output_dir):
    """Analysis 1: DM fraction vs exponent."""
    print("=" * 70)
    print("1. DM Fraction Model")
    print("=" * 70)
    
    # Correlation
    r, p = stats.pearsonr(good['f_dm_mean'], good['exponent'])
    print(f"Correlation: exponent vs f_dm_mean: r = {r:.3f}, p = {p:.4f}")
    
    # Linear fit
    z = np.polyfit(good['f_dm_mean'], good['exponent'], 1)
    print(f"Linear fit: exponent = {z[0]:.3f} * f_dm + {z[1]:.3f}")
    
    # Physical interpretation
    print(f"\nPhysical interpretation:")
    print(f"  f_dm = 0 (no DM): exponent ≈ {z[1]:.2f} (Newton = 1.0)")
    print(f"  f_dm = 1 (all DM): exponent ≈ {z[0]+z[1]:.2f} (MOND = 0.5)")
    
    # Plot
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(good['f_dm_mean'], good['exponent'], alpha=0.6, s=30, c='blue')
    
    x_sorted = np.sort(good['f_dm_mean'])
    ax.plot(x_sorted, np.poly1d(z)(x_sorted), 'r--', lw=2)
    
    ax.axhline(y=0.5, color='orange', linestyle=':', label='MOND (0.5)')
    ax.axhline(y=1.0, color='purple', linestyle=':', label='Newton (1.0)')
    ax.axhline(y=0.664, color='black', linestyle='--', label='Global (0.664)')
    
    ax.set_xlabel('DM Fraction (f_dm = Vdm/Vobs)')
    ax.set_ylabel('RAR Exponent')
    ax.set_title(f'DM Fraction vs Exponent (r = {r:.3f}, p = {p:.4f})')
    ax.legend()
    
    plt.tight_layout()
    fig_path = Path(output_dir) / 'figures' / 'fig13_dm_fraction.png'
    plt.savefig(fig_path, dpi=150)
    print(f"Saved: {fig_path}")
    plt.close()
    
    return r, p, z


def analyze_surface_density(good, output_dir):
    """Analysis 2: Baryonic surface density vs exponent."""
    print("\n" + "=" * 70)
    print("2. Baryonic Surface Density")
    print("=" * 70)
    
    log_sigma = np.log10(good['sigma_bar'] + 1)
    
    r, p = stats.pearsonr(log_sigma, good['exponent'])
    print(f"Correlation: exponent vs log(Sigma_bar): r = {r:.3f}, p = {p:.4f}")
    
    z = np.polyfit(log_sigma, good['exponent'], 1)
    print(f"Linear fit: exponent = {z[0]:.3f} * log(Sigma) + {z[1]:.3f}")
    
    # Plot
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(log_sigma, good['exponent'], alpha=0.6, s=30, c='green')
    
    x_sorted = np.sort(log_sigma)
    ax.plot(x_sorted, np.poly1d(z)(x_sorted), 'r--', lw=2)
    
    ax.axhline(y=0.5, color='orange', linestyle=':', label='MOND')
    ax.axhline(y=1.0, color='purple', linestyle=':', label='Newton')
    
    ax.set_xlabel('log(Baryonic Surface Density) [L_sun/pc^2]')
    ax.set_ylabel('RAR Exponent')
    ax.set_title(f'Surface Density vs Exponent (r = {r:.3f}, p = {p:.4f})')
    ax.legend()
    
    plt.tight_layout()
    fig_path = Path(output_dir) / 'figures' / 'fig14_surface_density.png'
    plt.savefig(fig_path, dpi=150)
    print(f"Saved: {fig_path}")
    plt.close()
    
    return r, p, z


def analyze_bd_ratio(good, output_dir):
    """Analysis 3: Bulge-to-disk ratio vs exponent."""
    print("\n" + "=" * 70)
    print("3. Bulge-to-Disk Ratio")
    print("=" * 70)
    
    log_bd = np.log10(good['bd_ratio'] + 1e-10)
    
    r, p = stats.pearsonr(log_bd, good['exponent'])
    print(f"Correlation: exponent vs log(B/D): r = {r:.3f}, p = {p:.4f}")
    
    # Split by B/D
    disk_dominated = good[good['bd_ratio'] < 0.3]
    bulge_dominated = good[good['bd_ratio'] >= 0.3]
    
    print(f"\nDisk-dominated (B/D < 0.3): {len(disk_dominated)} galaxies")
    print(f"  Mean exponent: {disk_dominated['exponent'].mean():.3f}")
    print(f"Bulge-dominated (B/D >= 0.3): {len(bulge_dominated)} galaxies")
    print(f"  Mean exponent: {bulge_dominated['exponent'].mean():.3f}")
    
    if len(disk_dominated) > 5 and len(bulge_dominated) > 5:
        t_stat, p_val = stats.ttest_ind(disk_dominated['exponent'], bulge_dominated['exponent'])
        print(f"T-test: t = {t_stat:.3f}, p = {p_val:.4f}")
    
    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    ax = axes[0]
    ax.scatter(log_bd, good['exponent'], alpha=0.6, s=30, c='purple')
    ax.axhline(y=0.5, color='orange', linestyle=':', label='MOND')
    ax.axhline(y=1.0, color='purple', linestyle=':', label='Newton')
    ax.set_xlabel('log(Bulge/Disk Ratio)')
    ax.set_ylabel('RAR Exponent')
    ax.set_title(f'B/D vs Exponent (r = {r:.3f}, p = {p:.4f})')
    ax.legend()
    
    ax = axes[1]
    if len(disk_dominated) > 0 and len(bulge_dominated) > 0:
        ax.hist(disk_dominated['exponent'], bins=15, alpha=0.5, label=f'Disk-dominated (n={len(disk_dominated)})')
        ax.hist(bulge_dominated['exponent'], bins=15, alpha=0.5, label=f'Bulge-dominated (n={len(bulge_dominated)})')
    ax.axvline(x=0.5, color='orange', linestyle=':', label='MOND')
    ax.axvline(x=1.0, color='purple', linestyle=':', label='Newton')
    ax.set_xlabel('RAR Exponent')
    ax.set_ylabel('N galaxies')
    ax.set_title('Exponent by Morphology')
    ax.legend(fontsize=8)
    
    plt.tight_layout()
    fig_path = Path(output_dir) / 'figures' / 'fig15_bd_ratio.png'
    plt.savefig(fig_path, dpi=150)
    print(f"Saved: {fig_path}")
    plt.close()
    
    return r, p


def analyze_tf_residual(good, output_dir):
    """Analysis 4: TF residual vs exponent."""
    print("\n" + "=" * 70)
    print("4. TF Residual Connection")
    print("=" * 70)
    
    r, p = stats.pearsonr(good['tf_residual'], good['exponent'])
    print(f"Correlation: exponent vs TF_residual: r = {r:.3f}, p = {p:.4f}")
    
    z = np.polyfit(good['tf_residual'], good['exponent'], 1)
    print(f"Linear fit: exponent = {z[0]:.3f} * TF_res + {z[1]:.3f}")
    
    # Plot
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(good['tf_residual'], good['exponent'], alpha=0.6, s=30, c='red')
    
    x_sorted = np.sort(good['tf_residual'])
    ax.plot(x_sorted, np.poly1d(z)(x_sorted), 'r--', lw=2)
    
    ax.axhline(y=0.5, color='orange', linestyle=':', label='MOND')
    ax.axhline(y=1.0, color='purple', linestyle=':', label='Newton')
    ax.axvline(x=0, color='gray', linestyle='-', alpha=0.5)
    
    ax.set_xlabel('TF Residual')
    ax.set_ylabel('RAR Exponent')
    ax.set_title(f'TF Residual vs Exponent (r = {r:.3f}, p = {p:.4f})')
    ax.legend()
    
    plt.tight_layout()
    fig_path = Path(output_dir) / 'figures' / 'fig16_tf_residual.png'
    plt.savefig(fig_path, dpi=150)
    print(f"Saved: {fig_path}")
    plt.close()
    
    return r, p, z


def main():
    base_dir = Path(__file__).parent.parent.parent
    data_path = base_dir / 'data' / 'sparc' / 'MassModels_Lelli2016c.mrt'
    output_dir = base_dir / 'output'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("Loading SPARC data...")
    df = parse_mass_models(str(data_path))
    
    # Compute per-galaxy data
    all_gal, good = compute_per_galaxy_data(df)
    print(f"\nQuality-filtered galaxies: {len(good)}/{len(all_gal)}")
    
    # 1. DM fraction
    r1, p1, z1 = analyze_dm_fraction(good, output_dir)
    
    # 2. Surface density
    r2, p2, z2 = analyze_surface_density(good, output_dir)
    
    # 3. Bulge-to-disk
    r3, p3 = analyze_bd_ratio(good, output_dir)
    
    # 4. TF residual
    r4, p4, z4 = analyze_tf_residual(good, output_dir)
    
    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY: Physical Analysis of RAR Exponent Variation")
    print("=" * 70)
    
    analyses = [
        ('DM Fraction', r1, p1),
        ('Surface Density', r2, p2),
        ('Bulge/Disk Ratio', r3, p3),
        ('TF Residual', r4, p4),
    ]
    
    print(f"\n{'Analysis':<20} {'r':<10} {'p':<10} {'Significant?':<15}")
    print("-" * 55)
    
    for name, r_val, p_val in analyses:
        sig = 'YES' if p_val < 0.05 else 'NO'
        print(f"{name:<20} {r_val:<10.3f} {p_val:<10.4f} {sig:<15}")
    
    # Conclusion
    print(f"\nConclusion:")
    sig_count = sum(1 for _, _, p in analyses if p < 0.05)
    print(f"  {sig_count}/4 analyses show significant correlation with exponent")
    
    if sig_count >= 2:
        print("  RAR exponent variation is physically meaningful!")
    else:
        print("  RAR exponent variation may be dominated by measurement error")
    
    # Save
    import json
    
    def convert(obj):
        if isinstance(obj, (np.ndarray,)):
            return obj.tolist()
        if isinstance(obj, (np.floating,)):
            return float(obj)
        return obj
    
    summary = {
        'dm_fraction': {'r': convert(r1), 'p': convert(p1), 'slope': convert(z1[0])},
        'surface_density': {'r': convert(r2), 'p': convert(p2), 'slope': convert(z2[0])},
        'bd_ratio': {'r': convert(r3), 'p': convert(p3)},
        'tf_residual': {'r': convert(r4), 'p': convert(p4), 'slope': convert(z4[0])},
        'conclusion': f"{sig_count}/4 significant",
    }
    
    with open(output_dir / 'physical_analysis_results.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\nResults saved to {output_dir / 'physical_analysis_results.json'}")
    
    return good


if __name__ == '__main__':
    good = main()
