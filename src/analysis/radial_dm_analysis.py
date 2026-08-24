"""
Radial RAR Profile + RAR vs DM Profile Correlation
====================================================
1. Radial RAR: does exponent change with radius?
2. RAR vs DM profile: does exponent correlate with DM profile type?
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy import stats
from scipy.optimize import curve_fit
import sys
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.data.load_sparc import parse_mass_models, compute_derived_quantities

A0 = 1.2e-10


# ============================================================
# 1. RADIAL RAR PROFILE
# ============================================================

def radial_rar_profile(df, output_dir):
    """Analyze RAR exponent as function of radius."""
    print("=" * 70)
    print("1. Radial RAR Profile")
    print("=" * 70)
    
    df_ml = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)
    
    # For each galaxy, split into radial bins
    all_inner = []
    all_mid = []
    all_outer = []
    
    for gal_id in df_ml['ID'].unique():
        gal = df_ml[df_ml['ID'] == gal_id].sort_values('R')
        mask = (gal['g_bar'] > 1e-13) & (gal['g_obs'] > 1e-13)
        gal = gal[mask]
        
        if len(gal) < 9:  # Need at least 3 per bin
            continue
        
        n_per_bin = len(gal) // 3
        if n_per_bin < 3:
            continue
        
        inner = gal.iloc[:n_per_bin]
        mid = gal.iloc[n_per_bin:2*n_per_bin]
        outer = gal.iloc[2*n_per_bin:]
        
        for region_name, region_data in [('inner', inner), ('mid', mid), ('outer', outer)]:
            if len(region_data) < 3:
                continue
            
            log_g_bar = np.log10(region_data['g_bar'].values)
            log_g_obs = np.log10(region_data['g_obs'].values)
            
            A = np.vstack([log_g_bar, np.ones_like(log_g_bar)]).T
            coeffs, residuals, _, _ = np.linalg.lstsq(A, log_g_obs, rcond=None)
            
            result = {
                'ID': gal_id,
                'region': region_name,
                'exponent': coeffs[0],
                'n_points': len(region_data),
                'mean_R': region_data['R'].mean(),
            }
            
            if region_name == 'inner':
                all_inner.append(result)
            elif region_name == 'mid':
                all_mid.append(result)
            else:
                all_outer.append(result)
    
    inner_df = pd.DataFrame(all_inner)
    mid_df = pd.DataFrame(all_mid)
    outer_df = pd.DataFrame(all_outer)
    
    print(f"Inner regions: {len(inner_df)} galaxies, mean exp = {inner_df['exponent'].mean():.3f} +/- {inner_df['exponent'].std():.3f}")
    print(f"Mid regions:   {len(mid_df)} galaxies, mean exp = {mid_df['exponent'].mean():.3f} +/- {mid_df['exponent'].std():.3f}")
    print(f"Outer regions: {len(outer_df)} galaxies, mean exp = {outer_df['exponent'].mean():.3f} +/- {outer_df['exponent'].std():.3f}")
    
    # Paired test: inner vs outer
    merged = inner_df.merge(outer_df, on='ID', suffixes=('_inner', '_outer'))
    if len(merged) > 5:
        t_stat, p_val = stats.ttest_rel(merged['exponent_inner'], merged['exponent_outer'])
        print(f"\nPaired t-test (inner vs outer): t = {t_stat:.3f}, p = {p_val:.4f}")
        
        if p_val < 0.05:
            print("--> SIGNIFICANT: RAR exponent changes with radius!")
        else:
            print("--> NOT significant: RAR exponent is constant with radius")
    
    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # Histograms
    ax = axes[0]
    ax.hist(inner_df['exponent'], bins=15, alpha=0.5, label=f'Inner (mean={inner_df["exponent"].mean():.2f})')
    ax.hist(mid_df['exponent'], bins=15, alpha=0.5, label=f'Mid (mean={mid_df["exponent"].mean():.2f})')
    ax.hist(outer_df['exponent'], bins=15, alpha=0.5, label=f'Outer (mean={outer_df["exponent"].mean():.2f})')
    ax.axvline(x=0.5, color='orange', linestyle=':', label='MOND')
    ax.axvline(x=0.664, color='black', linestyle='--', label='Global')
    ax.axvline(x=1.0, color='purple', linestyle=':', label='Newton')
    ax.set_xlabel('RAR Exponent')
    ax.set_ylabel('N galaxies')
    ax.set_title('Radial RAR Profile')
    ax.legend(fontsize=8)
    
    # Inner vs Outer scatter
    ax = axes[1]
    if len(merged) > 5:
        ax.scatter(merged['exponent_inner'], merged['exponent_outer'], alpha=0.6, s=30)
        min_val = min(merged['exponent_inner'].min(), merged['exponent_outer'].min())
        max_val = max(merged['exponent_inner'].max(), merged['exponent_outer'].max())
        ax.plot([min_val, max_val], [min_val, max_val], 'k--', lw=1, label='y=x')
        ax.set_xlabel('Inner Exponent')
        ax.set_ylabel('Outer Exponent')
        ax.set_title(f'Inner vs Outer (p={p_val:.4f})')
        ax.legend()
    
    # Exponent vs mean radius
    ax = axes[2]
    all_regions = pd.concat([inner_df, mid_df, outer_df])
    for region, color in [('inner', 'blue'), ('mid', 'green'), ('outer', 'red')]:
        region_data = all_regions[all_regions['region'] == region]
        ax.scatter(region_data['mean_R'], region_data['exponent'], 
                  c=color, alpha=0.5, s=20, label=region)
    ax.set_xlabel('Mean Radius (kpc)')
    ax.set_ylabel('RAR Exponent')
    ax.set_title('Exponent vs Radius')
    ax.legend()
    
    plt.tight_layout()
    fig_path = Path(output_dir) / 'figures' / 'fig17_radial_rar.png'
    plt.savefig(fig_path, dpi=150)
    print(f"\nSaved: {fig_path}")
    plt.close()
    
    return inner_df, mid_df, outer_df, merged


# ============================================================
# 2. RAR vs DM PROFILE CORRELATION
# ============================================================

def compute_dm_profile_params(df):
    """Compute DM profile parameters for each galaxy."""
    df_ml = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)
    mask = df_ml['Vdm'].notna() & (df_ml['Vdm'] > 0)
    df_dm = df_ml[mask]
    
    def nfw_vcirc(R, V200, c, R200=200):
        x = R / R200
        term = np.log(1 + c * x) - (c * x) / (1 + c * x)
        denom = x * (np.log(1 + c) - c / (1 + c))
        denom = np.maximum(denom, 1e-10)
        return V200 * np.sqrt(term / denom)
    
    def burkert_vcirc(R, V0, R0):
        x = R / R0
        term = np.log(1 + x) - np.arctan(x) + 0.5 * np.log(1 + x**2)
        return V0 * np.sqrt(term / np.maximum(x, 1e-10))
    
    results = []
    for gal_id in df_dm['ID'].unique():
        gal = df_dm[df_dm['ID'] == gal_id].sort_values('R')
        R = gal['R'].values
        Vdm = gal['Vdm'].values
        
        if len(R) < 5:
            continue
        
        # NFW fit
        nfw_rms = np.nan
        nfw_c = np.nan
        try:
            popt, _ = curve_fit(
                lambda R, V200, c: nfw_vcirc(R, V200, c, R200=200),
                R, Vdm, p0=[np.max(Vdm), 5],
                bounds=([10, 1], [500, 50]), maxfev=5000)
            nfw_c = popt[1]
            nfw_rms = np.sqrt(np.mean((nfw_vcirc(R, *popt, R200=200) - Vdm)**2))
        except:
            pass
        
        # Burkert fit
        burk_rms = np.nan
        burk_R0 = np.nan
        try:
            popt, _ = curve_fit(
                burkert_vcirc, R, Vdm,
                p0=[np.max(Vdm), np.max(R)/2],
                bounds=([10, 0.1], [500, 100]), maxfev=5000)
            burk_R0 = popt[1]
            burk_rms = np.sqrt(np.mean((burkert_vcirc(R, *popt) - Vdm)**2))
        except:
            pass
        
        # Best profile
        if not np.isnan(nfw_rms) and not np.isnan(burk_rms):
            best = 'NFW' if nfw_rms < burk_rms else 'Burkert'
        elif not np.isnan(nfw_rms):
            best = 'NFW'
        elif not np.isnan(burk_rms):
            best = 'Burkert'
        else:
            best = 'none'
        
        results.append({
            'ID': gal_id,
            'nfw_c': nfw_c,
            'nfw_rms': nfw_rms,
            'burk_R0': burk_R0,
            'burk_rms': burk_rms,
            'best_profile': best,
        })
    
    return pd.DataFrame(results)


def rar_vs_dm_profile(good, dm_params, output_dir):
    """Correlate RAR exponent with DM profile parameters."""
    print("\n" + "=" * 70)
    print("2. RAR vs DM Profile Correlation")
    print("=" * 70)
    
    # Merge
    merged = good.merge(dm_params, on='ID', how='inner')
    print(f"Merged galaxies: {len(merged)}")
    
    # 1. Exponent vs best profile
    print(f"\nExponent by best DM profile:")
    for profile in ['NFW', 'Burkert']:
        data = merged[merged['best_profile'] == profile]['exponent']
        if len(data) > 0:
            print(f"  {profile}: mean exp = {data.mean():.3f} +/- {data.std():.3f} (n={len(data)})")
    
    # T-test
    nfw_exp = merged[merged['best_profile'] == 'NFW']['exponent']
    burk_exp = merged[merged['best_profile'] == 'Burkert']['exponent']
    if len(nfw_exp) > 3 and len(burk_exp) > 3:
        t_stat, p_val = stats.ttest_ind(nfw_exp, burk_exp)
        print(f"\nNFW vs Burkert exponent: t = {t_stat:.3f}, p = {p_val:.4f}")
    
    # 2. Exponent vs NFW concentration
    valid_nfw = merged[merged['nfw_c'].notna() & (merged['nfw_c'] > 0) & (merged['nfw_c'] < 50)]
    if len(valid_nfw) > 5:
        r_c, p_c = stats.pearsonr(valid_nfw['nfw_c'], valid_nfw['exponent'])
        print(f"\nExponent vs NFW concentration (c): r = {r_c:.3f}, p = {p_c:.4f}")
    
    # 3. Exponent vs Burkert core radius
    valid_burk = merged[merged['burk_R0'].notna() & (merged['burk_R0'] > 0)]
    if len(valid_burk) > 5:
        r_r0, p_r0 = stats.pearsonr(valid_burk['burk_R0'], valid_burk['exponent'])
        print(f"Exponent vs Burkert core radius (R0): r = {r_r0:.3f}, p = {p_r0:.4f}")
    
    # Plot
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # 1. Exponent by profile type
    ax = axes[0, 0]
    for profile, color in [('NFW', 'red'), ('Burkert', 'blue')]:
        data = merged[merged['best_profile'] == profile]['exponent']
        if len(data) > 0:
            ax.hist(data, bins=15, alpha=0.5, color=color, 
                   label=f"{profile} (n={len(data)}, mean={data.mean():.2f})")
    ax.axvline(x=0.5, color='orange', linestyle=':', label='MOND')
    ax.axvline(x=0.664, color='black', linestyle='--', label='Global')
    ax.axvline(x=1.0, color='purple', linestyle=':', label='Newton')
    ax.set_xlabel('RAR Exponent')
    ax.set_ylabel('N galaxies')
    ax.set_title('Exponent by DM Profile Type')
    ax.legend(fontsize=8)
    
    # 2. Exponent vs NFW concentration
    ax = axes[0, 1]
    if len(valid_nfw) > 5:
        ax.scatter(valid_nfw['nfw_c'], valid_nfw['exponent'], alpha=0.6, s=30, c='red')
        z = np.polyfit(valid_nfw['nfw_c'], valid_nfw['exponent'], 1)
        x_sorted = np.sort(valid_nfw['nfw_c'])
        ax.plot(x_sorted, np.poly1d(z)(x_sorted), 'k--')
        ax.set_title(f'Exponent vs NFW c (r={r_c:.3f}, p={p_c:.4f})')
    ax.set_xlabel('NFW Concentration (c)')
    ax.set_ylabel('RAR Exponent')
    
    # 3. Exponent vs Burkert core radius
    ax = axes[1, 0]
    if len(valid_burk) > 5:
        ax.scatter(valid_burk['burk_R0'], valid_burk['exponent'], alpha=0.6, s=30, c='blue')
        z = np.polyfit(valid_burk['burk_R0'], valid_burk['exponent'], 1)
        x_sorted = np.sort(valid_burk['burk_R0'])
        ax.plot(x_sorted, np.poly1d(z)(x_sorted), 'k--')
        ax.set_title(f'Exponent vs Burkert R0 (r={r_r0:.3f}, p={p_r0:.4f})')
    ax.set_xlabel('Burkert Core Radius R0 (kpc)')
    ax.set_ylabel('RAR Exponent')
    
    # 4. Summary
    ax = axes[1, 1]
    summary_text = "RAR vs DM Profile:\n"
    if len(nfw_exp) > 3 and len(burk_exp) > 3:
        summary_text += f"NFW mean exp: {nfw_exp.mean():.3f}\n"
        summary_text += f"Burkert mean exp: {burk_exp.mean():.3f}\n"
        summary_text += f"T-test p = {p_val:.4f}\n"
    if len(valid_nfw) > 5:
        summary_text += f"\nExp vs NFW c: r={r_c:.3f}\n"
    if len(valid_burk) > 5:
        summary_text += f"Exp vs Burk R0: r={r_r0:.3f}"
    ax.text(0.1, 0.9, summary_text, transform=ax.transAxes, fontsize=12,
            verticalalignment='top', fontfamily='monospace')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    ax.set_title('Summary')
    
    plt.tight_layout()
    fig_path = Path(output_dir) / 'figures' / 'fig18_rar_vs_dm.png'
    plt.savefig(fig_path, dpi=150)
    print(f"\nSaved: {fig_path}")
    plt.close()
    
    return merged


def main():
    base_dir = Path(__file__).parent.parent.parent
    data_path = base_dir / 'data' / 'sparc' / 'MassModels_Lelli2016c.mrt'
    output_dir = base_dir / 'output'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("Loading SPARC data...")
    df = parse_mass_models(str(data_path))
    
    # 1. Radial RAR
    inner_df, mid_df, outer_df, merged_radial = radial_rar_profile(df, output_dir)
    
    # 2. DM profile parameters
    print("\nComputing DM profile parameters...")
    dm_params = compute_dm_profile_params(df)
    print(f"DM profiles computed for {len(dm_params)} galaxies")
    
    # 3. Per-galaxy exponents (from previous analysis)
    from physical_analysis import compute_per_galaxy_data
    all_gal, good = compute_per_galaxy_data(df)
    
    # 4. RAR vs DM profile
    merged = rar_vs_dm_profile(good, dm_params, output_dir)
    
    # Save
    import json
    
    def convert(obj):
        if isinstance(obj, (np.ndarray,)):
            return obj.tolist()
        if isinstance(obj, (np.floating,)):
            return float(obj)
        return obj
    
    summary = {
        'radial_rar': {
            'inner_mean': convert(inner_df['exponent'].mean()),
            'mid_mean': convert(mid_df['exponent'].mean()),
            'outer_mean': convert(outer_df['exponent'].mean()),
        },
        'rar_vs_dm': {
            'n_galaxies': len(merged),
        },
    }
    
    with open(output_dir / 'radial_dm_analysis_results.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\nResults saved to {output_dir / 'radial_dm_analysis_results.json'}")
    
    return merged


if __name__ == '__main__':
    merged = main()
