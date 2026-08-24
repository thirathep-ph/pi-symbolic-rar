"""
RAR + Tully-Fisher Connection + Per-Galaxy Physics
====================================================
1. Derive Tully-Fisher slope from RAR exponent
2. Compare with observed Tully-Fisher
3. Per-galaxy exponent vs galaxy properties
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


# ============================================================
# 1. RAR → TULLY-FISHER DERIVATION
# ============================================================

def derive_tully_fisher_from_rar():
    """Derive Tully-Fisher slope from RAR exponent."""
    print("=" * 70)
    print("1. RAR → Tully-Fisher Derivation")
    print("=" * 70)
    
    # RAR: g_obs = a * g_bar^b
    # where b = 0.664 (exponent)
    b = 0.664
    
    # g_obs = Vobs^2 / R
    # g_bar = Vbar^2 / R
    # 
    # Vobs^2 / R ∝ (Vbar^2 / R)^b
    # Vobs^2 ∝ R^(1-b) * Vbar^(2b)
    # 
    # At optical radius (R = R_opt):
    # Vobs ∝ Vbar^b
    # 
    # Tully-Fisher: M_bar ∝ Vflat^alpha
    # where alpha = 2/b (from RAR)
    
    alpha_rar = 2.0 / b
    alpha_tf_observed = 3.5  # McGaugh+2000
    
    print(f"RAR exponent: b = {b:.3f}")
    print(f"Derived TF slope from RAR: alpha_RAR = 2/b = {alpha_rar:.2f}")
    print(f"Observed TF slope (baryonic): alpha_TF = {alpha_tf_observed:.1f}")
    print(f"Difference: {abs(alpha_rar - alpha_tf_observed):.2f}")
    print()
    
    if abs(alpha_rar - alpha_tf_observed) > 0.5:
        print("--> TENSION: RAR-derived TF slope differs from observed!")
        print(f"    RAR predicts M ∝ V^{alpha_rar:.1f}")
        print(f"    Observed TF: M ∝ V^{alpha_tf_observed:.1f}")
    else:
        print("--> Consistent with observed TF")
    
    print()
    print("Physical interpretation:")
    print(f"  If RAR exponent = 2/3: alpha_RAR = 3.0")
    print(f"  If RAR exponent = 0.5 (MOND): alpha_RAR = 4.0")
    print(f"  If RAR exponent = 1.0 (Newton): alpha_RAR = 2.0")
    print(f"  Observed TF: alpha_TF ≈ 3.5")
    print()
    print("  MOND (b=0.5) gives alpha=4.0 — close to observed 3.5")
    print("  Our RAR (b=0.664) gives alpha=3.0 — lower than observed")
    print("  --> MOND is more consistent with TF than our RAR!")
    
    return {
        'rar_exponent': b,
        'rar_derived_tf_slope': alpha_rar,
        'observed_tf_slope': alpha_tf_observed,
        'tension': abs(alpha_rar - alpha_tf_observed) > 0.5,
    }


def compute_tf_from_sparc(df):
    """Compute Tully-Fisher relation directly from SPARC."""
    print("\n" + "=" * 70)
    print("2. Tully-Fisher from SPARC Data")
    print("=" * 70)
    
    df_ml = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)
    
    # For each galaxy, get Vflat and M_bar
    tf_data = []
    
    for gal_id in df_ml['ID'].unique():
        gal = df_ml[df_ml['ID'] == gal_id]
        
        # Vflat = maximum Vobs (proxy)
        vflat = gal['Vobs'].max()
        
        # Baryonic mass proxy: M_bar ∝ Vbar^2 * R at outermost point
        # Actually, use total baryonic velocity
        vbar_max = gal['Vbar'].max()
        
        # Surface brightness as mass proxy
        sb_disk = gal['SBdisk'].iloc[0]
        
        tf_data.append({
            'ID': gal_id,
            'vflat': vflat,
            'vbar_max': vbar_max,
            'sb_disk': sb_disk,
        })
    
    tf_df = pd.DataFrame(tf_data)
    
    # Fit TF: log(M) = alpha * log(V) + const
    # Using Vbar_max as mass proxy
    log_v = np.log10(tf_df['vflat'])
    log_m = np.log10(tf_df['vbar_max'])
    
    A = np.vstack([log_v, np.ones_like(log_v)]).T
    coeffs, _, _, _ = np.linalg.lstsq(A, log_m, rcond=None)
    
    alpha_sparc = coeffs[0]
    
    print(f"SPARC TF slope (Vbar_max vs Vflat): alpha = {alpha_sparc:.2f}")
    print(f"RAR-derived TF slope: alpha_RAR = {2/0.664:.2f}")
    print(f"Observed TF slope (literature): alpha_TF ≈ 3.5")
    print()
    
    if abs(alpha_sparc - 2/0.664) < 0.5:
        print("SPARC TF consistent with RAR prediction")
    else:
        print(f"SPARC TF ({alpha_sparc:.1f}) differs from RAR prediction ({2/0.664:.1f})")
    
    return tf_df, alpha_sparc


# ============================================================
# 3. PER-GALAXY PHYSICS
# ============================================================

def per_galaxy_physics(df, output_dir):
    """Analyze per-galaxy exponent vs galaxy properties."""
    print("\n" + "=" * 70)
    print("3. Per-Galaxy Physics")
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
        
        A = np.vstack([log_g_bar, np.ones_like(log_g_bar)]).T
        coeffs, residuals, _, _ = np.linalg.lstsq(A, log_g_obs, rcond=None)
        
        slope = coeffs[0]
        ss_res = np.sum(residuals)
        ss_tot = np.sum((log_g_obs - np.mean(log_g_obs))**2)
        r2 = 1 - ss_res / ss_tot
        
        # Galaxy properties
        vflat = gal['Vobs'].max()
        r_opt = gal['R'].iloc[len(gal)//2]  # median radius
        sb_disk = gal['SBdisk'].iloc[0]
        gas_frac = np.mean(gal['Vgas']**2) / np.mean(gal['Vobs']**2 + 1e-10)
        vdisk_max = gal['Vdisk'].max()
        
        results.append({
            'ID': gal_id,
            'exponent': slope,
            'r2': r2,
            'n_points': len(gal),
            'vflat': vflat,
            'r_opt': r_opt,
            'sb_disk': sb_disk,
            'gas_fraction': gas_frac,
            'vdisk_max': vdisk_max,
        })
    
    results_df = pd.DataFrame(results)
    
    # Quality filter
    good = results_df[(results_df['r2'] > 0.3) & (results_df['n_points'] >= 15)]
    
    print(f"Galaxies with good fit: {len(good)}/{len(results_df)}")
    print()
    
    # Correlations
    print("Correlations with exponent:")
    for prop in ['vflat', 'r_opt', 'sb_disk', 'gas_fraction', 'vdisk_max']:
        corr = good['exponent'].corr(good[prop])
        p_val = stats.pearsonr(good['exponent'], good[prop])[1]
        print(f"  exponent vs {prop}: r = {corr:.3f}, p = {p_val:.4f}")
    
    # Plot
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    props = ['vflat', 'r_opt', 'sb_disk', 'gas_fraction', 'vdisk_max']
    titles = ['Vflat', 'R_opt', 'SB_disk', 'Gas Fraction', 'Vdisk_max']
    
    for i, (prop, title) in enumerate(zip(props, titles)):
        ax = axes[i//3, i%3]
        ax.scatter(good[prop], good['exponent'], alpha=0.6, s=30)
        
        # Linear fit
        z = np.polyfit(good[prop], good['exponent'], 1)
        p = np.poly1d(z)
        x_sorted = np.sort(good[prop])
        ax.plot(x_sorted, p(x_sorted), 'r--', alpha=0.7)
        
        corr = good['exponent'].corr(good[prop])
        ax.set_xlabel(title)
        ax.set_ylabel('RAR Exponent')
        ax.set_title(f'r = {corr:.3f}')
    
    # Exponent histogram
    ax = axes[1, 2]
    ax.hist(good['exponent'], bins=20, alpha=0.7, edgecolor='black')
    ax.axvline(x=0.664, color='red', linestyle='--', label='Global (0.664)')
    ax.axvline(x=0.5, color='orange', linestyle=':', label='MOND')
    ax.axvline(x=1.0, color='purple', linestyle=':', label='Newton')
    ax.set_xlabel('RAR Exponent')
    ax.set_ylabel('N galaxies')
    ax.set_title(f'Exponent Distribution (n={len(good)})')
    ax.legend(fontsize=8)
    
    plt.tight_layout()
    fig_path = Path(output_dir) / 'figures' / 'fig10_rar_tf_pergalaxy.png'
    plt.savefig(fig_path, dpi=150)
    print(f"\nSaved: {fig_path}")
    plt.close()
    
    return results_df, good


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
    
    # 1. RAR → TF derivation
    tf_derived = derive_tully_fisher_from_rar()
    
    # 2. TF from SPARC
    tf_df, alpha_sparc = compute_tf_from_sparc(df)
    
    # 3. Per-galaxy physics
    results_df, good = per_galaxy_physics(df, output_dir)
    
    # Save
    import json
    
    def convert(obj):
        if isinstance(obj, (np.ndarray,)):
            return obj.tolist()
        if isinstance(obj, (np.floating,)):
            return float(obj)
        return obj
    
    summary = {
        'rar_tf': {
            'rar_exponent': tf_derived['rar_exponent'],
            'rar_derived_tf_slope': tf_derived['rar_derived_tf_slope'],
            'observed_tf_slope': tf_derived['observed_tf_slope'],
            'tension': tf_derived['tension'],
            'sparc_tf_slope': convert(alpha_sparc),
        },
        'per_galaxy': {
            'n_good': len(good),
            'mean_exponent': convert(good['exponent'].mean()),
            'std_exponent': convert(good['exponent'].std()),
            'correlations': {
                prop: {
                    'r': convert(good['exponent'].corr(good[prop])),
                    'p': convert(stats.pearsonr(good['exponent'], good[prop])[1]),
                }
                for prop in ['vflat', 'r_opt', 'sb_disk', 'gas_fraction', 'vdisk_max']
            },
        },
    }
    
    with open(output_dir / 'rar_tf_analysis_results.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\nResults saved to {output_dir / 'rar_tf_analysis_results.json'}")
    
    return tf_derived, results_df


if __name__ == '__main__':
    tf_derived, results_df = main()
