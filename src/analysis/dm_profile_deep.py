"""
Deep DM Halo Profile Analysis
==============================
- Einasto profile fitting
- SIDM profile fitting
- Per-galaxy profile comparison (NFW vs Burkert vs Einasto vs SIDM)
- Correlation: profile type vs galaxy properties
- BIC ranking per galaxy
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy.optimize import curve_fit
from scipy import stats
from scipy.special import gamma as gamma_func
import sys
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.data.load_sparc import parse_mass_models, compute_derived_quantities

A0 = 1.2e-10


# ============================================================
# DM PROFILE MODELS
# ============================================================

def nfw_vcirc(R, V200, c, R200=200):
    """NFW circular velocity."""
    x = R / R200
    term = np.log(1 + c * x) - (c * x) / (1 + c * x)
    denom = x * (np.log(1 + c) - c / (1 + c))
    denom = np.maximum(denom, 1e-10)
    return V200 * np.sqrt(term / denom)


def burkert_vcirc(R, V0, R0):
    """Burkert circular velocity."""
    x = R / R0
    term = np.log(1 + x) - np.arctan(x) + 0.5 * np.log(1 + x**2)
    return V0 * np.sqrt(term / np.maximum(x, 1e-10))


def einasto_vcirc(R, Vmax, Rmax, n):
    """
    Einasto circular velocity (approximate).
    
    The Einasto profile: rho(r) = rho_s * exp(-2n * ((r/rs)^(1/n) - 1))
    Vc^2(R) = 4piG * integral of rho(r) * r^2 / R
    
    This is an approximation valid for n > 0.5.
    """
    x = R / Rmax
    # Approximate Vc for Einasto profile
    # From Retana-Montenegro+2012
    exponent = - (2 * n / 3) * (x**(1/n) - 1)
    Vc = Vmax * np.sqrt(x) * np.exp(exponent)
    return Vc


def sidm_vcirc(R, V0, R0, alpha=1.0):
    """
    SIDM profile: Burkert-like core with isothermal envelope.
    
    Simple approximation: Burkert + isothermal at large radii.
    Vc^2 = V_burkert^2 + V_isothermal^2 * tanh(R/R0)
    """
    x = R / R0
    # Burkert core
    term_burk = np.log(1 + x) - np.arctan(x) + 0.5 * np.log(1 + x**2)
    Vc_burk = V0 * np.sqrt(term_burk / np.maximum(x, 1e-10))
    
    # Isothermal envelope (tanh transition)
    Vc_iso = V0 * np.sqrt(alpha * np.tanh(x))
    
    # Combined
    Vc = np.sqrt(Vc_burk**2 + Vc_iso**2)
    return Vc


# ============================================================
# PER-GALAXY PROFILE FITTING
# ============================================================

def fit_profiles_to_galaxy(R, Vdm):
    """Fit all profiles to a single galaxy."""
    results = {}
    
    # NFW
    try:
        popt, _ = curve_fit(
            lambda R, V200, c: nfw_vcirc(R, V200, c, R200=200),
            R, Vdm, p0=[np.max(Vdm), 5],
            bounds=([10, 1], [500, 50]), maxfev=5000)
        V_pred = nfw_vcirc(R, *popt, R200=200)
        residuals = Vdm - V_pred
        n_params = 2
        n_data = len(R)
        sigma2 = np.var(residuals)
        log_like = -0.5 * n_data * np.log(2 * np.pi * sigma2) - np.sum(residuals**2) / (2 * sigma2)
        bic = -2 * log_like + n_params * np.log(n_data)
        rms = np.sqrt(np.mean(residuals**2))
        results['NFW'] = {'params': popt, 'rms': rms, 'bic': bic, 'converged': True}
    except:
        results['NFW'] = {'converged': False}
    
    # Burkert
    try:
        popt, _ = curve_fit(
            burkert_vcirc, R, Vdm,
            p0=[np.max(Vdm), np.max(R)/2],
            bounds=([10, 0.1], [500, 100]), maxfev=5000)
        V_pred = burkert_vcirc(R, *popt)
        residuals = Vdm - V_pred
        n_params = 2
        sigma2 = np.var(residuals)
        log_like = -0.5 * n_data * np.log(2 * np.pi * sigma2) - np.sum(residuals**2) / (2 * sigma2)
        bic = -2 * log_like + n_params * np.log(n_data)
        rms = np.sqrt(np.mean(residuals**2))
        results['Burkert'] = {'params': popt, 'rms': rms, 'bic': bic, 'converged': True}
    except:
        results['Burkert'] = {'converged': False}
    
    # Einasto
    try:
        popt, _ = curve_fit(
            einasto_vcirc, R, Vdm,
            p0=[np.max(Vdm), np.max(R)/2, 2.0],
            bounds=([10, 0.1, 0.3], [500, 100, 10]), maxfev=5000)
        V_pred = einasto_vcirc(R, *popt)
        residuals = Vdm - V_pred
        n_params = 3
        sigma2 = np.var(residuals)
        log_like = -0.5 * n_data * np.log(2 * np.pi * sigma2) - np.sum(residuals**2) / (2 * sigma2)
        bic = -2 * log_like + n_params * np.log(n_data)
        rms = np.sqrt(np.mean(residuals**2))
        results['Einasto'] = {'params': popt, 'rms': rms, 'bic': bic, 'converged': True}
    except:
        results['Einasto'] = {'converged': False}
    
    # SIDM
    try:
        popt, _ = curve_fit(
            sidm_vcirc, R, Vdm,
            p0=[np.max(Vdm), np.max(R)/2, 1.0],
            bounds=([10, 0.1, 0.1], [500, 100, 5]), maxfev=5000)
        V_pred = sidm_vcirc(R, *popt)
        residuals = Vdm - V_pred
        n_params = 3
        sigma2 = np.var(residuals)
        log_like = -0.5 * n_data * np.log(2 * np.pi * sigma2) - np.sum(residuals**2) / (2 * sigma2)
        bic = -2 * log_like + n_params * np.log(n_data)
        rms = np.sqrt(np.mean(residuals**2))
        results['SIDM'] = {'params': popt, 'rms': rms, 'bic': bic, 'converged': True}
    except:
        results['SIDM'] = {'converged': False}
    
    return results


def analyze_all_profiles(df, output_dir):
    """Fit all profiles to all galaxies."""
    print("=" * 70)
    print("Deep DM Halo Profile Analysis")
    print("=" * 70)
    
    df_ml = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)
    mask = df_ml['Vdm'].notna() & (df_ml['Vdm'] > 0)
    df_dm = df_ml[mask]
    
    all_results = []
    
    for gal_id in df_dm['ID'].unique():
        gal = df_dm[df_dm['ID'] == gal_id].sort_values('R')
        R = gal['R'].values
        Vdm = gal['Vdm'].values
        
        if len(R) < 5:
            continue
        
        profiles = fit_profiles_to_galaxy(R, Vdm)
        
        row = {'ID': gal_id, 'n_points': len(R)}
        for pname, presult in profiles.items():
            if presult.get('converged', False):
                row[f'{pname}_rms'] = presult['rms']
                row[f'{pname}_bic'] = presult['bic']
                row[f'{pname}_params'] = presult['params']
            else:
                row[f'{pname}_rms'] = np.nan
                row[f'{pname}_bic'] = np.nan
        
        # Best profile
        bics = {p: row.get(f'{p}_bic', np.nan) for p in profiles.keys()}
        valid_bics = {p: b for p, b in bics.items() if np.isfinite(b)}
        if valid_bics:
            row['best_profile'] = min(valid_bics, key=valid_bics.get)
        else:
            row['best_profile'] = 'none'
        
        # Galaxy properties
        row['vflat'] = gal['Vobs'].max()
        row['r_max'] = gal['R'].max()
        row['sb_disk'] = gal['SBdisk'].iloc[0]
        row['gas_fraction'] = np.mean(gal['Vgas']**2) / np.mean(gal['Vobs']**2 + 1e-10)
        
        all_results.append(row)
    
    results_df = pd.DataFrame(all_results)
    
    # Statistics
    print(f"\nAnalyzed {len(results_df)} galaxies")
    print()
    
    # Best profile counts
    best_counts = results_df['best_profile'].value_counts()
    print("Best profile (by BIC):")
    for profile, count in best_counts.items():
        print(f"  {profile}: {count} galaxies ({100*count/len(results_df):.1f}%)")
    
    # Profile comparison
    print(f"\nProfile comparison (mean RMS):")
    for p in ['NFW', 'Burkert', 'Einasto', 'SIDM']:
        col = f'{p}_rms'
        if col in results_df.columns:
            mean_rms = results_df[col].mean()
            median_rms = results_df[col].median()
            print(f"  {p}: mean RMS = {mean_rms:.1f} km/s, median = {median_rms:.1f} km/s")
    
    # Correlation with galaxy properties
    print(f"\nCorrelation: best profile vs galaxy properties:")
    for prop in ['vflat', 'r_max', 'gas_fraction']:
        # ANOVA: does best profile depend on property?
        groups = [results_df[results_df['best_profile'] == p][prop].dropna() 
                  for p in best_counts.index if p != 'none']
        if len(groups) > 1:
            f_stat, p_val = stats.f_oneway(*groups)
            print(f"  {prop} vs best_profile: F = {f_stat:.2f}, p = {p_val:.4f}")
    
    # Einasto index distribution
    if 'Einasto_params' in results_df.columns:
        einasto_n = results_df['Einasto_params'].apply(
            lambda x: x[2] if isinstance(x, np.ndarray) else np.nan)
        print(f"\nEinasto index (n) distribution:")
        print(f"  Mean: {np.nanmean(einasto_n):.2f}")
        print(f"  Std: {np.nanstd(einasto_n):.2f}")
        print(f"  n < 1 (cored): {(einasto_n < 1).sum()}/{len(einasto_n)}")
        print(f"  n > 1 (cuspy): {(einasto_n > 1).sum()}/{len(einasto_n)}")
        print(f"  n ~ 4 (NFW-like): {np.sum(np.abs(einasto_n - 4) < 1)}/{len(einasto_n)}")
    
    return results_df


def plot_deep_profile_analysis(results_df, output_dir):
    """Plot deep profile analysis results."""
    sns.set_style("whitegrid")
    sns.set_context("paper", font_scale=1.3)
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 1. Best profile pie chart
    ax = axes[0, 0]
    best_counts = results_df['best_profile'].value_counts()
    colors = {'NFW': 'red', 'Burkert': 'blue', 'Einasto': 'green', 'SIDM': 'purple', 'none': 'gray'}
    ax.pie(best_counts.values, labels=best_counts.index, autopct='%1.1f%%',
           colors=[colors.get(p, 'gray') for p in best_counts.index])
    ax.set_title('(a) Best DM Profile by BIC')
    
    # 2. RMS comparison
    ax = axes[0, 1]
    for p, color in [('NFW', 'red'), ('Burkert', 'blue'), ('Einasto', 'green'), ('SIDM', 'purple')]:
        col = f'{p}_rms'
        if col in results_df.columns:
            data = results_df[col].dropna()
            ax.hist(data, bins=30, alpha=0.4, color=color, label=f'{p} (med={data.median():.1f})')
    ax.set_xlabel('RMS (km/s)')
    ax.set_ylabel('Number of Galaxies')
    ax.set_title('(b) Fit Quality Distribution')
    ax.legend(fontsize=8)
    
    # 3. RMS vs Vflat
    ax = axes[0, 2]
    for p, color, marker in [('NFW', 'red', 'o'), ('Burkert', 'blue', 's'), 
                              ('Einasto', 'green', '^'), ('SIDM', 'purple', 'D')]:
        col = f'{p}_rms'
        if col in results_df.columns:
            ax.scatter(results_df['vflat'], results_df[col], 
                      c=color, marker=marker, alpha=0.3, s=10, label=p)
    ax.set_xlabel('V$_{\\rm flat}$ (km/s)')
    ax.set_ylabel('RMS (km/s)')
    ax.set_title('(c) Fit Quality vs Vflat')
    ax.legend(fontsize=8)
    
    # 4. Best profile vs gas fraction
    ax = axes[1, 0]
    for p, color in [('NFW', 'red'), ('Burkert', 'blue'), ('Einasto', 'green'), ('SIDM', 'purple')]:
        data = results_df[results_df['best_profile'] == p]['gas_fraction'].dropna()
        if len(data) > 0:
            ax.hist(data, bins=20, alpha=0.4, color=color, label=f'{p} (n={len(data)})')
    ax.set_xlabel('Gas Fraction')
    ax.set_ylabel('Number of Galaxies')
    ax.set_title('(d) Best Profile vs Gas Fraction')
    ax.legend(fontsize=8)
    
    # 5. Einasto index distribution
    ax = axes[1, 1]
    if 'Einasto_params' in results_df.columns:
        einasto_n = results_df['Einasto_params'].apply(
            lambda x: x[2] if isinstance(x, np.ndarray) else np.nan)
        ax.hist(einasto_n.dropna(), bins=30, alpha=0.7, color='green', edgecolor='black')
        ax.axvline(x=1, color='blue', linestyle='--', label='n=1 (cored)')
        ax.axvline(x=4, color='red', linestyle='--', label='n=4 (NFW-like)')
        ax.set_xlabel('Einasto Index n')
        ax.set_ylabel('Number of Galaxies')
        ax.set_title('(e) Einasto Index Distribution')
        ax.legend(fontsize=8)
    
    # 6. Summary text
    ax = axes[1, 2]
    best_counts = results_df['best_profile'].value_counts()
    text = "Profile Ranking:\n"
    for p in ['Burkert', 'Einasto', 'SIDM', 'NFW']:
        count = best_counts.get(p, 0)
        text += f"  {p}: {count} ({100*count/len(results_df):.0f}%)\n"
    
    if 'Einasto_params' in results_df.columns:
        einasto_n = results_df['Einasto_params'].apply(
            lambda x: x[2] if isinstance(x, np.ndarray) else np.nan)
        text += f"\nEinasto n:\n  Mean: {np.nanmean(einasto_n):.2f}\n"
        text += f"  Cored (n<1): {(einasto_n < 1).sum()}\n"
        text += f"  NFW-like (n~4): {np.sum(np.abs(einasto_n - 4) < 1)}"
    
    ax.text(0.1, 0.9, text, transform=ax.transAxes, fontsize=12, verticalalignment='top',
            fontfamily='monospace')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    ax.set_title('(f) Summary')
    
    plt.tight_layout()
    fig_path = Path(output_dir) / 'figures' / 'fig8_deep_profile_analysis.png'
    plt.savefig(fig_path, dpi=150)
    print(f"Saved: {fig_path}")
    plt.close()


def main():
    project_root = Path(__file__).parent.parent.parent
    data_path = project_root / 'data' / 'sparc' / 'MassModels_Lelli2016c.mrt'
    output_dir = project_root / 'output'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("Loading SPARC data...")
    df = parse_mass_models(str(data_path))
    
    # Deep profile analysis
    results_df = analyze_all_profiles(df, output_dir)
    
    # Save results
    results_df.to_csv(output_dir / 'deep_profile_analysis.csv', index=False)
    print(f"\nSaved to {output_dir / 'deep_profile_analysis.csv'}")
    
    # Plot
    plot_deep_profile_analysis(results_df, output_dir)
    
    return results_df


if __name__ == '__main__':
    results_df = main()
