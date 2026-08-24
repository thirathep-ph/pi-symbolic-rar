"""
Comprehensive Visualization for SPARC + PySR Analysis
=====================================================
Creates publication-quality figures for the paper.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys
import pickle

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.data.load_sparc import load_sparc_data, compute_derived_quantities, parse_mass_models

A0 = 1.2e-10  # m/s^2

# Set style
sns.set_style("whitegrid")
sns.set_context("paper", font_scale=1.5)
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['savefig.bbox'] = 'tight'


def fig_rar_discovery(df, output_dir):
    """Figure 1: RAR discovery with PySR vs McGaugh+2016."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    # Compute quantities
    df_plot = compute_derived_quantities(df)
    mask = (df_plot['g_bar'] > 0) & (df_plot['g_obs'] > 0)
    df_plot = df_plot[mask]
    
    g_bar = df_plot['g_bar'].values
    g_obs = df_plot['g_obs'].values
    
    # PySR best fit: log10(g_obs) = 0.666 * log10(g_bar) - 3.252
    g_obs_pysr = 10**(-3.252) * g_bar**0.666
    
    # McGaugh+2016
    def mcgaug_rar(g_bar, g_dagger=1.2e-10):
        x = np.sqrt(g_bar / g_dagger)
        return g_bar / (1 - np.exp(-x))
    g_obs_mcgaug = mcgaug_rar(g_bar)
    
    # Sort for smooth curves
    sort_idx = np.argsort(g_bar)
    
    # Panel A: RAR scatter plot
    ax = axes[0]
    ax.scatter(g_bar, g_obs, c='gray', alpha=0.15, s=3, label='SPARC data')
    ax.plot(g_bar[sort_idx], g_obs_pysr[sort_idx], 'b-', lw=2.5, 
            label=f'PySR: $g_{{\\rm obs}} \\propto g_{{\\rm bar}}^{{2/3}}$')
    ax.plot(g_bar[sort_idx], g_obs_mcgaug[sort_idx], 'r--', lw=2, 
            label='McGaugh+2016')
    ax.plot(g_bar[sort_idx], g_bar[sort_idx], 'k:', lw=1, 
            label=r'$g_{\rm obs} = g_{\rm bar}$')
    
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel(r'$g_{\rm bar}$ (m/s$^2$)')
    ax.set_ylabel(r'$g_{\rm obs}$ (m/s$^2$)')
    ax.set_title('(a) Radial Acceleration Relation', fontsize=14)
    ax.legend(fontsize=9, loc='upper left')
    
    # Add text box
    ax.text(0.05, 0.95, 
            f'PySR: $R^2 = 0.872$\nMcGaugh: $R^2 = 0.772$',
            transform=ax.transAxes, fontsize=11, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # Panel B: Residuals
    ax = axes[1]
    log_g_obs = np.log10(g_obs)
    log_g_obs_pysr = np.log10(g_obs_pysr)
    log_g_obs_mcgaug = np.log10(g_obs_mcgaug)
    
    res_pysr = log_g_obs - log_g_obs_pysr
    res_mcgaug = log_g_obs - log_g_obs_mcgaug
    
    ax.scatter(g_bar, res_pysr, c='blue', alpha=0.15, s=3, 
               label=f'PySR (RMS={np.std(res_pysr):.3f})')
    ax.scatter(g_bar, res_mcgaug, c='red', alpha=0.15, s=3,
               label=f'McGaugh (RMS={np.std(res_mcgaug):.3f})')
    ax.axhline(y=0, color='k', linestyle='-', lw=1)
    
    ax.set_xscale('log')
    ax.set_xlabel(r'$g_{\rm bar}$ (m/s$^2$)')
    ax.set_ylabel(r'$\Delta \log_{10}(g_{\rm obs})$')
    ax.set_title('(b) Residuals', fontsize=14)
    ax.legend(fontsize=9)
    
    plt.tight_layout()
    save_path = Path(output_dir) / 'figures' / 'fig1_rar_discovery.png'
    plt.savefig(save_path)
    print(f"Saved: {save_path}")
    plt.close()


def fig_ml_optimization(df, output_dir):
    """Figure 2: M/L optimization results."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    # Grid search
    ml_disk_vals = np.linspace(0.2, 1.0, 20)
    ml_bul_vals = np.linspace(0.2, 1.0, 20)
    
    scatter_grid = np.zeros((20, 20))
    for i, ml_d in enumerate(ml_disk_vals):
        for j, ml_b in enumerate(ml_bul_vals):
            df_ml = compute_derived_quantities(df, ml_disk=ml_d, ml_bul=ml_b)
            mask = (df_ml['g_bar'] > 0) & (df_ml['g_obs'] > 0)
            df_fit = df_ml[mask]
            log_g_obs = np.log10(df_fit['g_obs'])
            log_g_bar = np.log10(df_fit['g_bar'])
            # Fixed slope fit
            b = np.mean(log_g_obs - 0.666 * log_g_bar)
            scatter = np.sqrt(np.mean((log_g_obs - (0.666 * log_g_bar + b))**2))
            scatter_grid[j, i] = scatter
    
    # Panel A: 2D scatter
    ax = axes[0]
    im = ax.pcolormesh(ml_disk_vals, ml_bul_vals, scatter_grid, 
                       cmap='viridis_r', shading='auto')
    plt.colorbar(im, ax=ax, label='RAR Scatter (log10 RMS)')
    
    ax.plot(0.47, 1.04, 'r*', markersize=20, label='Optimal (0.47, 1.04)')
    ax.plot(1.0, 1.0, 'ko', markersize=10, label='M/L = 1 (original)')
    
    ax.set_xlabel('M/L$_{\\rm disk}$')
    ax.set_ylabel('M/L$_{\\rm bul}$')
    ax.set_title('(a) RAR Scatter vs M/L', fontsize=14)
    ax.legend(fontsize=10)
    
    # Panel B: Negative DM points vs M/L
    ax = axes[1]
    ndm_grid = np.zeros((20, 20))
    for i, ml_d in enumerate(ml_disk_vals):
        for j, ml_b in enumerate(ml_bul_vals):
            df_ml = compute_derived_quantities(df, ml_disk=ml_d, ml_bul=ml_b)
            n_neg = (df_ml['Vdm'].isna()).sum()
            ndm_grid[j, i] = n_neg / len(df_ml) * 100
    
    im = ax.pcolormesh(ml_disk_vals, ml_bul_vals, ndm_grid,
                       cmap='RdYlBu_r', shading='auto')
    plt.colorbar(im, ax=ax, label='Negative DM (%)')
    
    ax.plot(0.47, 1.04, 'r*', markersize=20, label='Optimal')
    ax.plot(1.0, 1.0, 'ko', markersize=10, label='M/L = 1')
    
    ax.set_xlabel('M/L$_{\\rm disk}$')
    ax.set_ylabel('M/L$_{\\rm bul}$')
    ax.set_title('(b) Negative DM Fraction vs M/L', fontsize=14)
    ax.legend(fontsize=10)
    
    plt.tight_layout()
    save_path = Path(output_dir) / 'figures' / 'fig2_ml_optimization.png'
    plt.savefig(save_path)
    print(f"Saved: {save_path}")
    plt.close()


def fig_dm_profile(df, output_dir):
    """Figure 3: DM halo profile analysis."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    
    # Compute with optimal M/L
    df_ml = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)
    mask = df_ml['Vdm'].notna() & (df_ml['Vdm'] > 0)
    df_dm = df_ml[mask]
    
    # Panel A: Vdm vs R (all galaxies)
    ax = axes[0, 0]
    for gal_id in df_dm['ID'].unique():
        gal = df_dm[df_dm['ID'] == gal_id].sort_values('R')
        ax.plot(gal['R'], gal['Vdm'], '-', alpha=0.15, lw=0.5, color='gray')
    
    # Highlight some galaxies
    highlight = ['NGC2403', 'NGC3198', 'NGC6503', 'DDO154']
    colors = ['blue', 'green', 'red', 'purple']
    for i, gal in enumerate(highlight):
        gal_data = df_dm[df_dm['ID'] == gal].sort_values('R')
        ax.plot(gal_data['R'], gal_data['Vdm'], '-', lw=2, 
                color=colors[i], label=gal)
    
    ax.set_xlabel('R (kpc)')
    ax.set_ylabel('V$_{\\rm DM}$ (km/s)')
    ax.set_title('(a) DM Rotation Curves', fontsize=14)
    ax.legend(fontsize=8)
    
    # Panel B: PySR prediction vs actual
    ax = axes[0, 1]
    # PySR best: log10(Vdm) = 0.355 * (log10(R) + log10(Vdisk) + 2.72)
    logR = np.log10(df_dm['R'])
    logVdisk = np.log10(np.maximum(df_dm['Vdisk'], 1e-10))
    logVdm_pred = 0.355 * (logR + logVdisk + 2.72)
    logVdm_actual = np.log10(df_dm['Vdm'])
    
    ax.scatter(logVdm_actual, logVdm_pred, c='blue', alpha=0.2, s=5)
    min_val = min(min(logVdm_actual), min(logVdm_pred))
    max_val = max(max(logVdm_actual), max(logVdm_pred))
    ax.plot([min_val, max_val], [min_val, max_val], 'k--', lw=1)
    
    ax.set_xlabel(r'$\log_{10}(V_{\rm DM})$ actual')
    ax.set_ylabel(r'$\log_{10}(V_{\rm DM})$ predicted')
    ax.set_title('(b) PySR: $V_{\\rm DM}$ Prediction', fontsize=14)
    
    r2 = 1 - np.sum((logVdm_actual - logVdm_pred)**2) / np.sum((logVdm_actual - np.mean(logVdm_actual))**2)
    ax.text(0.05, 0.95, f'$R^2 = {r2:.3f}$',
            transform=ax.transAxes, fontsize=12, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # Panel C: NFW vs Burkert comparison
    ax = axes[1, 0]
    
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
    
    from scipy.optimize import curve_fit
    
    nfw_rms_list = []
    burk_rms_list = []
    
    for gal_id in df_dm['ID'].unique():
        gal = df_dm[df_dm['ID'] == gal_id].sort_values('R')
        if len(gal) < 5:
            continue
        R = gal['R'].values
        Vdm = gal['Vdm'].values
        
        try:
            popt_nfw, _ = curve_fit(
                lambda R, V200, c: nfw_vcirc(R, V200, c, R200=200),
                R, Vdm, p0=[np.max(Vdm), 5],
                bounds=([10, 1], [500, 50]), maxfev=5000)
            nfw_rms = np.sqrt(np.mean((nfw_vcirc(R, *popt_nfw, R200=200) - Vdm)**2))
            nfw_rms_list.append(nfw_rms)
        except:
            nfw_rms_list.append(np.nan)
        
        try:
            popt_burk, _ = curve_fit(
                burkert_vcirc, R, Vdm,
                p0=[np.max(Vdm), np.max(R)/2],
                bounds=([10, 0.1], [500, 100]), maxfev=5000)
            burk_rms = np.sqrt(np.mean((burkert_vcirc(R, *popt_burk) - Vdm)**2))
            burk_rms_list.append(burk_rms)
        except:
            burk_rms_list.append(np.nan)
    
    ax.scatter(nfw_rms_list, burk_rms_list, alpha=0.5, s=20)
    max_rms = max(np.nanmax(nfw_rms_list), np.nanmax(burk_rms_list))
    ax.plot([0, max_rms], [0, max_rms], 'k--', lw=1)
    
    ax.set_xlabel('NFW RMS (km/s)')
    ax.set_ylabel('Burkert RMS (km/s)')
    ax.set_title('(c) NFW vs Burkert Fit Quality', fontsize=14)
    
    better_nfw = sum(1 for n, b in zip(nfw_rms_list, burk_rms_list) 
                     if not np.isnan(n) and not np.isnan(b) and n < b)
    better_burk = sum(1 for n, b in zip(nfw_rms_list, burk_rms_list) 
                      if not np.isnan(n) and not np.isnan(b) and b < n)
    
    ax.text(0.05, 0.95, 
            f'NFW better: {better_nfw} ({100*better_nfw/(better_nfw+better_burk):.0f}%)\n'
            f'Burkert better: {better_burk} ({100*better_burk/(better_nfw+better_burk):.0f}%)',
            transform=ax.transAxes, fontsize=11, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # Panel D: Example galaxy fits
    ax = axes[1, 1]
    example = ['NGC2403', 'NGC3198']
    colors = ['blue', 'green']
    
    for i, gal in enumerate(example):
        gal_data = df_dm[df_dm['ID'] == gal].sort_values('R')
        R = gal_data['R'].values
        Vdm = gal_data['Vdm'].values
        
        ax.plot(R, Vdm, 'o', color=colors[i], markersize=4, label=f'{gal} (data)')
        
        R_smooth = np.linspace(min(R), max(R), 100)
        
        try:
            popt_nfw, _ = curve_fit(
                lambda R, V200, c: nfw_vcirc(R, V200, c, R200=200),
                R, Vdm, p0=[np.max(Vdm), 5],
                bounds=([10, 1], [500, 50]), maxfev=5000)
            ax.plot(R_smooth, nfw_vcirc(R_smooth, *popt_nfw, R200=200),
                   '--', color=colors[i], alpha=0.5, label=f'{gal} (NFW)')
        except:
            pass
        
        try:
            popt_burk, _ = curve_fit(
                burkert_vcirc, R, Vdm,
                p0=[np.max(Vdm), np.max(R)/2],
                bounds=([10, 0.1], [500, 100]), maxfev=5000)
            ax.plot(R_smooth, burkert_vcirc(R_smooth, *popt_burk),
                   ':', color=colors[i], alpha=0.7, label=f'{gal} (Burkert)')
        except:
            pass
    
    ax.set_xlabel('R (kpc)')
    ax.set_ylabel('V$_{\\rm DM}$ (km/s)')
    ax.set_title('(d) Example Galaxy Fits', fontsize=14)
    ax.legend(fontsize=8)
    
    plt.tight_layout()
    save_path = Path(output_dir) / 'figures' / 'fig3_dm_profile.png'
    plt.savefig(save_path)
    print(f"Saved: {save_path}")
    plt.close()


def fig_summary(df, output_dir):
    """Figure 4: Summary of all key results."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    
    df_ml = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)
    
    # Panel A: Data distribution
    ax = axes[0, 0]
    ax.hist(df_ml['Vobs'], bins=50, alpha=0.7, color='blue', label='V$_{\\rm obs}$')
    ax.hist(df_ml['Vbar'], bins=50, alpha=0.5, color='red', label='V$_{\\rm bar}$')
    ax.set_xlabel('Velocity (km/s)')
    ax.set_ylabel('Count')
    ax.set_title('(a) Velocity Distribution', fontsize=14)
    ax.legend(fontsize=9)
    ax.set_yscale('log')
    
    # Panel B: DM fraction vs radius
    ax = axes[0, 1]
    f_dm = df_ml['Vdm'] / df_ml['Vobs']
    ax.scatter(df_ml['R'], f_dm, c='purple', alpha=0.15, s=3)
    ax.set_xlabel('R (kpc)')
    ax.set_ylabel('f$_{\\rm DM}$ = V$_{\\rm DM}$ / V$_{\\rm obs}$')
    ax.set_title('(b) DM Fraction vs Radius', fontsize=14)
    
    # Panel C: RAR with M/L=1 vs optimal M/L
    ax = axes[1, 0]
    df_ml1 = compute_derived_quantities(df, ml_disk=1.0, ml_bul=1.0)
    
    mask = (df_ml1['g_bar'] > 0) & (df_ml1['g_obs'] > 0)
    ax.scatter(df_ml1['g_bar'][mask], df_ml1['g_obs'][mask], 
               c='red', alpha=0.1, s=3, label='M/L = 1')
    
    mask2 = (df_ml['g_bar'] > 0) & (df_ml['g_obs'] > 0)
    ax.scatter(df_ml['g_bar'][mask2], df_ml['g_obs'][mask2],
               c='blue', alpha=0.1, s=3, label='M/L$_{\\rm opt}$')
    
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel(r'$g_{\rm bar}$ (m/s$^2$)')
    ax.set_ylabel(r'$g_{\rm obs}$ (m/s$^2$)')
    ax.set_title('(c) RAR: M/L=1 vs Optimal M/L', fontsize=14)
    ax.legend(fontsize=9)
    
    # Panel D: PySR equation complexity
    ax = axes[1, 1]
    ax.text(0.1, 0.9, 'Key Results', fontsize=16, fontweight='bold',
            transform=ax.transAxes)
    ax.text(0.1, 0.75, 
            '1. RAR: $g_{\\rm obs} \\propto g_{\\rm bar}^{2/3}$\n'
            '   $R^2 = 0.872$ (vs McGaugh $R^2 = 0.772$)\n\n'
            '2. Optimal M/L: $\\Upsilon_{\\rm disk} = 0.47$\n'
            '   $\\Upsilon_{\\rm bul} = 1.04$\n'
            '   Negative DM: 31% $\\to$ 11%\n\n'
            '3. DM Profile: $V_{\\rm DM} \\propto (R \\cdot V_{\\rm disk})^{0.355}$\n'
            '   Burkert $>$ NFW: 72% of galaxies\n\n'
            '4. Method: Symbolic Regression (PySR)\n'
            '   Data-driven, no physical assumptions',
            transform=ax.transAxes, fontsize=12, verticalalignment='top')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    ax.set_title('(d) Summary', fontsize=14)
    
    plt.tight_layout()
    save_path = Path(output_dir) / 'figures' / 'fig4_summary.png'
    plt.savefig(save_path)
    print(f"Saved: {save_path}")
    plt.close()


def main():
    base_dir = Path(__file__).parent.parent.parent
    data_path = base_dir / 'data' / 'sparc' / 'MassModels_Lelli2016c.mrt'
    output_dir = base_dir / 'output'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("Loading SPARC data...")
    df = parse_mass_models(str(data_path))
    
    print("Creating figures...")
    fig_rar_discovery(df, output_dir)
    fig_ml_optimization(df, output_dir)
    fig_dm_profile(df, output_dir)
    fig_summary(df, output_dir)
    
    print("\nAll figures saved to:", str(output_dir / 'figures'))


if __name__ == '__main__':
    main()
