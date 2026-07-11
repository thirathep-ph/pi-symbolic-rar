"""
Re-run ALL analyses with multi-feature + physical constants
===========================================================
Uses the best equations from final_pysr.py:
- RAR: g_obs = 7.44e-4 * g_bar^0.664 (1-feature power-law)
- DM: log10(Vdm) = sqrt((logVdisk + 0.78) * (logVobs - Vdisk/Vobs - (Vbul/Vobs)^2))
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


def dm_physical_predict(logVobs, logVdisk, Vdisk_Vobs, Vbul_Vobs):
    """DM physical equation."""
    arg = (logVdisk + 0.78) * (logVobs - Vdisk_Vobs - Vbul_Vobs**2)
    arg = np.maximum(arg, 0)  # prevent NaN from negative sqrt
    return np.sqrt(arg)


def prepare_data(df):
    """Prepare data with physical features."""
    df_ml = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)
    
    # RAR data
    mask = (df_ml['g_bar'] > 1e-13) & (df_ml['g_obs'] > 1e-13)
    df_rar = df_ml[mask].copy()
    df_rar['log_g_bar'] = np.log10(df_rar['g_bar'])
    df_rar['log_g_obs'] = np.log10(df_rar['g_obs'])
    df_rar['gas_frac'] = df_rar['Vgas']**2 / (df_rar['Vobs']**2 + 1e-10)
    
    # RAR prediction (1-feature power-law)
    df_rar['pred_rar'] = 0.664 * df_rar['log_g_bar'] - 3.128
    df_rar['residual_rar'] = df_rar['log_g_obs'] - df_rar['pred_rar']
    
    # DM data
    mask_dm = df_ml['Vdm'].notna() & (df_ml['Vdm'] > 0)
    df_dm = df_ml[mask_dm].copy()
    df_dm['logVobs'] = np.log10(df_dm['Vobs'])
    df_dm['logVdisk'] = np.log10(np.maximum(df_dm['Vdisk'], 1e-10))
    df_dm['logVbul'] = np.log10(np.maximum(df_dm['Vbul'], 1e-10))
    df_dm['logVdm'] = np.log10(df_dm['Vdm'])
    df_dm['Vdisk_Vobs'] = df_dm['Vdisk'] / df_dm['Vobs']
    df_dm['Vbul_Vobs'] = df_dm['Vbul'] / df_dm['Vobs']
    
    # DM prediction (physical equation)
    df_dm['pred_dm'] = dm_physical_predict(
        df_dm['logVobs'], df_dm['logVdisk'],
        df_dm['Vdisk_Vobs'], df_dm['Vbul_Vobs'])
    df_dm['residual_dm'] = df_dm['logVdm'] - df_dm['pred_dm']
    
    # Drop any NaN predictions
    before = len(df_dm)
    df_dm = df_dm.dropna(subset=['pred_dm', 'logVdm'])
    after = len(df_dm)
    if after < before:
        print(f"  Dropped {before - after} NaN DM predictions")
    
    return df_rar, df_dm


# ============================================================
# 1. GLOBAL RAR
# ============================================================
def global_rar(df_rar):
    print("=" * 70)
    print("1. Global RAR (Power-law)")
    print("=" * 70)
    r2 = r2_score(df_rar['log_g_obs'], df_rar['pred_rar'])
    rmse = np.sqrt(np.mean(df_rar['residual_rar']**2))
    print(f"R² = {r2:.4f}, RMSE = {rmse:.4f}")
    print(f"Equation: log10(g_obs) = 0.664*log10(g_bar) - 3.128")
    return {'r2': r2, 'rmse': rmse}


# ============================================================
# 2. GLOBAL DM
# ============================================================
def global_dm(df_dm):
    print("\n" + "=" * 70)
    print("2. Global DM Profile (Physical Equation)")
    print("=" * 70)
    r2 = r2_score(df_dm['logVdm'], df_dm['pred_dm'])
    rmse = np.sqrt(np.mean(df_dm['residual_dm']**2))
    print(f"R² = {r2:.4f}, RMSE = {rmse:.4f}")
    print(f"Equation: log10(Vdm) = sqrt((logVdisk+0.78)*(logVobs - Vdisk/Vobs - (Vbul/Vobs)^2))")
    return {'r2': r2, 'rmse': rmse}


# ============================================================
# 3. REGIME ANALYSIS
# ============================================================
def regime_analysis(df_rar, df_dm):
    print("\n" + "=" * 70)
    print("3. Regime Analysis")
    print("=" * 70)
    
    print("\nRAR by regime:")
    regimes = [
        ('Low (DM dominated)', df_rar['g_bar'] < 1e-11),
        ('Mid (transition)', (df_rar['g_bar'] >= 1e-11) & (df_rar['g_bar'] < 1e-10)),
        ('High (baryon dominated)', df_rar['g_bar'] >= 1e-10),
    ]
    for name, mask in regimes:
        if mask.sum() < 10: continue
        r2 = r2_score(df_rar['log_g_obs'][mask], df_rar['pred_rar'][mask])
        print(f"  {name}: R² = {r2:.4f} (n={mask.sum()})")


# ============================================================
# 4. RESIDUAL ANALYSIS
# ============================================================
def residual_analysis(df_rar, df_dm):
    print("\n" + "=" * 70)
    print("4. Residual Analysis")
    print("=" * 70)
    
    print("\nRAR residuals:")
    for name, col in [('R', 'R'), ('gas_frac', 'gas_frac'), ('log_g_bar', 'log_g_bar')]:
        r, p = stats.pearsonr(df_rar[col], df_rar['residual_rar'])
        print(f"  vs {name}: r = {r:.3f}, p = {p:.4f}")
    
    print("\nDM residuals:")
    for name, col in [('logVobs', 'logVobs'), ('logVdisk', 'logVdisk'), ('Vdisk_Vobs', 'Vdisk_Vobs')]:
        r, p = stats.pearsonr(df_dm[col], df_dm['residual_dm'])
        print(f"  vs {name}: r = {r:.3f}, p = {p:.4f}")


# ============================================================
# 5. PER-GALAXY
# ============================================================
def per_galaxy(df_rar, df_dm):
    print("\n" + "=" * 70)
    print("5. Per-Galaxy")
    print("=" * 70)
    
    # RAR per galaxy
    rar_results = []
    for gal_id in df_rar['ID'].unique():
        gal = df_rar[df_rar['ID'] == gal_id]
        if len(gal) < 10: continue
        r2 = r2_score(gal['log_g_obs'], gal['pred_rar'])
        rar_results.append({'ID': gal_id, 'r2_rar': r2})
    
    rar_df = pd.DataFrame(rar_results)
    print(f"RAR: {len(rar_df)} galaxies, mean R² = {rar_df['r2_rar'].mean():.4f}")
    
    # DM per galaxy
    dm_results = []
    for gal_id in df_dm['ID'].unique():
        gal = df_dm[df_dm['ID'] == gal_id]
        if len(gal) < 10: continue
        r2 = r2_score(gal['logVdm'], gal['pred_dm'])
        dm_results.append({'ID': gal_id, 'r2_dm': r2})
    
    dm_df = pd.DataFrame(dm_results)
    print(f"DM: {len(dm_df)} galaxies, mean R² = {dm_df['r2_dm'].mean():.4f}")
    
    return rar_df, dm_df


# ============================================================
# 6. DM PROFILES (known)
# ============================================================
def dm_profiles():
    print("\n" + "=" * 70)
    print("6. Known DM Profiles")
    print("=" * 70)
    print("Burkert: 59%, SIDM: 16%, Einasto: 13%, NFW: 13%")
    print("Einasto n ~= 1.05 (isothermal)")


# ============================================================
# MAIN
# ============================================================
def main():
    base_dir = Path(__file__).parent.parent.parent
    data_path = base_dir / 'data' / 'sparc' / 'MassModels_Lelli2016c.mrt'
    output_dir = base_dir / 'output'
    
    print("Loading SPARC data...")
    df = parse_mass_models(str(data_path))
    df_rar, df_dm = prepare_data(df)
    
    # Run all analyses
    g_rar = global_rar(df_rar)
    g_dm = global_dm(df_dm)
    regime_analysis(df_rar, df_dm)
    residual_analysis(df_rar, df_dm)
    rar_df, dm_df = per_galaxy(df_rar, df_dm)
    dm_profiles()
    
    # Save
    summary = {
        'rar': {'r2': g_rar['r2'], 'rmse': g_rar['rmse'], 'equation': 'log10(g_obs) = 0.664*log10(g_bar) - 3.128'},
        'dm': {'r2': g_dm['r2'], 'rmse': g_dm['rmse'], 'equation': 'log10(Vdm) = sqrt((logVdisk+0.78)*(logVobs - Vdisk/Vobs - (Vbul/Vobs)^2))'},
        'per_galaxy': {
            'rar_mean_r2': float(rar_df['r2_rar'].mean()),
            'dm_mean_r2': float(dm_df['r2_dm'].mean()),
        },
    }
    
    with open(output_dir / 'final_all_analyses.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved to {output_dir / 'final_all_analyses.json'}")


if __name__ == '__main__':
    main()
