"""
Systematic Error Analysis
==========================
Test how distance and inclination uncertainties affect the universal function.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.optimize import curve_fit
import json
import sys
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, str(Path(__file__).parent.parent))
from data.load_sparc import parse_mass_models, compute_derived_quantities

A0 = 1.2e-10

def compute_params(df, ml_disk=0.47, ml_bul=1.04, d_factor=1.0, inc_factor=1.0):
    df_ml = compute_derived_quantities(df, ml_disk=ml_disk, ml_bul=ml_bul)
    mask = df_ml['Vdm'].notna() & (df_ml['Vdm'] > 0)
    dm = df_ml[mask].copy()
    
    Vobs = dm['Vobs'].values * inc_factor
    Vb = dm['Vbar'].values
    g_bar = dm['g_bar'].values / (d_factor ** 2)
    
    Vdm = np.sqrt(np.maximum(Vobs**2 - Vb**2, 0))
    Pi1 = Vdm / (Vb + 1e-30)
    Pi2 = g_bar / A0
    
    valid = np.isfinite(Pi1) & np.isfinite(Pi2) & (Pi1 > 0) & (Pi2 > 0) & (Pi1 < 50)
    Pi1, Pi2 = Pi1[valid], Pi2[valid]
    
    n_bins = 30
    Pi2_bins = np.logspace(np.log10(max(Pi2.min(), 1e-4)), np.log10(Pi2.max()), n_bins+1)
    Pi1_m, Pi2_c = [], []
    for i in range(n_bins):
        m = (Pi2 >= Pi2_bins[i]) & (Pi2 < Pi2_bins[i+1])
        if m.sum() < 3:
            continue
        Pi1_m.append(np.median(Pi1[m]))
        Pi2_c.append(np.sqrt(Pi2_bins[i] * Pi2_bins[i+1]))
    
    Pi2_c, Pi1_m = np.array(Pi2_c), np.array(Pi1_m)
    
    def power(x, A, alpha):
        return A * x**alpha
    
    try:
        popt, _ = curve_fit(power, Pi2_c, Pi1_m, p0=[0.8, -0.3])
        A, alpha = popt
        ss_res = np.sum((Pi1_m - power(Pi2_c, *popt))**2)
        ss_tot = np.sum((Pi1_m - np.mean(Pi1_m))**2)
        r2 = 1 - ss_res / ss_tot
        return {'A': float(A), 'alpha': float(alpha), 'r2': float(r2), 'n': len(Pi2_c)}
    except:
        return None

def main():
    data_path = Path(__file__).parent.parent.parent / 'data' / 'sparc' / 'MassModels_Lelli2016c.mrt'
    print("Loading data...")
    df = parse_mass_models(str(data_path))
    
    results = {}
    
    # Baseline
    r = compute_params(df)
    if r:
        results['baseline'] = r
        print(f"Baseline: A={r['A']:.4f}, alpha={r['alpha']:.4f}, R2={r['r2']:.4f}")
    
    # Distance perturbations
    for d in [0.8, 0.9, 1.1, 1.2]:
        r = compute_params(df, d_factor=d)
        if r:
            results[f'd_{d}'] = r
            print(f"D x {d}: A={r['A']:.4f}, alpha={r['alpha']:.4f}, R2={r['r2']:.4f}")
    
    # Inclination perturbations
    for inc in [0.9, 0.95, 1.05, 1.1]:
        r = compute_params(df, inc_factor=inc)
        if r:
            results[f'inc_{inc}'] = r
            print(f"inc x {inc}: A={r['A']:.4f}, alpha={r['alpha']:.4f}, R2={r['r2']:.4f}")
    
    alphas = [v['alpha'] for v in results.values() if v]
    print(f"\nAlpha range: [{min(alphas):.4f}, {max(alphas):.4f}]")
    print(f"Alpha std: {np.std(alphas):.4f}")
    
    output_path = Path(__file__).parent.parent.parent / 'output' / 'systematic_error_results.json'
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Saved to: {output_path}")

if __name__ == '__main__':
    main()
