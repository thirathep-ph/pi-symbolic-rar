"""
Test Regime Prediction
========================
Split SPARC galaxies by Π₂ regime and test if α changes as predicted.

Prediction:
- Deep MOND (Π₂ < 0.01): α → -0.25
- Transition (0.01 < Π₂ < 1): α ≈ -0.30
- Newtonian (Π₂ > 1): α → 0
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

def fit_power_law(Pi2_c, Pi1_m):
    def power(x, A, alpha):
        return A * x**alpha
    try:
        popt, _ = curve_fit(power, Pi2_c, Pi1_m, p0=[0.8, -0.3])
        ss_res = np.sum((Pi1_m - power(Pi2_c, *popt))**2)
        ss_tot = np.sum((Pi1_m - np.mean(Pi1_m))**2)
        r2 = 1 - ss_res / ss_tot
        return popt[0], popt[1], r2
    except:
        return None, None, None

def bin_and_fit(Pi1, Pi2, n_bins=20):
    Pi2_bins = np.logspace(np.log10(max(Pi2.min(), 1e-5)), np.log10(Pi2.max()), n_bins+1)
    Pi1_m, Pi2_c = [], []
    for i in range(n_bins):
        m = (Pi2 >= Pi2_bins[i]) & (Pi2 < Pi2_bins[i+1])
        if m.sum() < 3:
            continue
        Pi1_m.append(np.median(Pi1[m]))
        Pi2_c.append(np.sqrt(Pi2_bins[i] * Pi2_bins[i+1]))
    return np.array(Pi2_c), np.array(Pi1_m)

def main():
    data_path = Path(__file__).parent.parent.parent / 'data' / 'sparc' / 'MassModels_Lelli2016c.mrt'
    print("Loading data...")
    df = parse_mass_models(str(data_path))
    df_ml = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)
    mask = df_ml['Vdm'].notna() & (df_ml['Vdm'] > 0)
    dm = df_ml[mask].copy()
    
    Vdm = dm['Vdm'].values
    Vb = dm['Vbar'].values
    g_bar = dm['g_bar'].values
    
    Pi1 = Vdm / (Vb + 1e-30)
    Pi2 = g_bar / A0
    
    valid = np.isfinite(Pi1) & np.isfinite(Pi2) & (Pi1 > 0) & (Pi2 > 0) & (Pi1 < 50)
    Pi1, Pi2 = Pi1[valid], Pi2[valid]
    
    print(f"Total points: {len(Pi1)}")
    print(f"Pi2 range: [{Pi2.min():.4e}, {Pi2.max():.4e}]")
    
    results = {}
    
    # Full sample
    Pi2_c, Pi1_m = bin_and_fit(Pi1, Pi2)
    A, alpha, r2 = fit_power_law(Pi2_c, Pi1_m)
    results['full'] = {'A': A, 'alpha': alpha, 'r2': r2, 'n': len(Pi1)}
    print(f"\nFull: A={A:.4f}, alpha={alpha:.4f}, R2={r2:.4f}")
    
    # Deep MOND: Pi2 < 0.01
    mask_deep = Pi2 < 0.01
    if mask_deep.sum() > 50:
        Pi2_c, Pi1_m = bin_and_fit(Pi1[mask_deep], Pi2[mask_deep])
        A, alpha, r2 = fit_power_law(Pi2_c, Pi1_m)
        results['deep_mond'] = {'A': A, 'alpha': alpha, 'r2': r2, 'n': mask_deep.sum()}
        print(f"Deep MOND (Pi2<0.01): A={A:.4f}, alpha={alpha:.4f}, R2={r2:.4f}, n={mask_deep.sum()}")
    
    # Transition: 0.01 < Pi2 < 1
    mask_trans = (Pi2 >= 0.01) & (Pi2 < 1)
    if mask_trans.sum() > 50:
        Pi2_c, Pi1_m = bin_and_fit(Pi1[mask_trans], Pi2[mask_trans])
        A, alpha, r2 = fit_power_law(Pi2_c, Pi1_m)
        results['transition'] = {'A': A, 'alpha': alpha, 'r2': r2, 'n': mask_trans.sum()}
        print(f"Transition (0.01<Pi2<1): A={A:.4f}, alpha={alpha:.4f}, R2={r2:.4f}, n={mask_trans.sum()}")
    
    # Newtonian: Pi2 > 1
    mask_newt = Pi2 > 1
    if mask_newt.sum() > 50:
        Pi2_c, Pi1_m = bin_and_fit(Pi1[mask_newt], Pi2[mask_newt])
        A, alpha, r2 = fit_power_law(Pi2_c, Pi1_m)
        results['newtonian'] = {'A': A, 'alpha': alpha, 'r2': r2, 'n': mask_newt.sum()}
        print(f"Newtonian (Pi2>1): A={A:.4f}, alpha={alpha:.4f}, R2={r2:.4f}, n={mask_newt.sum()}")
    
    # Very deep MOND: Pi2 < 0.001
    mask_vdeep = Pi2 < 0.001
    if mask_vdeep.sum() > 20:
        Pi2_c, Pi1_m = bin_and_fit(Pi1[mask_vdeep], Pi2[mask_vdeep])
        A, alpha, r2 = fit_power_law(Pi2_c, Pi1_m)
        results['very_deep'] = {'A': A, 'alpha': alpha, 'r2': r2, 'n': mask_vdeep.sum()}
        print(f"Very deep (Pi2<0.001): A={A:.4f}, alpha={alpha:.4f}, R2={r2:.4f}, n={mask_vdeep.sum()}")
    
    # Summary
    print("\n" + "=" * 60)
    print("REGIME TEST SUMMARY")
    print("=" * 60)
    print(f"{'Regime':<20} {'Alpha':>8} {'R2':>8} {'N':>8}")
    print("-" * 50)
    for name, res in results.items():
        if res['alpha'] is not None:
            print(f"{name:<20} {res['alpha']:>8.4f} {res['r2']:>8.4f} {res['n']:>8}")
    
    print("\nPrediction: alpha should go from -0.25 (deep MOND) to 0 (Newtonian)")
    
    # Save
    output_path = Path(__file__).parent.parent.parent / 'output' / 'regime_test_results.json'
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nSaved to: {output_path}")

if __name__ == '__main__':
    main()
