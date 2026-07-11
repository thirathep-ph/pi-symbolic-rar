"""
Buckingham Pi Analysis v2: Include a0 as additional parameter
=============================================================
With a0 (MOND scale), we have 6 variables and 3 dimensions → 3 Pi groups.

Pi1 = V_DM / V_baryon
Pi2 = g_bar / a0  (acceleration ratio)
Pi3 = V_baryon^2 / (a0 * R)  (Froude-like number)

But Pi2 and Pi3 are related: Pi2 = V_b^2/(R*a0) * (1/Pi3) ... actually:
g_bar = V_b^2/R, so Pi2 = V_b^2/(R*a0) = Pi3

So with a0 we get only 2 independent groups:
Pi1 = V_DM / V_b
Pi2 = g_bar / a0

This is the RAR in dimensionless form!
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

A0 = 1.2e-10  # m/s^2


def main():
    data_path = Path(__file__).parent.parent.parent / 'data' / 'sparc' / 'MassModels_Lelli2016c.mrt'
    
    print("Loading SPARC data...")
    df = parse_mass_models(str(data_path))
    df_ml = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)
    mask = df_ml['Vdm'].notna() & (df_ml['Vdm'] > 0)
    dm = df_ml[mask].copy()
    
    print(f"Data points: {len(dm)}")
    
    # Physical quantities
    Vdm = dm['Vdm'].values       # km/s
    Vb = dm['Vbar'].values       # km/s
    g_bar = dm['g_bar'].values   # m/s^2
    
    # Pi groups (with a0)
    Pi1 = Vdm / (Vb + 1e-30)     # V_DM / V_baryon
    Pi2 = g_bar / A0             # g_bar / a0
    
    # Filter valid
    valid = np.isfinite(Pi1) & np.isfinite(Pi2) & (Pi1 > 0) & (Pi2 > 0) & (Pi1 < 50)
    Pi1 = Pi1[valid]
    Pi2 = Pi2[valid]
    
    print(f"Valid points: {len(Pi1)}")
    print(f"Pi1 (V_DM/V_b): median={np.median(Pi1):.3f}, mean={np.mean(Pi1):.3f}")
    print(f"Pi2 (g_bar/a0): median={np.median(Pi2):.3e}, range=[{Pi2.min():.3e}, {Pi2.max():.3e}]")
    
    # Bin by Pi2
    n_bins = 40
    Pi2_bins = np.logspace(np.log10(max(Pi2.min(), 1e-4)), np.log10(Pi2.max()), n_bins+1)
    Pi1_mean, Pi1_std, Pi2_center, counts = [], [], [], []
    
    for i in range(n_bins):
        m = (Pi2 >= Pi2_bins[i]) & (Pi2 < Pi2_bins[i+1])
        if m.sum() < 3:
            continue
        Pi1_mean.append(np.median(Pi1[m]))
        Pi1_std.append(np.std(Pi1[m]))
        Pi2_center.append(np.sqrt(Pi2_bins[i] * Pi2_bins[i+1]))
        counts.append(m.sum())
    
    Pi2_c = np.array(Pi2_center)
    Pi1_m = np.array(Pi1_mean)
    Pi1_s = np.array(Pi1_std)
    
    print(f"\nBins: {len(Pi2_c)}")
    print(f"Pi2 range: [{Pi2_c.min():.3e}, {Pi2_c.max():.3e}]")
    
    # Fit forms
    results = {}
    ss_tot = np.sum((Pi1_m - np.mean(Pi1_m))**2)
    
    # 1: Power law Pi1 = A * Pi2^alpha
    def power(x, A, alpha):
        return A * x**alpha
    try:
        popt, _ = curve_fit(power, Pi2_c, Pi1_m, p0=[1, 0.5])
        r2 = 1 - np.sum((Pi1_m - power(Pi2_c, *popt))**2) / ss_tot
        results['power_law'] = {'A': float(popt[0]), 'alpha': float(popt[1]), 'r2': float(r2)}
        print(f"Power law: Pi1 = {popt[0]:.4f} * Pi2^{popt[1]:.4f}, R2={r2:.4f}")
    except Exception as e:
        print(f"Power law failed: {e}")
    
    # 2: Log form Pi1 = A * log10(Pi2) + B
    def logf(x, A, B):
        return A * np.log10(x) + B
    try:
        popt, _ = curve_fit(logf, Pi2_c, Pi1_m, p0=[0.5, 1])
        r2 = 1 - np.sum((Pi1_m - logf(Pi2_c, *popt))**2) / ss_tot
        results['log_form'] = {'A': float(popt[0]), 'B': float(popt[1]), 'r2': float(r2)}
        print(f"Log form: Pi1 = {popt[0]:.4f}*log10(Pi2) + {popt[1]:.4f}, R2={r2:.4f}")
    except Exception as e:
        print(f"Log form failed: {e}")
    
    # 3: MOND deep-limit: Pi1 = 1/sqrt(Pi2) (from V_DM ~ (g_bar*a0)^(1/4)*R^(1/2), V_b ~ (g_bar*R)^(1/2))
    # V_DM/V_b ~ (g_bar*a0)^(1/4)*R^(1/2) / (g_bar*R)^(1/2) = (a0/g_bar)^(1/4) = Pi2^(-1/4)
    def mond_deep(x, A):
        return A * x**(-0.25)
    try:
        popt, _ = curve_fit(mond_deep, Pi2_c, Pi1_m, p0=[1])
        r2 = 1 - np.sum((Pi1_m - mond_deep(Pi2_c, *popt))**2) / ss_tot
        results['mond_deep'] = {'A': float(popt[0]), 'r2': float(r2)}
        print(f"MOND deep: Pi1 = {popt[0]:.4f} * Pi2^(-1/4), R2={r2:.4f}")
    except Exception as e:
        print(f"MOND deep failed: {e}")
    
    # 4: MOND interpolation: Pi1 = sqrt(1 + 1/sqrt(Pi2)) - 1
    # From: V_obs^2 = V_b^2 + V_dm^2, and MOND: g_obs = g_bar / (1 - exp(-sqrt(g_bar/a0)))
    # In deep MOND: g_obs = sqrt(g_bar * a0)
    # V_obs^2/R = sqrt(g_bar * a0) => V_obs^2 = R * sqrt(g_bar * a0)
    # V_dm^2 = R * sqrt(g_bar * a0) - V_b^2 = R * sqrt(g_bar * a0) - g_bar * R
    # V_dm^2 = R * sqrt(g_bar) * (sqrt(a0) - sqrt(g_bar))
    # Pi1^2 = V_dm^2/V_b^2 = R*sqrt(g_bar)*(sqrt(a0)-sqrt(g_bar)) / (g_bar*R)
    #       = (sqrt(a0) - sqrt(g_bar)) / sqrt(g_bar) = sqrt(a0/g_bar) - 1 = 1/sqrt(Pi2) - 1
    # So Pi1 = sqrt(1/sqrt(Pi2) - 1)  ... but only when Pi2 < 1
    
    # 5: Full MOND: Pi1 = sqrt(sqrt(Pi2) / (1 - exp(-sqrt(Pi2)))) - 1
    # From RAR: g_obs = g_bar / (1 - exp(-sqrt(g_bar/a0)))
    # V_obs^2/R = g_bar / (1 - exp(-sqrt(Pi2)))
    # V_obs^2 = R * g_bar / (1 - exp(-sqrt(Pi2))) = V_b^2 / (1 - exp(-sqrt(Pi2)))
    # V_dm^2 = V_obs^2 - V_b^2 = V_b^2 * (1/(1-exp(-sqrt(Pi2))) - 1)
    # Pi1^2 = 1/(1-exp(-sqrt(Pi2))) - 1 = exp(-sqrt(Pi2))/(1-exp(-sqrt(Pi2)))
    def mond_full(x):
        s = np.sqrt(x)
        return np.sqrt(np.exp(-s) / (1 - np.exp(-s) + 1e-30))
    
    mond_pred = mond_full(Pi2_c)
    r2_mond = 1 - np.sum((Pi1_m - mond_pred)**2) / ss_tot
    results['mond_full'] = {'r2': float(r2_mond)}
    print(f"Full MOND: Pi1 = sqrt(exp(-sqrt(Pi2))/(1-exp(-sqrt(Pi2)))), R2={r2_mond:.4f}")
    
    # 6: Newtonian limit: Pi1 = 0 (no DM in Newtonian)
    # Actually: Pi1 = sqrt(f_dm) where f_dm = V_dm^2/V_obs^2
    
    # 7: PySR-like geometric mean: Pi1 = sqrt((log10(Pi2) + c1) * (c2 - 1/Pi2))
    def pysr_form(x, c1, c2):
        return np.sqrt(np.maximum((np.log10(x) + c1) * (c2 - 1/(x+1e-30)), 0))
    try:
        popt, _ = curve_fit(pysr_form, Pi2_c, Pi1_m, p0=[1, 1], maxfev=10000)
        r2 = 1 - np.sum((Pi1_m - pysr_form(Pi2_c, *popt))**2) / ss_tot
        results['pysr_form'] = {'c1': float(popt[0]), 'c2': float(popt[1]), 'r2': float(r2)}
        print(f"PySR-like: Pi1 = sqrt((log10(Pi2)+{popt[0]:.3f})*({popt[1]:.3f}-1/Pi2)), R2={r2:.4f}")
    except Exception as e:
        print(f"PySR-like failed: {e}")
    
    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY: Best fitting universal function")
    print("=" * 60)
    best_name = max(results.keys(), key=lambda k: results[k].get('r2', -999))
    print(f"Best: {best_name} with R2 = {results[best_name]['r2']:.4f}")
    
    # Save
    output = {
        'results': results,
        'Pi2_bins': Pi2_c.tolist(),
        'Pi1_mean': Pi1_m.tolist(),
        'Pi1_std': Pi1_s.tolist(),
        'counts': counts,
    }
    output_path = Path(__file__).parent.parent.parent / 'output' / 'buckingham_results.json'
    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nSaved to: {output_path}")


if __name__ == '__main__':
    main()
