"""
MOND Interpolation Comparison
==============================
Compare SPARC data with MOND predictions in dimensionless form.

MOND predicts:
  g_obs = g_bar * nu(sqrt(g_bar / a0))
  
where nu(x) is the interpolation function.

Common forms:
  1. Simple: nu(x) = 1 / (1 + exp(-x))  (not standard MOND)
  2. Standard: nu(x) = 1 / (1 + 1/x) = x / (1 + x)  (simple interpolation)
  3. McGaugh: nu(x) = 1 / (1 - exp(-x))  (McGaugh 2016 RAR form)
  4. Deep MOND: nu(x) = 1/x for x << 1

In terms of Pi groups:
  Pi1 = V_DM / V_b = sqrt(g_obs/g_bar) * sqrt(R*g_bar) / V_b - 1
  But g_obs = g_bar * nu(sqrt(Pi2)), and V_b^2 = g_bar * R
  So: V_obs^2 = g_bar * R * nu(sqrt(Pi2)) = V_b^2 * nu(sqrt(Pi2))
  Pi1 = sqrt(nu(sqrt(Pi2))) - 1  ... wait, let me re-derive.

Actually:
  V_obs^2 = V_b^2 + V_DM^2
  g_obs = g_bar * nu(sqrt(g_bar/a0))
  V_obs^2 / R = (V_b^2 / R) * nu(sqrt(Pi2))
  V_obs^2 = V_b^2 * nu(sqrt(Pi2))
  V_DM^2 = V_b^2 * (nu(sqrt(Pi2)) - 1)
  Pi1 = V_DM / V_b = sqrt(nu(sqrt(Pi2)) - 1)

For this to work, nu(x) >= 1 always.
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


def mond_nu_simple(x):
    """Simple MOND interpolation: nu(x) = x / (1 + x) + 1 ... no.
    Actually standard: g_obs = g_bar * nu(x) where x = sqrt(g_bar/a0)
    Simple: nu(x) = 1 + 1/x  (gives deep MOND: g_obs = sqrt(g_bar*a0) for x<<1)
    No wait, let me use the correct form.
    
    MOND: g_obs = g_bar * nu(mu) where mu = sqrt(g_bar/a0)
    Standard interpolation: nu(mu) = mu / (1 + mu) + 1  ... no
    
    Correct MOND:
    g_obs = g_bar * nu(sqrt(g_bar/a0))
    where nu(x) -> 1 for x >> 1 (Newtonian)
    and nu(x) -> 1/x for x << 1 (deep MOND: g_obs = g_bar / x = g_bar / sqrt(g_bar/a0) = sqrt(g_bar*a0))
    
    So: nu(x) = 1 / (1 + 1/x) = x / (1 + x)  ... gives nu->1 for x>>1, nu->x for x<<1
    That's wrong for deep MOND.
    
    Correct: nu(x) = 1 + 1/x  ... gives nu->1 for x>>1, nu->1/x for x<<1 ✓
    """
    return 1 + 1 / (x + 1e-30)


def mond_nu_mcgaugh(x):
    """McGaugh 2016 RAR form: g_obs = g_bar / (1 - exp(-x))"""
    return 1 / (1 - np.exp(-x) + 1e-30)


def mond_nu_generalized(x, alpha, beta):
    """Generalized: nu(x) = 1 + x^(-alpha) * (1 + x^beta)^gamma"""
    return 1 + x**(-alpha) * (1 + x**beta)**(-1)


def compute_p1_from_mond(Pi2, nu_func):
    """Compute Pi1 from MOND: Pi1 = sqrt(nu(sqrt(Pi2)) - 1)"""
    x = np.sqrt(Pi2)
    nu = nu_func(x)
    # nu >= 1 for MOND to give positive V_DM
    arg = np.maximum(nu - 1, 0)
    return np.sqrt(arg)


def main():
    data_path = Path(__file__).parent.parent.parent / 'data' / 'sparc' / 'MassModels_Lelli2016c.mrt'
    
    print("Loading SPARC data...")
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
    Pi1 = Pi1[valid]
    Pi2 = Pi2[valid]
    
    print(f"Valid points: {len(Pi1)}")
    
    # Bin by Pi2
    n_bins = 40
    Pi2_bins = np.logspace(np.log10(max(Pi2.min(), 1e-4)), np.log10(Pi2.max()), n_bins+1)
    Pi1_mean, Pi2_center = [], []
    
    for i in range(n_bins):
        m = (Pi2 >= Pi2_bins[i]) & (Pi2 < Pi2_bins[i+1])
        if m.sum() < 3:
            continue
        Pi1_mean.append(np.median(Pi1[m]))
        Pi2_center.append(np.sqrt(Pi2_bins[i] * Pi2_bins[i+1]))
    
    Pi2_c = np.array(Pi2_center)
    Pi1_m = np.array(Pi1_mean)
    
    ss_tot = np.sum((Pi1_m - np.mean(Pi1_m))**2)
    
    print("\n" + "=" * 60)
    print("MOND Comparison")
    print("=" * 60)
    
    results = {}
    
    # 1. Simple MOND: nu(x) = 1 + 1/x
    Pi1_mond_simple = compute_p1_from_mond(Pi2_c, mond_nu_simple)
    r2 = 1 - np.sum((Pi1_m - Pi1_mond_simple)**2) / ss_tot
    results['mond_simple'] = {'r2': float(r2)}
    print(f"\n1. Simple MOND (nu=1+1/x): R2={r2:.4f}")
    
    # 2. McGaugh MOND
    Pi1_mond_mcgaugh = compute_p1_from_mond(Pi2_c, mond_nu_mcgaugh)
    r2 = 1 - np.sum((Pi1_m - Pi1_mond_mcgaugh)**2) / ss_tot
    results['mond_mcgaugh'] = {'r2': float(r2)}
    print(f"2. McGaugh MOND: R2={r2:.4f}")
    
    # 3. Generalized MOND with free parameters
    def mond_gen(x, alpha, gamma):
        return 1 + x**(-alpha) * (1 + x)**(gamma)
    
    def p1_from_mond_gen(Pi2, alpha, gamma):
        x = np.sqrt(Pi2)
        nu = mond_gen(x, alpha, gamma)
        return np.sqrt(np.maximum(nu - 1, 0))
    
    try:
        popt, _ = curve_fit(p1_from_mond_gen, Pi2_c, Pi1_m, p0=[0.3, -0.5], maxfev=10000)
        Pi1_mond_gen = p1_from_mond_gen(Pi2_c, *popt)
        r2 = 1 - np.sum((Pi1_m - Pi1_mond_gen)**2) / ss_tot
        results['mond_generalized'] = {'alpha': float(popt[0]), 'gamma': float(popt[1]), 'r2': float(r2)}
        print(f"3. Generalized MOND: alpha={popt[0]:.4f}, gamma={popt[1]:.4f}, R2={r2:.4f}")
    except Exception as e:
        print(f"3. Generalized MOND failed: {e}")
        results['mond_generalized'] = {'error': str(e)}
    
    # 4. Our power law for comparison
    def power_law(x, A, alpha):
        return A * x**alpha
    popt, _ = curve_fit(power_law, Pi2_c, Pi1_m, p0=[0.8, -0.3])
    Pi1_power = power_law(Pi2_c, *popt)
    r2 = 1 - np.sum((Pi1_m - Pi1_power)**2) / ss_tot
    results['power_law'] = {'A': float(popt[0]), 'alpha': float(popt[1]), 'r2': float(r2)}
    print(f"4. Power law: A={popt[0]:.4f}, alpha={popt[1]:.4f}, R2={r2:.4f}")
    
    # 5. Generalized (from previous fit)
    def generalized(x, A, alpha, beta, gamma):
        return A * x**(-alpha) * (1 + x**beta)**gamma
    popt, _ = curve_fit(generalized, Pi2_c, Pi1_m, p0=[0.8, 0.3, 2.7, -0.04], maxfev=10000)
    Pi1_gen = generalized(Pi2_c, *popt)
    r2 = 1 - np.sum((Pi1_m - Pi1_gen)**2) / ss_tot
    results['generalized'] = {'A': float(popt[0]), 'alpha': float(popt[1]), 
                               'beta': float(popt[2]), 'gamma': float(popt[3]), 'r2': float(r2)}
    print(f"5. Generalized: A={popt[0]:.4f}, alpha={popt[1]:.4f}, beta={popt[2]:.4f}, gamma={popt[3]:.4f}, R2={r2:.4f}")
    
    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for name, res in sorted(results.items(), key=lambda x: x[1].get('r2', -999), reverse=True):
        if 'r2' in res:
            print(f"  {name}: R2={res['r2']:.4f}")
    
    # Save
    output = {
        'results': results,
        'Pi2_bins': Pi2_c.tolist(),
        'Pi1_data': Pi1_m.tolist(),
        'Pi1_mond_simple': Pi1_mond_simple.tolist(),
        'Pi1_mond_mcgaugh': Pi1_mond_mcgaugh.tolist(),
    }
    output_path = Path(__file__).parent.parent.parent / 'output' / 'mond_comparison_results.json'
    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nSaved to: {output_path}")


if __name__ == '__main__':
    main()
