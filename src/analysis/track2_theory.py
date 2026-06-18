"""
Track 2: Theoretical Model for RAR Exponent Variation
======================================================
Build a physical model that explains why RAR exponent varies.

Key idea: RAR exponent depends on DM fraction
- High DM fraction -> low exponent (MOND-like)
- Low DM fraction -> high exponent (Newton-like)

But we found no correlation! So the model must be more subtle.

Hypothesis: RAR exponent depends on formation history
- Early formation -> more concentrated DM -> higher exponent
- Late formation -> less concentrated DM -> lower exponent
"""

import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from scipy.optimize import curve_fit
import sys
sys.path.insert(0, str(Path(__file__).parent))
from data_loader import parse_mass_models, compute_derived_quantities

A0 = 1.2e-10

def simple_feedback_model():
    """
    Simple model: RAR exponent depends on feedback efficiency.
    
    feedback_efficiency = SFR / M_dm
    High feedback -> cored DM -> lower exponent
    Low feedback -> cuspy DM -> higher exponent
    
    We don't have SFR directly, but we can use:
    - SB_disk as proxy for star formation
    - Gas fraction as proxy for fuel
    """
    print("=" * 70)
    print("Track 2: Theoretical Model")
    print("=" * 70)
    
    print("""
Model: RAR exponent = f(feedback_efficiency)

feedback_efficiency ≈ SB_disk * gas_fraction / Vflat

Prediction:
- High feedback -> cored DM -> exponent ≈ 0.5 (MOND-like)
- Low feedback -> cuspy DM -> exponent ≈ 1.0 (Newton-like)

Test with SPARC data:
- Compute feedback proxy for each galaxy
- Correlate with RAR exponent
- If correlation exists -> model is plausible
""")
    return None

def test_feedback_model(df):
    """Test the feedback model with SPARC data."""
    print("\nTesting feedback model...")
    
    df_ml = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)
    
    # Compute per-galaxy quantities
    results = []
    for gal_id in df_ml['ID'].unique():
        gal = df_ml[df_ml['ID'] == gal_id]
        mask = (gal['g_bar'] > 1e-13) & (gal['g_obs'] > 1e-13)
        gal = gal[mask]
        
        if len(gal) < 15:
            continue
        
        # RAR exponent
        log_g_bar = np.log10(gal['g_bar'].values)
        log_g_obs = np.log10(gal['g_obs'].values)
        A = np.vstack([log_g_bar, np.ones_like(log_g_bar)]).T
        coeffs, _, _, _ = np.linalg.lstsq(A, log_g_obs, rcond=None)
        exponent = coeffs[0]
        
        # Feedback proxy
        sb_disk = gal['SBdisk'].iloc[0]
        gas_frac = np.mean(gal['Vgas']**2) / np.mean(gal['Vobs']**2 + 1e-10)
        vflat = gal['Vobs'].max()
        
        # feedback_proxy = SB_disk * gas_fraction / Vflat
        feedback_proxy = sb_disk * gas_frac / (vflat + 1e-10)
        
        results.append({
            'ID': gal_id,
            'exponent': exponent,
            'feedback_proxy': feedback_proxy,
            'sb_disk': sb_disk,
            'gas_fraction': gas_frac,
            'vflat': vflat,
        })
    
    results_df = pd.DataFrame(results)
    
    # Correlation
    log_fb = np.log10(results_df['feedback_proxy'] + 1)
    r, p = stats.pearsonr(log_fb, results_df['exponent'])
    
    print(f"Correlation: exponent vs log(feedback_proxy): r = {r:.3f}, p = {p:.4f}")
    
    if p < 0.05:
        print("--> SIGNIFICANT! Feedback model is plausible.")
    else:
        print("--> NOT significant. Feedback model may be wrong.")
    
    return results_df

if __name__ == '__main__':
    simple_feedback_model()
    base_dir = Path(__file__).parent.parent
    data_path = base_dir / 'sparc' / 'MassModels_Lelli2016c.mrt'
    df = parse_mass_models(str(data_path))
    results = test_feedback_model(df)
