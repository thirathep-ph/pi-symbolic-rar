"""
Robustness Tests for the PySR DM Equation
==========================================

Tests the stability of the DM equation against:
1. Different M/L ratios
2. Random subsamples
3. Galaxy type subsamples
4. Feature perturbation
5. Cross-validation
6. Distance subsamples

PySR DM equation:
log10(Vdm) = sqrt((logVdisk + 0.78) * (logVobs - Vdisk/Vobs - (Vbul/Vobs)^2))
"""

import numpy as np
import pandas as pd
import json
from pathlib import Path
from sklearn.metrics import r2_score
import sys
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, str(Path(__file__).parent.parent))
from data.load_sparc import parse_mass_models, compute_derived_quantities


def pysr_dm_predict(Vdisk, Vobs, Vbul):
    """PySR DM equation prediction."""
    log_vdisk = np.log10(np.maximum(Vdisk, 1e-10))
    log_vobs = np.log10(np.maximum(Vobs, 1e-10))
    vdisk_vobs = Vdisk / np.maximum(Vobs, 1e-10)
    vbul_vobs_sq = (Vbul / np.maximum(Vobs, 1e-10))**2

    arg = (log_vdisk + 0.78) * (log_vobs - vdisk_vobs - vbul_vobs_sq)
    arg = np.maximum(arg, 0)
    log_vdm = np.sqrt(arg)
    return 10**log_vdm


def compute_dm_ml(df, ml_disk, ml_bul):
    """Compute Vdm with given M/L ratios."""
    df_ml = compute_derived_quantities(df, ml_disk=ml_disk, ml_bul=ml_bul)
    mask = df_ml['Vdm'].notna() & (df_ml['Vdm'] > 0)
    df_dm = df_ml[mask].copy()

    df_dm['pred'] = pysr_dm_predict(
        df_dm['Vdisk'].values,
        df_dm['Vobs'].values,
        df_dm['Vbul'].values
    )

    r2 = r2_score(df_dm['Vdm'], df_dm['pred'])
    rmse = np.sqrt(np.mean((df_dm['Vdm'] - df_dm['pred'])**2))

    return r2, rmse, len(df_dm)


# ============================================================
# Test 1: M/L Sensitivity
# ============================================================
def test_ml_sensitivity(df):
    print("=" * 60)
    print("Test 1: M/L Sensitivity")
    print("=" * 60)

    ml_disks = [0.3, 0.4, 0.47, 0.5, 0.6]
    ml_buls = [0.8, 0.9, 1.04, 1.2, 1.3]

    results = []
    for md in ml_disks:
        for mb in ml_buls:
            r2, rmse, n = compute_dm_ml(df, md, mb)
            results.append({
                'ml_disk': md, 'ml_bul': mb,
                'r2': r2, 'rmse': rmse, 'n': n
            })
            print(f"  disk={md:.2f}, bul={mb:.2f}: R2={r2:.4f}, RMSE={rmse:.2f} km/s, n={n}")

    r2_vals = [r['r2'] for r in results]
    print(f"\n  R2 range: [{min(r2_vals):.4f}, {max(r2_vals):.4f}]")
    print(f"  R2 mean: {np.mean(r2_vals):.4f} +/- {np.std(r2_vals):.4f}")

    return results


# ============================================================
# Test 2: Random Subsamples
# ============================================================
def test_random_subsamples(df):
    print("\n" + "=" * 60)
    print("Test 2: Random Subsamples (80%, 100 iterations)")
    print("=" * 60)

    df_ml = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)
    mask = df_ml['Vdm'].notna() & (df_ml['Vdm'] > 0)
    df_dm = df_ml[mask].copy()

    r2_vals = []
    n_iterations = 100

    for i in range(n_iterations):
        idx = np.random.choice(len(df_dm), size=int(0.8 * len(df_dm)), replace=False)
        sub = df_dm.iloc[idx]

        pred = pysr_dm_predict(sub['Vdisk'].values, sub['Vobs'].values, sub['Vbul'].values)
        r2 = r2_score(sub['Vdm'], pred)
        r2_vals.append(r2)

    r2_vals = np.array(r2_vals)
    print(f"  R2 mean: {r2_vals.mean():.4f}")
    print(f"  R2 std: {r2_vals.std():.4f}")
    print(f"  R2 5th-95th percentile: [{np.percentile(r2_vals, 5):.4f}, {np.percentile(r2_vals, 95):.4f}]")
    print(f"  R2 min-max: [{r2_vals.min():.4f}, {r2_vals.max():.4f}]")

    return {'mean': float(r2_vals.mean()), 'std': float(r2_vals.std()),
            'p5': float(np.percentile(r2_vals, 5)), 'p95': float(np.percentile(r2_vals, 95))}


# ============================================================
# Test 3: Galaxy Type Subsamples
# ============================================================
def test_galaxy_type(df):
    print("\n" + "=" * 60)
    print("Test 3: Galaxy Type Subsamples")
    print("=" * 60)

    df_ml = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)
    mask = df_ml['Vdm'].notna() & (df_ml['Vdm'] > 0)
    df_dm = df_ml[mask].copy()

    results = {}

    # With/without bulge
    has_bulge = df_dm['Vbul'] > 0
    for name, sub_mask in [('With bulge', has_bulge), ('Without bulge', ~has_bulge)]:
        sub = df_dm[sub_mask]
        if len(sub) < 10:
            print(f"  {name}: too few points ({len(sub)})")
            continue
        pred = pysr_dm_predict(sub['Vdisk'].values, sub['Vobs'].values, sub['Vbul'].values)
        r2 = r2_score(sub['Vdm'], pred)
        print(f"  {name}: R2={r2:.4f} (n={len(sub)})")
        results[name] = {'r2': float(r2), 'n': int(len(sub))}

    # High/Low DM fraction
    dm_frac = df_dm['Vdm']**2 / df_dm['Vobs']**2
    high_dm = dm_frac > 0.5
    for name, sub_mask in [('High DM frac (>0.5)', high_dm), ('Low DM frac (<=0.5)', ~high_dm)]:
        sub = df_dm[sub_mask]
        if len(sub) < 10:
            print(f"  {name}: too few points ({len(sub)})")
            continue
        pred = pysr_dm_predict(sub['Vdisk'].values, sub['Vobs'].values, sub['Vbul'].values)
        r2 = r2_score(sub['Vdm'], pred)
        print(f"  {name}: R2={r2:.4f} (n={len(sub)})")
        results[name] = {'r2': float(r2), 'n': int(len(sub))}

    return results


# ============================================================
# Test 4: Feature Perturbation
# ============================================================
def test_feature_perturbation(df):
    print("\n" + "=" * 60)
    print("Test 4: Feature Perturbation")
    print("=" * 60)

    df_ml = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)
    mask = df_ml['Vdm'].notna() & (df_ml['Vdm'] > 0)
    df_dm = df_ml[mask].copy()

    results = {}

    # Full equation
    pred_full = pysr_dm_predict(df_dm['Vdisk'].values, df_dm['Vobs'].values, df_dm['Vbul'].values)
    r2_full = r2_score(df_dm['Vdm'], pred_full)
    print(f"  Full equation: R2={r2_full:.4f}")
    results['full'] = float(r2_full)

    # Without Vbul
    pred_no_bul = pysr_dm_predict(df_dm['Vdisk'].values, df_dm['Vobs'].values, np.zeros(len(df_dm)))
    r2_no_bul = r2_score(df_dm['Vdm'], pred_no_bul)
    print(f"  Without Vbul: R2={r2_no_bul:.4f}")
    results['no_vbul'] = float(r2_no_bul)

    # Simple: Vdm = Vobs - Vbar
    Vbar = np.sqrt(df_dm['Vdisk']**2 + df_dm['Vbul']**2 + df_dm['Vgas']**2)
    pred_simple = np.maximum(df_dm['Vobs'] - Vbar, 0)
    r2_simple = r2_score(df_dm['Vdm'], pred_simple)
    print(f"  Simple (Vobs-Vbar): R2={r2_simple:.4f}")
    results['simple_vobs_vbar'] = float(r2_simple)

    # Linear: Vdm ~ Vobs
    from scipy.stats import linregress
    slope, intercept, r, p, se = linregress(df_dm['Vobs'], df_dm['Vdm'])
    pred_linear = slope * df_dm['Vobs'] + intercept
    r2_linear = r2_score(df_dm['Vdm'], pred_linear)
    print(f"  Linear (a*Vobs+b): R2={r2_linear:.4f}")
    results['linear'] = float(r2_linear)

    # Power law: Vdm = a * Vobs^b
    log_vobs = np.log10(df_dm['Vobs'])
    log_vdm = np.log10(df_dm['Vdm'])
    slope2, intercept2, r2_pl, p2, se2 = linregress(log_vobs, log_vdm)
    pred_pl = 10**(intercept2 + slope2 * log_vobs)
    r2_pl = r2_score(df_dm['Vdm'], pred_pl)
    print(f"  Power law (a*Vobs^b): R2={r2_pl:.4f} (b={slope2:.3f})")
    results['power_law'] = float(r2_pl)

    return results


# ============================================================
# Test 5: Cross-Validation (by galaxy)
# ============================================================
def test_cross_validation(df):
    print("\n" + "=" * 60)
    print("Test 5: 5-Fold Cross-Validation (by galaxy)")
    print("=" * 60)

    df_ml = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)
    mask = df_ml['Vdm'].notna() & (df_ml['Vdm'] > 0)
    df_dm = df_ml[mask].copy()

    galaxies = df_dm['ID'].unique()
    np.random.shuffle(galaxies)

    n_folds = 5
    fold_size = len(galaxies) // n_folds
    r2_vals = []

    for i in range(n_folds):
        start = i * fold_size
        end = start + fold_size if i < n_folds - 1 else len(galaxies)
        test_gals = galaxies[start:end]

        test_mask = df_dm['ID'].isin(test_gals)
        test_df = df_dm[test_mask]
        train_df = df_dm[~test_mask]

        if len(test_df) < 10:
            continue

        pred = pysr_dm_predict(test_df['Vdisk'].values, test_df['Vobs'].values, test_df['Vbul'].values)
        r2 = r2_score(test_df['Vdm'], pred)
        r2_vals.append(r2)
        print(f"  Fold {i+1}: R2={r2:.4f} (test n={len(test_df)}, train n={len(train_df)})")

    r2_vals = np.array(r2_vals)
    print(f"\n  CV R2 mean: {r2_vals.mean():.4f}")
    print(f"  CV R2 std: {r2_vals.std():.4f}")

    return {'mean': float(r2_vals.mean()), 'std': float(r2_vals.std()), 'folds': r2_vals.tolist()}


# ============================================================
# Test 6: Distance Subsamples
# ============================================================
def test_distance(df):
    print("\n" + "=" * 60)
    print("Test 6: Distance Subsamples")
    print("=" * 60)

    df_ml = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)
    mask = df_ml['Vdm'].notna() & (df_ml['Vdm'] > 0)
    df_dm = df_ml[mask].copy()

    D = df_dm['D'].values  # Mpc

    results = {}

    for name, d_max, d_min in [('Nearby (D<10)', 10, 0),
                                 ('Medium (10<D<30)', 30, 10),
                                 ('Distant (D>30)', 999, 30)]:
        sub_mask = (D < d_max) & (D >= d_min)
        sub = df_dm[sub_mask]
        if len(sub) < 10:
            print(f"  {name}: too few points ({len(sub)})")
            continue
        pred = pysr_dm_predict(sub['Vdisk'].values, sub['Vobs'].values, sub['Vbul'].values)
        r2 = r2_score(sub['Vdm'], pred)
        print(f"  {name}: R2={r2:.4f} (n={len(sub)})")
        results[name] = {'r2': float(r2), 'n': int(len(sub))}

    return results


# ============================================================
# MAIN
# ============================================================
def main():
    np.random.seed(42)

    data_path = Path(__file__).parent.parent.parent / 'data' / 'sparc' / 'MassModels_Lelli2016c.mrt'
    print(f"Loading SPARC data from: {data_path}")
    df = parse_mass_models(str(data_path))
    print(f"Loaded {len(df)} data points from {df['ID'].nunique()} galaxies")

    # Run all tests
    ml_results = test_ml_sensitivity(df)
    subsample_results = test_random_subsamples(df)
    type_results = test_galaxy_type(df)
    feature_results = test_feature_perturbation(df)
    cv_results = test_cross_validation(df)
    distance_results = test_distance(df)

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    r2_ml = [r['r2'] for r in ml_results]
    print(f"M/L sensitivity: R2 in [{min(r2_ml):.4f}, {max(r2_ml):.4f}]")
    print(f"Random subsamples: R2 = {subsample_results['mean']:.4f} +/- {subsample_results['std']:.4f}")
    print(f"Cross-validation: R2 = {cv_results['mean']:.4f} +/- {cv_results['std']:.4f}")
    print(f"Feature perturbation:")
    for name, r2 in feature_results.items():
        print(f"  {name}: R2 = {r2:.4f}")

    # Save
    all_results = {
        'ml_sensitivity': ml_results,
        'random_subsamples': subsample_results,
        'galaxy_type': type_results,
        'feature_perturbation': feature_results,
        'cross_validation': cv_results,
        'distance': distance_results,
    }

    output_path = Path(__file__).parent.parent.parent / 'output' / 'robustness_dm_results.json'
    output_path.parent.mkdir(parents=True, exist_ok=True)

    def convert(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert(item) for item in obj]
        return obj

    all_results = convert(all_results)

    with open(output_path, 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"\nResults saved to: {output_path}")


if __name__ == '__main__':
    main()
