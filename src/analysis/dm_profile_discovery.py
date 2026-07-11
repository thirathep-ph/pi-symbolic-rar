"""
DM Profile Discovery with PySR
===============================
Use PySR to discover the DM halo profile formula directly from data.
No assumption of NFW, Burkert, or Einasto forms.

Features: R, Vobs, Vgas, Vdisk, Vbul, SBdisk, SBbul, D
Target: Vdm
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from pysr import PySRRegressor
from sklearn.metrics import r2_score
from scipy.optimize import curve_fit
import pickle
import time
import sys
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, str(Path(__file__).parent.parent))
from data.load_sparc import parse_mass_models, compute_derived_quantities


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


def einasto_vcirc(R, Vmax, Rmax, n):
    x = R / Rmax
    exponent = - (2 * n / 3) * (x**(1/n) - 1)
    return Vmax * np.sqrt(x) * np.exp(exponent)


def prepare_dm_data(df):
    """Prepare DM data for PySR."""
    print("=" * 70)
    print("DM Profile Discovery")
    print("=" * 70)
    
    df_ml = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)
    mask = df_ml['Vdm'].notna() & (df_ml['Vdm'] > 0)
    df_dm = df_ml[mask].copy()
    
    # Features (log space)
    df_dm['logR'] = np.log10(df_dm['R'])
    df_dm['logVobs'] = np.log10(df_dm['Vobs'])
    df_dm['logVgas'] = np.log10(np.maximum(df_dm['Vgas'], 1e-10))
    df_dm['logVdisk'] = np.log10(np.maximum(df_dm['Vdisk'], 1e-10))
    df_dm['logVbul'] = np.log10(np.maximum(df_dm['Vbul'], 1e-10))
    df_dm['logSBdisk'] = np.log10(df_dm['SBdisk'] + 1)
    df_dm['logSBbul'] = np.log10(df_dm['SBbul'] + 1)
    df_dm['logD'] = np.log10(df_dm['D'])
    df_dm['logVdm'] = np.log10(df_dm['Vdm'])
    
    feature_cols = ['logR', 'logVobs', 'logVgas', 'logVdisk', 'logVbul', 
                    'logSBdisk', 'logSBbul', 'logD']
    
    X = df_dm[feature_cols].values
    y = df_dm['logVdm'].values
    galaxy_ids = df_dm['ID'].values
    
    print(f"Data points: {len(y)}")
    print(f"Features ({len(feature_cols)}):")
    for i, col in enumerate(feature_cols):
        print(f"  x{i}: {col}")
    
    return X, y, galaxy_ids, feature_cols, df_dm


def run_pysr_dm(X_train, y_train, feature_names, output_dir):
    """Run PySR to discover DM profile."""
    print("\n" + "=" * 70)
    print("PySR: DM Profile Discovery")
    print("=" * 70)
    
    model = PySRRegressor(
        niterations=200,
        binary_operators=["+", "-", "*", "/", "^"],
        unary_operators=["exp", "log", "sqrt", "abs"],
        constraints={"^": (-1, 1)},
        nested_constraints={"exp": {"exp": 0, "log": 0}, "log": {"log": 0, "exp": 0}},
        complexity_of_operators={"/": 2, "^": 2, "exp": 3, "log": 3, "sqrt": 2},
        maxsize=30, populations=15, model_selection="best",
        verbosity=1, parsimony=0.001, turbo=True,
        batching=True, batch_size=500,
        variable_names=feature_names,
    )
    
    print(f"Training with {len(X_train)} points, {X_train.shape[1]} features")
    start = time.time()
    model.fit(X_train, y_train)
    elapsed = time.time() - start
    
    print(f"\nCompleted in {elapsed:.1f}s")
    print(f"Best equation: {model.sympy()}")
    
    model_path = Path(output_dir) / 'pysr_models' / 'dm_profile_discovery.pkl'
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"Saved to {model_path}")
    
    return model


def compare_with_known_profiles(df_dm, output_dir):
    """Compare PySR result with known profiles."""
    print("\n" + "=" * 70)
    print("Comparison with Known Profiles")
    print("=" * 70)
    
    results = []
    for gal_id in df_dm['ID'].unique():
        gal = df_dm[df_dm['ID'] == gal_id].sort_values('R')
        R = gal['R'].values
        Vdm = gal['Vdm'].values
        
        if len(R) < 5:
            continue
        
        gal_result = {'ID': gal_id, 'n': len(R)}
        
        # NFW
        try:
            popt, _ = curve_fit(lambda R, V200, c: nfw_vcirc(R, V200, c, R200=200),
                              R, Vdm, p0=[np.max(Vdm), 5],
                              bounds=([10, 1], [500, 50]), maxfev=5000)
            rms = np.sqrt(np.mean((nfw_vcirc(R, *popt, R200=200) - Vdm)**2))
            gal_result['nfw_rms'] = rms
        except:
            gal_result['nfw_rms'] = np.nan
        
        # Burkert
        try:
            popt, _ = curve_fit(burkert_vcirc, R, Vdm,
                              p0=[np.max(Vdm), np.max(R)/2],
                              bounds=([10, 0.1], [500, 100]), maxfev=5000)
            rms = np.sqrt(np.mean((burkert_vcirc(R, *popt) - Vdm)**2))
            gal_result['burk_rms'] = rms
        except:
            gal_result['burk_rms'] = np.nan
        
        # Einasto
        try:
            popt, _ = curve_fit(einasto_vcirc, R, Vdm,
                              p0=[np.max(Vdm), np.max(R)/2, 2.0],
                              bounds=([10, 0.1, 0.3], [500, 100, 10]), maxfev=5000)
            rms = np.sqrt(np.mean((einasto_vcirc(R, *popt) - Vdm)**2))
            gal_result['einasto_rms'] = rms
            gal_result['einasto_n'] = popt[2]
        except:
            gal_result['einasto_rms'] = np.nan
            gal_result['einasto_n'] = np.nan
        
        results.append(gal_result)
    
    rdf = pd.DataFrame(results)
    
    print(f"\nGalaxies: {len(rdf)}")
    print(f"\n{'Profile':<12} {'Mean RMS':<12} {'Median RMS':<12}")
    print("-" * 36)
    for p in ['nfw', 'burk', 'einasto']:
        col = f'{p}_rms'
        print(f"{p:<12} {rdf[col].mean():<12.1f} {rdf[col].median():<12.1f}")
    
    # Best profile counts
    best_cols = [c for c in rdf.columns if 'rms' in c]
    best_profile = rdf[best_cols].idxmin(axis=1)
    print(f"\nBest profile counts:")
    for p in best_cols:
        print(f"  {p}: {(best_profile == p).sum()}")
    
    return rdf


def print_best_equations(model, top_n=10):
    """Print best equations."""
    print("\n" + "=" * 70)
    print(f"Top {top_n} DM Profile Equations")
    print("=" * 70)
    eqs = model.equations_.head(top_n)
    for i, (_, row) in enumerate(eqs.iterrows()):
        print(f"\n{i+1}. Complexity={row['complexity']}, Score={row['score']:.4f}")
        print(f"   {row['sympy_format']}")


def main():
    base_dir = Path(__file__).parent.parent.parent
    data_path = base_dir / 'data' / 'sparc' / 'MassModels_Lelli2016c.mrt'
    output_dir = base_dir / 'output'
    
    print("Loading SPARC data...")
    df = parse_mass_models(str(data_path))
    
    # Prepare data
    X, y, galaxy_ids, feature_names, df_dm = prepare_dm_data(df)
    
    # Split
    np.random.seed(42)
    unique_gal = np.unique(galaxy_ids)
    n_test = max(1, int(len(unique_gal) * 0.2))
    test_gal = set(np.random.choice(unique_gal, n_test, replace=False))
    train_mask = np.array([g not in test_gal for g in galaxy_ids])
    
    X_train, X_test = X[train_mask], X[~train_mask]
    y_train, y_test = y[train_mask], y[~train_mask]
    
    print(f"Train: {len(X_train)}, Test: {len(X_test)}")
    
    # Run PySR
    model = run_pysr_dm(X_train, y_train, feature_names, str(output_dir))
    
    # Print equations
    print_best_equations(model)
    
    # Evaluate
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(np.mean((y_test - y_pred)**2))
    print(f"\nTest R² = {r2:.4f}, RMSE = {rmse:.4f}")
    
    # Compare with known profiles
    rdf = compare_with_known_profiles(df_dm, output_dir)
    
    return model, rdf


if __name__ == '__main__':
    model, rdf = main()
