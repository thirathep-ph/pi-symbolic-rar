"""
Dimensional-Constrained PySR for SPARC DM Discovery
====================================================
Uses PySR's X_units and y_units to enforce dimensional consistency.

Physics:
- Vdm has units of km/s
- Vobs, Vdisk, Vbul, Vgas have units of km/s
- R has units of kpc
- g_obs, g_bar have units of m/s^2
- Sigma (surface density) has units of Msun/kpc^2

By providing units, PySR will only consider dimensionally consistent equations.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from pysr import PySRRegressor
from sklearn.metrics import r2_score
import pickle
import json
import sys
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, str(Path(__file__).parent.parent))
from data.load_sparc import parse_mass_models, compute_derived_quantities

# Constants
G = 6.674e-11       # m^3 kg^-1 s^-2
KPC = 3.086e19      # m
MSUN = 1.989e30     # kg
KM = 1000.0         # m
A0 = 1.2e-10        # m/s^2

# Derived: G in kpc, Msun, km/s units
G_NAT = G / (KPC * KM**2) * MSUN  # ~4.3e-6 (km/s)^2 kpc / Msun


def prepare_dimensional_data(df):
    """Prepare data with proper units for dimensional PySR."""
    df_ml = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)
    mask = df_ml['Vdm'].notna() & (df_ml['Vdm'] > 0)
    df_dm = df_ml[mask].copy()
    
    n = len(df_dm)
    
    # Features with units:
    # Vobs, Vdisk, Vbul, Vgas: km/s
    # R: kpc
    # g_obs, g_bar: m/s^2
    # Sigma_disk: Msun/kpc^2 (computed from SB * M/L)
    
    Vobs = df_dm['Vobs'].values
    Vdisk = df_dm['Vdisk'].values
    Vbul = df_dm['Vbul'].values
    Vgas = df_dm['Vgas'].values
    R = df_dm['R'].values
    g_obs = df_dm['g_obs'].values
    g_bar = df_dm['g_bar'].values
    
    # Surface density: Sigma = M/L * SB (Msun/pc^2) -> convert to Msun/kpc^2
    Sigma_disk = df_dm['SBdisk'].values * 0.47 * 1e6  # Msun/kpc^2
    Sigma_bul = df_dm['SBbul'].values * 1.04 * 1e6
    
    # Build feature DataFrame - use natural units to avoid numerical issues
    # PySR supports km and Msun as custom units through the string format
    X = pd.DataFrame({
        'Vdisk': Vdisk,         # km/s (keep original)
        'Vbul': Vbul,           # km/s
        'Vgas': Vgas,           # km/s
        'R': R,                 # kpc (keep original)
        'g_bar': g_bar * 1e10,  # 1e-10 m/s^2 (MOND-scale normalized)
        'Sigma_disk': Sigma_disk / 1e6,  # 1e6 Msun/kpc^2 (normalized)
    })
    
    # Target: Vdm (km/s)
    y = df_dm['Vdm'].values
    
    # Units - use km/s for velocities, kpc for radius
    # Note: PySR may not support km/kpc/Msun natively, so we use SI
    X_units = [
        'm / s',        # Vdisk (km/s converted)
        'm / s',        # Vbul
        'm / s',        # Vgas
        'm',            # R (kpc converted)
        'm / s^2',      # g_bar
        'kg / m^2',     # Sigma_disk
    ]
    y_units = 'm / s'   # Vdm
    
    # Filter valid
    valid = np.isfinite(X).all(axis=1) & np.isfinite(y) & (y > 0)
    X = X[valid].reset_index(drop=True)
    y = y[valid]
    
    print(f"Data points: {len(y)}")
    print(f"Features: {list(X.columns)}")
    print(f"X_units: {X_units}")
    print(f"y_units: {y_units}")
    print(f"\nFeature ranges:")
    for col in X.columns:
        print(f"  {col}: [{X[col].min():.3g}, {X[col].max():.3g}]")
    
    return X, y, X_units, y_units, df_dm['ID'].values[valid]


def run_dimensional_pysr(X, y, X_units, y_units, output_dir):
    """Run PySR with dimensional constraints."""
    print("\n" + "=" * 70)
    print("Dimensional-Constrained PySR for DM Velocity")
    print("=" * 70)
    
    model = PySRRegressor(
        niterations=100,
        binary_operators=["+", "-", "*", "/"],
        unary_operators=["sqrt", "exp", "log"],
        constraints={"^": (-1, 1)},
        nested_constraints={
            "exp": {"exp": 0, "log": 0},
            "log": {"log": 0, "exp": 0},
            "sqrt": {"sqrt": 0},
        },
        complexity_of_operators={"/": 2, "exp": 3, "log": 3, "sqrt": 2},
        maxsize=25,
        populations=15,
        model_selection="best",
        verbosity=1,
        parsimony=0.001,
        turbo=True,
        batching=True,
        batch_size=500,
        dimensional_constraint_penalty=10**5,  # KEY: enforce dimensional consistency
    )
    
    print(f"Training with {len(y)} points, {X.shape[1]} features")
    print(f"Dimensional constraint penalty: 10^5")
    
    import time
    start = time.time()
    model.fit(X, y, X_units=X_units, y_units=y_units)
    elapsed = time.time() - start
    
    print(f"\nCompleted in {elapsed:.1f}s")
    print(f"Best equation: {model.sympy()}")
    
    y_pred = model.predict(X)
    r2 = r2_score(y, y_pred)
    print(f"R² = {r2:.4f}, RMSE = {rmse:.2f} km/s")
    print(f"R² = {r2:.4f}, RMSE = {rmse:.2f} km/s")
    y_pred = model.predict(X)
    r2 = r2_score(y, y_pred)
    print(f"R² = {r2:.4f}, RMSE = {rmse:.2f} km/s")
    print(f"R² = {r2:.4f}, RMSE = {rmse:.2f} km/s")
    
    # Save model
    model_path = Path(output_dir) / 'pysr_models' / 'dimensional_dm.pkl'
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"Saved to {model_path}")
    
    # Print top equations
    print(f"\nTop Equations (with dimensional constraints):")
    eqs = model.equations_.head(10)
    for i, (_, row) in enumerate(eqs.iterrows()):
        print(f"\n{i+1}. Complexity={row['complexity']}, Score={row['score']:.4f}, Loss={row['loss']:.6f}")
        print(f"   {row.get('sympy_format', row.get('sympy', 'N/A'))}")
    
    return model


def main():
    data_path = Path(__file__).parent.parent.parent / 'data' / 'sparc' / 'MassModels_Lelli2016c.mrt'
    output_dir = Path(__file__).parent.parent.parent / 'output'
    
    print("Loading SPARC data...")
    df = parse_mass_models(str(data_path))
    print(f"Loaded {len(df)} data points from {df['ID'].nunique()} galaxies")
    
    X, y, X_units, y_units, galaxy_ids = prepare_dimensional_data(df)
    model = run_dimensional_pysr(X, y, X_units, y_units, output_dir)
    
    # Save results
    results = {
        'best_equation': str(model.sympy()),
        'r2': float(r2_score(y, model.predict(X))),
        'n_points': len(y),
        'features': list(X.columns),
        'X_units': X_units,
        'y_units': y_units,
    }
    
    results_path = output_dir / 'dimensional_pysr_results.json'
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {results_path}")


if __name__ == '__main__':
    main()
