"""
Dimensional Analysis with PySR
===============================
Re-run PySR with dimensional constraints to ensure equations have correct units.

Units:
- g_obs, g_bar: m/s^2
- gas_frac: dimensionless
- Vdm, Vobs, Vdisk, Vbul: km/s
- R: kpc
"""

import numpy as np
import pandas as pd
from pathlib import Path
from pysr import PySRRegressor
from sklearn.metrics import r2_score
import pickle
import time
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from data.load_sparc import parse_mass_models, compute_derived_quantities


def run_dimensional_pysr_rar(df, output_dir):
    """RAR with dimensional constraints."""
    print("=" * 70)
    print("Dimensional PySR: RAR")
    print("=" * 70)
    
    df_ml = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)
    mask = (df_ml['g_bar'] > 1e-13) & (df_ml['g_obs'] > 1e-13)
    df_fit = df_ml[mask].copy()
    
    # Use normalized units (g/A0) for numerical stability
    A0 = 1.2e-10
    X = (df_fit['g_bar'].values / A0).reshape(-1, 1)
    y = (df_fit['g_obs'].values / A0)
    
    # Add gas fraction as second feature
    gas_frac = (df_fit['Vgas']**2 / (df_fit['Vobs']**2 + 1e-10)).values.reshape(-1, 1)
    X = np.hstack([X, gas_frac])
    
    # Split
    galaxy_ids = df_fit['ID'].values
    np.random.seed(42)
    unique_gal = np.unique(galaxy_ids)
    n_test = max(1, int(len(unique_gal) * 0.2))
    test_gal = set(np.random.choice(unique_gal, n_test, replace=False))
    train_mask = np.array([g not in test_gal for g in galaxy_ids])
    
    X_train, X_test = X[train_mask], X[~train_mask]
    y_train, y_test = y[train_mask], y[~train_mask]
    
    model = PySRRegressor(
        niterations=100,
        binary_operators=["+", "-", "*", "/"],
        unary_operators=["exp", "log", "sqrt"],
        complexity_of_operators={"/": 2, "exp": 3, "log": 3, "sqrt": 2},
        maxsize=20, populations=15, model_selection="best",
        verbosity=1, parsimony=0.001, turbo=True,
        batching=True, batch_size=500,
        variable_names=["g_bar/A0", "gas_frac"],
        # Dimensional constraint
        dimensional_constraint_penalty=100,
        units={
            "g_bar/A0": "dimensionless",
            "gas_frac": "dimensionless",
        },
    )
    
    print(f"Training with {len(X_train)} points, 2 features")
    print("Dimensional constraint: all terms must be dimensionless")
    
    start = time.time()
    model.fit(X_train, y_train)
    elapsed = time.time() - start
    
    print(f"\nCompleted in {elapsed:.1f}s")
    print(f"Best equation (normalized): {model.sympy()}")
    
    # Evaluate
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(np.mean((y_test - y_pred)**2))
    print(f"Test R² = {r2:.4f}, RMSE = {rmse:.4f}")
    
    # Save
    model_path = Path(output_dir) / 'pysr_models' / 'dimensional_rar.pkl'
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    
    # Print equations
    print("\n" + "=" * 70)
    print("Top Equations (with dimensional constraints)")
    print("=" * 70)
    eqs = model.equations_.head(10)
    for i, (_, row) in enumerate(eqs.iterrows()):
        print(f"\n{i+1}. Complexity={row['complexity']}, Score={row['score']:.4f}")
        print(f"   {row['sympy_format']}")
    
    return model


def run_dimensional_pysr_dm(df, output_dir):
    """DM profile with dimensional constraints."""
    print("\n" + "=" * 70)
    print("Dimensional PySR: DM Profile")
    print("=" * 70)
    
    df_ml = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)
    mask = df_ml['Vdm'].notna() & (df_ml['Vdm'] > 0)
    df_dm = df_ml[mask].copy()
    
    # Features in log space (dimensionless)
    X = np.column_stack([
        np.log10(df_dm['Vobs']),      # x0: log10(Vobs)
        np.log10(np.maximum(df_dm['Vdisk'], 1e-10)),  # x1: log10(Vdisk)
        np.log10(np.maximum(df_dm['Vbul'], 1e-10)),   # x2: log10(Vbul)
    ])
    y = np.log10(df_dm['Vdm'])  # log10(Vdm)
    
    # Split
    galaxy_ids = df_dm['ID'].values
    np.random.seed(42)
    unique_gal = np.unique(galaxy_ids)
    n_test = max(1, int(len(unique_gal) * 0.2))
    test_gal = set(np.random.choice(unique_gal, n_test, replace=False))
    train_mask = np.array([g not in test_gal for g in galaxy_ids])
    
    X_train, X_test = X[train_mask], X[~train_mask]
    y_train, y_test = y[train_mask], y[~train_mask]
    
    model = PySRRegressor(
        niterations=100,
        binary_operators=["+", "-", "*", "/", "^"],
        unary_operators=["exp", "log", "sqrt", "abs"],
        constraints={"^": (-1, 1)},
        complexity_of_operators={"/": 2, "^": 2, "exp": 3, "log": 3, "sqrt": 2},
        maxsize=25, populations=15, model_selection="best",
        verbosity=1, parsimony=0.001, turbo=True,
        batching=True, batch_size=500,
        variable_names=["logVobs", "logVdisk", "logVbul"],
    )
    
    print(f"Training with {len(X_train)} points, 3 features")
    
    start = time.time()
    model.fit(X_train, y_train)
    elapsed = time.time() - start
    
    print(f"\nCompleted in {elapsed:.1f}s")
    print(f"Best equation: {model.sympy()}")
    
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(np.mean((y_test - y_pred)**2))
    print(f"Test R² = {r2:.4f}, RMSE = {rmse:.4f}")
    
    model_path = Path(output_dir) / 'pysr_models' / 'dimensional_dm.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    
    print("\nTop Equations:")
    eqs = model.equations_.head(10)
    for i, (_, row) in enumerate(eqs.iterrows()):
        print(f"\n{i+1}. Complexity={row['complexity']}, Score={row['score']:.4f}")
        print(f"   {row['sympy_format']}")
    
    return model


def main():
    base_dir = Path(__file__).parent.parent.parent
    data_path = base_dir / 'data' / 'sparc' / 'MassModels_Lelli2016c.mrt'
    output_dir = base_dir / 'output'
    
    print("Loading SPARC data...")
    df = parse_mass_models(str(data_path))
    
    # RAR with dimensional constraints
    model_rar = run_dimensional_pysr_rar(df, output_dir)
    
    # DM profile with dimensional constraints
    model_dm = run_dimensional_pysr_dm(df, output_dir)


if __name__ == '__main__':
    main()
