"""
Dimensional-Constrained PySR for SPARC DM Discovery v2
=======================================================
Fixes: proper SI units, correct RMSE calculation, better numerical stability.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from pysr import PySRRegressor
from sklearn.metrics import r2_score
import pickle
import json
import time
import warnings
warnings.filterwarnings('ignore')

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from data.load_sparc import parse_mass_models, compute_derived_quantities

# Constants for unit conversion
M_PER_KPC = 3.08567758128e19
M_PER_KM = 1000.0
KG_PER_MSUN = 1.98847e30


def prepare_data(df):
    """Prepare data in SI units."""
    df_ml = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)
    mask = df_ml['Vdm'].notna() & (df_ml['Vdm'] > 0)
    dm = df_ml[mask].copy()

    Vdisk = dm['Vdisk'].values * M_PER_KM        # m/s
    Vbul = dm['Vbul'].values * M_PER_KM          # m/s
    Vgas = dm['Vgas'].values * M_PER_KM          # m/s
    R = dm['R'].values * M_PER_KPC               # m
    g_bar = dm['g_bar'].values                   # m/s^2
    Sigma_disk = dm['SBdisk'].values * 0.47 * KG_PER_MSUN / M_PER_KPC**2  # kg/m^2

    X = pd.DataFrame({
        'Vdisk': Vdisk,
        'Vbul': Vbul,
        'Vgas': Vgas,
        'R': R,
        'g_bar': g_bar,
        'Sigma_disk': Sigma_disk,
    })
    y = dm['Vdm'].values * M_PER_KM  # m/s

    X_units = ['m / s', 'm / s', 'm / s', 'm', 'm / s^2', 'kg / m^2']
    y_units = 'm / s'

    valid = np.isfinite(X).all(axis=1) & np.isfinite(y) & (y > 0)
    X = X[valid].reset_index(drop=True)
    y = y[valid]

    print(f"Points: {len(y)}")
    for col in X.columns:
        print(f"  {col}: [{X[col].min():.3e}, {X[col].max():.3e}]")
    print(f"  Vdm: [{y.min():.3e}, {y.max():.3e}] m/s")

    return X, y, X_units, y_units


def run_pysr(X, y, X_units, y_units, penalty, output_dir):
    """Run PySR with given dimensional constraint penalty."""
    print(f"\n{'='*60}")
    print(f"PySR with dimensional_constraint_penalty={penalty:.0e}")
    print(f"{'='*60}")

    model = PySRRegressor(
        niterations=100,
        binary_operators=["+", "-", "*", "/"],
        unary_operators=["sqrt", "log", "exp"],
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
        dimensional_constraint_penalty=penalty,
    )

    start = time.time()
    model.fit(X, y, X_units=X_units, y_units=y_units)
    elapsed = time.time() - start

    y_pred = model.predict(X)
    r2 = r2_score(y, y_pred)
    rmse_m = np.sqrt(np.mean((y - y_pred)**2))
    rmse_kms = rmse_m / M_PER_KM

    print(f"\nCompleted in {elapsed:.1f}s")
    print(f"Best: {model.sympy()}")
    print(f"R² = {r2:.4f}, RMSE = {rmse_kms:.2f} km/s")

    # Top equations
    print(f"\nTop equations:")
    for i, (_, row) in enumerate(model.equations_.head(10).iterrows()):
        print(f"  {i+1}. C={row['complexity']}, L={row['loss']:.4f}: {row.get('sympy_format', 'N/A')}")

    return model, r2, rmse_kms


def main():
    data_path = Path(__file__).parent.parent.parent / 'data' / 'sparc' / 'MassModels_Lelli2016c.mrt'
    output_dir = Path(__file__).parent.parent.parent / 'output'

    print("Loading SPARC data...")
    df = parse_mass_models(str(data_path))
    X, y, X_units, y_units = prepare_data(df)

    # Run with different penalties
    results = {}
    for penalty in [10**5, 10**3, 10**1]:
        model, r2, rmse = run_pysr(X, y, X_units, y_units, penalty, output_dir)
        results[f"penalty_{penalty:.0e}"] = {
            'r2': float(r2),
            'rmse_kms': float(rmse),
            'best_equation': str(model.sympy()),
        }

        # Save model
        model_path = output_dir / 'pysr_models' / f'dimensional_dm_p{penalty:.0e}.pkl'
        model_path.parent.mkdir(parents=True, exist_ok=True)
        with open(model_path, 'wb') as f:
            pickle.dump(model, f)

    # Save results
    results_path = output_dir / 'dimensional_pysr_v2_results.json'
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {results_path}")


if __name__ == '__main__':
    main()
