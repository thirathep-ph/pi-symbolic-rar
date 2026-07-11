"""
Cosmological Equation: Multi-Feature Symbolic Regression
=========================================================
Give PySR ALL features to find the one equation that explains everything.

Features: g_bar, R, gas_fraction, SB_disk, Vdisk, Vbul, D
Target: g_obs

If PySR finds a simple equation with no residual structure,
that's the "cosmological equation"!
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from pysr import PySRRegressor
import pickle
import time
import sys
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, str(Path(__file__).parent.parent))
from data.load_sparc import parse_mass_models, compute_derived_quantities

A0 = 1.2e-10


def prepare_multi_feature_data(df):
    """Prepare data with ALL features for PySR."""
    print("=" * 70)
    print("Preparing Multi-Feature Data")
    print("=" * 70)
    
    df_ml = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)
    
    # Filter valid data
    mask = (df_ml['g_bar'] > 1e-13) & (df_ml['g_obs'] > 1e-13)
    df_fit = df_ml[mask].copy()
    
    # Features (all in log space for numerical stability)
    df_fit['log_g_bar'] = np.log10(df_fit['g_bar'])
    df_fit['log_R'] = np.log10(df_fit['R'])
    df_fit['log_SBdisk'] = np.log10(df_fit['SBdisk'] + 1)
    df_fit['log_SBbul'] = np.log10(df_fit['SBbul'] + 1)
    df_fit['log_Vdisk'] = np.log10(np.maximum(df_fit['Vdisk'], 1e-10))
    df_fit['log_Vbul'] = np.log10(np.maximum(df_fit['Vbul'], 1e-10))
    df_fit['log_Vgas'] = np.log10(np.maximum(df_fit['Vgas'], 1e-10))
    df_fit['log_D'] = np.log10(df_fit['D'])
    
    # Gas fraction
    df_fit['gas_frac'] = df_fit['Vgas']**2 / (df_fit['Vobs']**2 + 1e-10)
    
    # Target
    df_fit['log_g_obs'] = np.log10(df_fit['g_obs'])
    
    # Feature matrix
    feature_cols = [
        'log_g_bar', 'log_R', 'gas_frac', 
        'log_SBdisk', 'log_SBbul',
        'log_Vdisk', 'log_Vbul', 'log_Vgas',
        'log_D'
    ]
    
    X = df_fit[feature_cols].values
    y = df_fit['log_g_obs'].values
    galaxy_ids = df_fit['ID'].values
    
    print(f"Data points: {len(y)}")
    print(f"Features ({len(feature_cols)}):")
    for i, col in enumerate(feature_cols):
        print(f"  x{i}: {col}")
    print(f"Target: log10(g_obs)")
    
    return X, y, galaxy_ids, feature_cols


def train_test_split_by_galaxy(X, y, galaxy_ids, test_frac=0.2):
    """Split by galaxy."""
    np.random.seed(42)
    unique_galaxies = np.unique(galaxy_ids)
    n_test = max(1, int(len(unique_galaxies) * test_frac))
    test_galaxies = set(np.random.choice(unique_galaxies, n_test, replace=False))
    train_mask = np.array([g not in test_galaxies for g in galaxy_ids])
    test_mask = ~train_mask
    return (X[train_mask], X[test_mask], 
            y[train_mask], y[test_mask],
            np.unique(galaxy_ids[train_mask]),
            np.array(list(test_galaxies)))


def run_pysr_multi(X_train, y_train, feature_names, output_dir):
    """Run PySR with multiple features."""
    print("\n" + "=" * 70)
    print("PySR: Multi-Feature Cosmological Equation")
    print("=" * 70)
    
    model = PySRRegressor(
        niterations=200,
        binary_operators=["+", "-", "*", "/", "^"],
        unary_operators=["exp", "log", "sqrt", "abs"],
        constraints={"^": (-1, 1)},
        nested_constraints={
            "exp": {"exp": 0, "log": 0},
            "log": {"log": 0, "exp": 0},
        },
        complexity_of_operators={"/": 2, "^": 2, "exp": 3, "log": 3, "sqrt": 2},
        maxsize=30,
        populations=15,
        model_selection="best",
        verbosity=1,
        parsimony=0.001,
        turbo=True,
        batching=True,
        batch_size=500,
        variable_names=feature_names,
    )
    
    print(f"Training with {len(X_train)} data points, {X_train.shape[1]} features")
    print(f"Iterations: 200")
    
    start = time.time()
    model.fit(X_train, y_train)
    elapsed = time.time() - start
    
    print(f"\nCompleted in {elapsed:.1f}s")
    print(f"Best equation: {model.sympy()}")
    
    # Save
    model_path = Path(output_dir) / 'pysr_models' / 'cosmological_equation.pkl'
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"Saved to {model_path}")
    
    return model


def evaluate_multi(model, X_test, y_test, feature_names, output_dir):
    """Evaluate multi-feature model."""
    from sklearn.metrics import r2_score
    
    y_pred = model.predict(X_test)
    
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(np.mean((y_test - y_pred)**2))
    residual = y_test - y_pred
    
    print(f"\n" + "=" * 70)
    print(f"Multi-Feature Model Performance")
    print(f"=" * 70)
    print(f"R² = {r2:.4f}")
    print(f"RMSE = {rmse:.4f}")
    print(f"Residual std = {np.std(residual):.4f}")
    
    # Compare with single-feature RAR
    # Single feature: log10(g_obs) = 0.664*log10(g_bar) - 3.128
    log_g_bar_test = X_test[:, 0]  # First feature is log_g_bar
    y_pred_single = 0.664 * log_g_bar_test - 3.128
    r2_single = r2_score(y_test, y_pred_single)
    rmse_single = np.sqrt(np.mean((y_test - y_pred_single)**2))
    
    print(f"\nComparison with single-feature RAR:")
    print(f"  Single-feature R² = {r2_single:.4f}, RMSE = {rmse_single:.4f}")
    print(f"  Multi-feature  R² = {r2:.4f}, RMSE = {rmse:.4f}")
    print(f"  Improvement: ΔR² = {r2 - r2_single:.4f}")
    
    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    ax = axes[0]
    ax.scatter(y_test, y_pred, alpha=0.2, s=3)
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=1)
    ax.set_xlabel('Actual log10(g_obs)')
    ax.set_ylabel('Predicted log10(g_obs)')
    ax.set_title(f'Multi-Feature PySR (R² = {r2:.4f})')
    
    ax = axes[1]
    ax.scatter(y_test, residual, alpha=0.2, s=3)
    ax.axhline(y=0, color='r', linestyle='-', lw=1)
    ax.set_xlabel('Actual log10(g_obs)')
    ax.set_ylabel('Residual')
    ax.set_title(f'Residuals (std = {np.std(residual):.4f})')
    
    plt.tight_layout()
    fig_path = Path(output_dir) / 'figures' / 'fig22_cosmological_equation.png'
    plt.savefig(fig_path, dpi=150)
    print(f"\nSaved: {fig_path}")
    plt.close()
    
    return r2, rmse


def print_best_equations(model, top_n=15):
    """Print best equations."""
    print("\n" + "=" * 70)
    print(f"Top {top_n} Equations")
    print("=" * 70)
    
    eqs = model.equations_.head(top_n)
    for i, (_, row) in enumerate(eqs.iterrows()):
        print(f"\n{i+1}. Complexity={row['complexity']}, Score={row['score']:.4f}")
        print(f"   {row['sympy_format']}")
        if 'loss' in row:
            print(f"   Loss: {row['loss']:.6f}")


def main():
    base_dir = Path(__file__).parent.parent.parent
    data_path = base_dir / 'data' / 'sparc' / 'MassModels_Lelli2016c.mrt'
    output_dir = base_dir / 'output'
    
    print("Loading SPARC data...")
    df = parse_mass_models(str(data_path))
    
    # Prepare multi-feature data
    X, y, galaxy_ids, feature_names = prepare_multi_feature_data(df)
    
    # Split
    X_train, X_test, y_train, y_test, train_gal, test_gal = \
        train_test_split_by_galaxy(X, y, galaxy_ids)
    
    print(f"\nTrain: {len(X_train)} points, Test: {len(X_test)} points")
    
    # Run PySR
    model = run_pysr_multi(X_train, y_train, feature_names, str(output_dir))
    
    # Print equations
    print_best_equations(model)
    
    # Evaluate
    r2, rmse = evaluate_multi(model, X_test, y_test, feature_names, str(output_dir))
    
    return model, r2, rmse


if __name__ == '__main__':
    model, r2, rmse = main()
