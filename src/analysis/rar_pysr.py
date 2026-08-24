"""
RAR Discovery with PySR
=======================
Uses symbolic regression (PySR) to discover the Radial Acceleration Relation
from SPARC data: g_obs = f(g_bar)

Uses normalized units (g / a0 where a0 = 1.2e-10 m/s^2) for numerical stability.
Full PySR features: ^ operator, constraints, nested_constraints, all unary ops.

References:
    McGaugh, Lelli, Schombert (2016) - Radial Acceleration Relation
    https://ui.adsabs.harvard.edu/abs/2016PhRvL.117t1101M
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from pysr import PySRRegressor
import pickle
import time

# Import our data loader
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.data.load_sparc import load_sparc_data

# MOND acceleration scale (used only for normalization, not as an assumption)
A0 = 1.2e-10  # m/s^2


# McGaugh+2016 RAR formula (for comparison)
def mcgaug_rar(g_bar, g_dagger=1.2e-10):
    """
    McGaugh+2016 Radial Acceleration Relation.
    
    g_obs = g_bar / (1 - exp(-sqrt(g_bar / g_dagger)))
    
    Parameters
    ----------
    g_bar : array-like
        Baryonic acceleration in m/s^2
    g_dagger : float
        Characteristic acceleration scale (default 1.2e-10 m/s^2)
        
    Returns
    -------
    array-like
        Predicted observed acceleration
    """
    x = np.sqrt(g_bar / g_dagger)
    return g_bar / (1 - np.exp(-x))


def prepare_rar_data_normalized(df: pd.DataFrame) -> tuple:
    """
    Prepare data for RAR PySR fitting using normalized units.
    
    Normalize accelerations by A0 = 1.2e-10 m/s^2 so that values are O(1).
    This is purely for numerical stability - no physical assumption.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame from data_loader with derived quantities
        
    Returns
    -------
    tuple
        (X, y, galaxy_ids) where X = g_bar/A0, y = g_obs/A0
    """
    X = (df['g_bar'].values / A0).reshape(-1, 1)
    y = df['g_obs'].values / A0
    galaxy_ids = df['ID'].values
    
    return X, y, galaxy_ids


def train_test_split_by_galaxy(X, y, galaxy_ids, test_frac=0.2, random_state=42):
    """
    Split data by galaxy to avoid data leakage.
    
    Parameters
    ----------
    X : ndarray
        Features
    y : ndarray
        Targets
    galaxy_ids : ndarray
        Galaxy IDs for each data point
    test_frac : float
        Fraction of galaxies to use for testing
    random_state : int
        Random seed
        
    Returns
    -------
    tuple
        (X_train, X_test, y_train, y_test, train_galaxies, test_galaxies)
    """
    np.random.seed(random_state)
    unique_galaxies = np.unique(galaxy_ids)
    n_test = max(1, int(len(unique_galaxies) * test_frac))
    test_galaxies = set(np.random.choice(unique_galaxies, n_test, replace=False))
    
    train_mask = np.array([g not in test_galaxies for g in galaxy_ids])
    test_mask = ~train_mask
    
    return (X[train_mask], X[test_mask], 
            y[train_mask], y[test_mask],
            np.unique(galaxy_ids[train_mask]),
            np.array(list(test_galaxies)))


def run_pysr_rar(X_train, y_train, output_dir: str = None,
                 niterations: int = 500) -> PySRRegressor:
    """
    Run PySR to discover the RAR equation.
    
    Full configuration with all PySR features:
    - ^ operator with constraints (exponent must be constant)
    - nested_constraints to prevent unphysical nesting
    - All unary operators: exp, log, sqrt, abs
    - Complexity weighting for expensive operators
    
    Parameters
    ----------
    X_train : ndarray
        Training features (g_bar/A0, dimensionless)
    y_train : ndarray
        Training targets (g_obs/A0, dimensionless)
    output_dir : str
        Directory to save PySR model
    niterations : int
        Number of PySR iterations
        
    Returns
    -------
    PySRRegressor
        Trained PySR model
    """
    print("=" * 60)
    print("PySR: Discovering Radial Acceleration Relation")
    print("=" * 60)
    print("Using normalized units: g / A0 where A0 = 1.2e-10 m/s^2")
    print("Full configuration: ^, exp, log, sqrt, abs, constraints, nested_constraints")
    
    model = PySRRegressor(
        niterations=niterations,
        binary_operators=["+", "-", "*", "/", "^"],
        unary_operators=["exp", "log", "sqrt", "abs"],
        constraints={"^": (-1, 1)},  # exponent must be constant or variable
        nested_constraints={
            "exp": {"exp": 0, "log": 0},  # prevent exp(exp(...)), exp(log(...))
            "log": {"log": 0, "exp": 0},  # prevent log(log(...)), log(exp(...))
        },
        complexity_of_operators={
            "/": 2, "^": 2, "exp": 3, "log": 3, "sqrt": 2
        },
        maxsize=30,
        populations=15,
        model_selection="best",
        verbosity=1,
        parsimony=0.001,
        warm_start=False,
        turbo=True,
        random_state=42,
        batching=True,
        batch_size=500,
    )
    
    print(f"Training with {len(X_train)} data points...")
    print(f"Features: g_bar/A0 (dimensionless)")
    print(f"Target: g_obs/A0 (dimensionless)")
    print(f"Iterations: {niterations}")
    
    start_time = time.time()
    model.fit(X_train, y_train)
    elapsed = time.time() - start_time
    
    print(f"\nTraining completed in {elapsed:.1f} seconds")
    print(f"Best equation (normalized): {model.sympy()}")
    
    # Convert back to physical units
    best_eq = model.sympy()
    print(f"Best equation (physical): g_obs = A0 * ({best_eq})")
    print(f"  where A0 = {A0:.1e} m/s^2 and g_bar is in m/s^2")
    
    if hasattr(model, 'equations_') and len(model.equations_) > 0:
        print(f"Best complexity: {model.equations_.iloc[0]['complexity']}")
        print(f"Best score: {model.equations_.iloc[0]['score']}")
    
    # Save model
    if output_dir:
        output_path = Path(output_dir) / 'pysr_rar_model.pkl'
        with open(output_path, 'wb') as f:
            pickle.dump(model, f)
        print(f"Model saved to {output_path}")
    
    return model


def evaluate_rar(model: PySRRegulator, X_test, y_test) -> dict:
    """
    Evaluate PySR RAR model on test data.
    
    Parameters
    ----------
    model : PySRRegressor
        Trained PySR model
    X_test : ndarray
        Test features (g_bar/A0)
    y_test : ndarray
        Test targets (g_obs/A0)
        
    Returns
    -------
    dict
        Evaluation metrics
    """
    # PySR predictions (in normalized units)
    y_pred_pysr = model.predict(X_test)
    
    # McGaugh RAR predictions (in normalized units)
    g_bar_test = X_test.flatten() * A0  # convert back to m/s^2
    g_obs_mcgaug = mcgaug_rar(g_bar_test)
    y_pred_mcgaug = g_obs_mcgaug / A0  # convert to normalized
    
    # Metrics
    from sklearn.metrics import r2_score, mean_squared_error
    
    results = {
        'pysr_r2': r2_score(y_test, y_pred_pysr),
        'pysr_rmse': np.sqrt(mean_squared_error(y_test, y_pred_pysr)),
        'pysr_mae': np.mean(np.abs(y_test - y_pred_pysr)),
        'mcgaug_r2': r2_score(y_test, y_pred_mcgaug),
        'mcgaug_rmse': np.sqrt(mean_squared_error(y_test, y_pred_mcgaug)),
        'mcgaug_mae': np.mean(np.abs(y_test - y_pred_mcgaug)),
    }
    
    print("\n" + "=" * 60)
    print("RAR Evaluation Results (normalized units)")
    print("=" * 60)
    print(f"{'Metric':<20} {'PySR':<15} {'McGaugh+2016':<15}")
    print("-" * 50)
    print(f"{'R² Score':<20} {results['pysr_r2']:<15.4f} {results['mcgaug_r2']:<15.4f}")
    print(f"{'RMSE':<20} {results['pysr_rmse']:<15.4f} {results['mcgaug_rmse']:<15.4f}")
    print(f"{'MAE':<20} {results['pysr_mae']:<15.4f} {results['mcgaug_mae']:<15.4f}")
    print("=" * 60)
    
    return results


def plot_rar_results(model, X_train, y_train, X_test, y_test,
                     output_dir: str = None):
    """
    Plot RAR results.
    
    Parameters
    ----------
    model : PySRRegressor
        Trained PySR model
    X_train, y_train : ndarray
        Training data (normalized)
    X_test, y_test : ndarray
        Test data (normalized)
    output_dir : str
        Directory to save figures
    """
    sns.set_style("whitegrid")
    sns.set_context("paper", font_scale=1.5)
    
    # Combine predictions
    X_all = np.vstack([X_train, X_test])
    y_all = np.concatenate([y_train, y_test])
    y_pred_all = model.predict(X_all)
    
    # Convert from normalized to physical units (m/s^2)
    g_bar_all = X_all.flatten() * A0
    g_obs_all = y_all * A0
    g_obs_pred = y_pred_all * A0
    g_obs_mcgaug = mcgaug_rar(g_bar_all)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # Plot 1: g_obs vs g_bar (physical units, log-log)
    ax = axes[0, 0]
    ax.scatter(g_bar_all, g_obs_all, c='gray', alpha=0.3, s=5, label='SPARC data')
    
    # Sort for smooth curves
    sort_idx = np.argsort(g_bar_all)
    ax.plot(g_bar_all[sort_idx], g_obs_pred[sort_idx], 'b-', lw=2, label='PySR')
    ax.plot(g_bar_all[sort_idx], g_obs_mcgaug[sort_idx], 'r--', lw=2, label='McGaugh+2016')
    ax.plot(g_bar_all[sort_idx], g_bar_all[sort_idx], 'k:', lw=1, label='g_obs = g_bar')
    
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel(r'$g_{\rm bar}$ (m/s$^2$)')
    ax.set_ylabel(r'$g_{\rm obs}$ (m/s$^2$)')
    ax.set_title('Radial Acceleration Relation')
    ax.legend(fontsize=10)
    
    # Plot 2: Residuals vs g_bar (in log10 space)
    ax = axes[0, 1]
    log_g_bar = np.log10(g_bar_all)
    log_g_obs = np.log10(g_obs_all)
    log_g_obs_pred = np.log10(g_obs_pred)
    log_g_obs_mcgaug = np.log10(g_obs_mcgaug)
    
    residuals_pysr = log_g_obs - log_g_obs_pred
    residuals_mcgaug = log_g_obs - log_g_obs_mcgaug
    
    ax.scatter(g_bar_all, residuals_pysr, c='blue', alpha=0.3, s=5, label='PySR')
    ax.scatter(g_bar_all, residuals_mcgaug, c='red', alpha=0.3, s=5, label='McGaugh+2016')
    ax.axhline(y=0, color='k', linestyle='-', lw=1)
    
    ax.set_xscale('log')
    ax.set_xlabel(r'$g_{\rm bar}$ (m/s$^2$)')
    ax.set_ylabel(r'$\Delta \log_{10}(g_{\rm obs})$')
    ax.set_title('Residuals')
    ax.legend(fontsize=10)
    
    # Plot 3: Predicted vs Actual (log10 space)
    ax = axes[1, 0]
    ax.scatter(log_g_obs, log_g_obs_pred, c='blue', alpha=0.3, s=5, label='PySR')
    ax.scatter(log_g_obs, log_g_obs_mcgaug, c='red', alpha=0.3, s=5, label='McGaugh+2016')
    min_val = min(log_g_obs)
    max_val = max(log_g_obs)
    ax.plot([min_val, max_val], [min_val, max_val], 'k--', lw=1)
    
    ax.set_xlabel(r'$\log_{10}(g_{\rm obs})$ actual')
    ax.set_ylabel(r'$\log_{10}(g_{\rm obs})$ predicted')
    ax.set_title('Predicted vs Actual')
    ax.legend(fontsize=10)
    
    # Plot 4: PySR equation complexity vs score
    ax = axes[1, 1]
    eqs = model.equations_
    ax.plot(eqs['complexity'], eqs['score'], 'o-', markersize=4)
    ax.set_xlabel('Complexity')
    ax.set_ylabel('Score')
    ax.set_title('PySR: Complexity vs Score')
    
    plt.tight_layout()
    
    if output_dir:
        fig_path = Path(output_dir) / 'figures' / 'rar_results_full.png'
        fig_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(fig_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to {fig_path}")
    
    plt.show()
    
    return fig


def print_best_equations(model: PySRRegulator, top_n: int = 10):
    """
    Print the best equations found by PySR.
    
    Parameters
    ----------
    model : PySRRegulator
        Trained PySR model
    top_n : int
        Number of top equations to show
    """
    print("\n" + "=" * 60)
    print(f"Top {top_n} PySR Equations for RAR")
    print("=" * 60)
    print("(In normalized units: g_obs/A0 = f(g_bar/A0))")
    print()
    
    eqs = model.equations_.head(top_n)
    for i, (_, row) in enumerate(eqs.iterrows()):
        print(f"{i+1}. Complexity={row['complexity']}, Score={row['score']:.4f}")
        print(f"   Normalized: {row['sympy_format']}")
        print(f"   Physical:   g_obs = A0 * ({row['sympy_format']})")
        if 'loss' in row:
            print(f"   Loss: {row['loss']:.6f}")
        print()


def main():
    """Main function to run RAR discovery pipeline."""
    # Paths
    base_dir = Path(__file__).parent.parent.parent
    data_path = base_dir / 'data' / 'sparc' / 'MassModels_Lelli2016c.mrt'
    output_dir = base_dir / 'output'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load data
    print("Loading SPARC data...")
    df, summary = load_sparc_data(str(data_path))
    
    # Prepare RAR data (normalized units)
    X, y, galaxy_ids = prepare_rar_data_normalized(df)
    
    # Train/test split by galaxy
    X_train, X_test, y_train, y_test, train_gal, test_gal = \
        train_test_split_by_galaxy(X, y, galaxy_ids, test_frac=0.2)
    
    print(f"\nTrain galaxies: {len(train_gal)}, Test galaxies: {len(test_gal)}")
    print(f"Train points: {len(X_train)}, Test points: {len(X_test)}")
    print(f"Test galaxies: {test_gal[:5]}...")
    
    # Run PySR (full configuration)
    model = run_pysr_rar(X_train, y_train,
                          output_dir=str(output_dir),
                          niterations=500)
    
    # Print best equations
    print_best_equations(model, top_n=10)
    
    # Evaluate
    results = evaluate_rar(model, X_test, y_test)
    
    # Plot
    plot_rar_results(model, X_train, y_train, X_test, y_test,
                     output_dir=str(output_dir))
    
    return model, results


if __name__ == '__main__':
    model, results = main()
