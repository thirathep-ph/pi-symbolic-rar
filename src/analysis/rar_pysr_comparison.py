"""
RAR PySR Comparison: Log Space vs Normalized Units
===================================================
Runs PySR with both approaches and compares results.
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

sys.path.insert(0, str(Path(__file__).parent))
from data_loader import load_sparc_data

A0 = 1.2e-10  # m/s^2


def mcgaug_rar(g_bar, g_dagger=1.2e-10):
    x = np.sqrt(g_bar / g_dagger)
    return g_bar / (1 - np.exp(-x))


def train_test_split_by_galaxy(X, y, galaxy_ids, test_frac=0.2, random_state=42):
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


def run_pysr(X_train, y_train, mode_name: str, output_dir: str,
             niterations: int = 500):
    """Run PySR with full configuration."""
    print(f"\n{'='*60}")
    print(f"PySR: {mode_name}")
    print(f"{'='*60}")
    
    model = PySRRegressor(
        niterations=niterations,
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
        warm_start=False,
        turbo=True,
        random_state=42,
        batching=True,
        batch_size=500,
    )
    
    print(f"Training with {len(X_train)} data points...")
    print(f"Iterations: {niterations}")
    
    start_time = time.time()
    model.fit(X_train, y_train)
    elapsed = time.time() - start_time
    
    print(f"\nCompleted in {elapsed:.1f} seconds")
    
    # Save model
    model_path = Path(output_dir) / f'pysr_rar_{mode_name.lower().replace(" ", "_")}.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"Model saved to {model_path}")
    
    return model, elapsed


def evaluate_model(model, X_test, y_test, mode_name: str, is_log_space: bool):
    """Evaluate model and compare with McGaugh+2016."""
    from sklearn.metrics import r2_score, mean_squared_error
    
    y_pred = model.predict(X_test)
    
    # McGaugh RAR predictions
    if is_log_space:
        g_bar_test = 10**X_test.flatten()
        g_obs_mcgaug = mcgaug_rar(g_bar_test)
        y_mcgaug = np.log10(g_obs_mcgaug)
    else:
        g_bar_test = X_test.flatten() * A0
        g_obs_mcgaug = mcgaug_rar(g_bar_test)
        y_mcgaug = g_obs_mcgaug / A0
    
    results = {
        'mode': mode_name,
        'best_eq': str(model.sympy()),
        'r2': r2_score(y_test, y_pred),
        'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
        'mae': np.mean(np.abs(y_test - y_pred)),
        'mcgaug_r2': r2_score(y_test, y_mcgaug),
        'mcgaug_rmse': np.sqrt(mean_squared_error(y_test, y_mcgaug)),
        'mcgaug_mae': np.mean(np.abs(y_test - y_mcgaug)),
    }
    
    return results, y_pred


def print_comparison(results_list):
    """Print comparison table."""
    print("\n" + "=" * 70)
    print("COMPARISON: Log Space vs Normalized Units")
    print("=" * 70)
    
    for r in results_list:
        print(f"\n--- {r['mode']} ---")
        print(f"Best equation: {r['best_eq']}")
        print(f"{'Metric':<20} {'PySR':<15} {'McGaugh+2016':<15}")
        print("-" * 50)
        print(f"{'R² Score':<20} {r['r2']:<15.4f} {r['mcgaug_r2']:<15.4f}")
        print(f"{'RMSE':<20} {r['rmse']:<15.4f} {r['mcgaug_rmse']:<15.4f}")
        print(f"{'MAE':<20} {r['mae']:<15.4f} {r['mcgaug_mae']:<15.4f}")


def plot_comparison(models_data, X_test_dict, y_test_dict, output_dir: str):
    """Plot comparison of both approaches."""
    sns.set_style("whitegrid")
    sns.set_context("paper", font_scale=1.3)
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    colors = {'Log Space': 'blue', 'Normalized': 'green'}
    
    for idx, (mode_name, model) in enumerate(models_data.items()):
        X_test = X_test_dict[mode_name]
        y_test = y_test_dict[mode_name]
        y_pred = model.predict(X_test)
        is_log = 'Log' in mode_name
        
        # Convert to physical units for plotting
        if is_log:
            g_bar_phys = 10**X_test.flatten()
            g_obs_phys = 10**y_test
            g_obs_pred_phys = 10**y_pred
        else:
            g_bar_phys = X_test.flatten() * A0
            g_obs_phys = y_test * A0
            g_obs_pred_phys = y_pred * A0
        
        color = colors.get(mode_name, 'blue')
        
        # Plot 1: g_obs vs g_bar
        ax = axes[0, 0]
        if idx == 0:
            ax.scatter(g_bar_phys, g_obs_phys, c='gray', alpha=0.2, s=3, label='SPARC data')
        
        sort_idx = np.argsort(g_bar_phys)
        ax.plot(g_bar_phys[sort_idx], g_obs_pred_phys[sort_idx], 
                color=color, lw=2, label=f'PySR ({mode_name})')
        
        if idx == len(models_data) - 1:
            g_obs_mcgaug = mcgaug_rar(g_bar_phys)
            ax.plot(g_bar_phys[sort_idx], g_obs_mcgaug[sort_idx], 
                    'r--', lw=2, label='McGaugh+2016')
            ax.plot(g_bar_phys[sort_idx], g_bar_phys[sort_idx], 
                    'k:', lw=1, label='g_obs = g_bar')
            ax.set_xscale('log')
            ax.set_yscale('log')
            ax.set_xlabel(r'$g_{\rm bar}$ (m/s$^2$)')
            ax.set_ylabel(r'$g_{\rm obs}$ (m/s$^2$)')
            ax.set_title('Radial Acceleration Relation')
            ax.legend(fontsize=8)
        
        # Plot 2: Residuals
        ax = axes[0, 1]
        log_g_obs = np.log10(g_obs_phys)
        log_g_obs_pred = np.log10(g_obs_pred_phys)
        residuals = log_g_obs - log_g_obs_pred
        
        ax.scatter(g_bar_phys, residuals, c=color, alpha=0.2, s=3, 
                   label=f'{mode_name} (MAE={np.mean(np.abs(residuals)):.3f})')
        if idx == len(models_data) - 1:
            ax.axhline(y=0, color='k', linestyle='-', lw=1)
            ax.set_xscale('log')
            ax.set_xlabel(r'$g_{\rm bar}$ (m/s$^2$)')
            ax.set_ylabel(r'$\Delta \log_{10}(g_{\rm obs})$')
            ax.set_title('Residuals')
            ax.legend(fontsize=8)
    
    # Plot 3: R² comparison bar chart
    ax = axes[1, 0]
    modes = list(models_data.keys())
    r2_pysr = [results_dict[m]['r2'] for m in modes]
    r2_mcgaug = [results_dict[m]['mcgaug_r2'] for m in modes]
    
    x = np.arange(len(modes))
    width = 0.35
    ax.bar(x - width/2, r2_pysr, width, label='PySR', color='blue', alpha=0.7)
    ax.bar(x + width/2, r2_mcgaug, width, label='McGaugh+2016', color='red', alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(modes, fontsize=10)
    ax.set_ylabel('R² Score')
    ax.set_title('R² Comparison')
    ax.legend()
    ax.axhline(y=0, color='k', linestyle='-', lw=0.5)
    
    # Plot 4: RMSE comparison
    ax = axes[1, 1]
    rmse_pysr = [results_dict[m]['rmse'] for m in modes]
    rmse_mcgaug = [results_dict[m]['mcgaug_rmse'] for m in modes]
    
    ax.bar(x - width/2, rmse_pysr, width, label='PySR', color='blue', alpha=0.7)
    ax.bar(x + width/2, rmse_mcgaug, width, label='McGaugh+2016', color='red', alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(modes, fontsize=10)
    ax.set_ylabel('RMSE')
    ax.set_title('RMSE Comparison')
    ax.legend()
    
    # Plot 5: Equation complexity comparison
    ax = axes[1, 2]
    for mode_name, model in models_data.items():
        eqs = model.equations_
        ax.plot(eqs['complexity'], eqs['score'], 'o-', markersize=4, 
                label=mode_name, color=colors.get(mode_name, 'blue'))
    ax.set_xlabel('Complexity')
    ax.set_ylabel('Score')
    ax.set_title('PySR: Complexity vs Score')
    ax.legend(fontsize=8)
    
    plt.tight_layout()
    
    fig_path = Path(output_dir) / 'figures' / 'rar_comparison.png'
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    print(f"Comparison figure saved to {fig_path}")
    plt.show()


def main():
    base_dir = Path(__file__).parent.parent
    data_path = base_dir / 'sparc' / 'MassModels_Lelli2016c.mrt'
    output_dir = base_dir / 'output'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load data
    print("Loading SPARC data...")
    df, summary = load_sparc_data(str(data_path))
    galaxy_ids = df['ID'].values
    
    # Prepare data for both approaches
    # 1. Log space
    X_log = np.log10(df['g_bar'].values).reshape(-1, 1)
    y_log = np.log10(df['g_obs'].values)
    
    # 2. Normalized units
    X_norm = (df['g_bar'].values / A0).reshape(-1, 1)
    y_norm = df['g_obs'].values / A0
    
    # Split (use same split for both)
    (Xl_tr, Xl_te, yl_tr, yl_te, tr_gal, te_gal) = \
        train_test_split_by_galaxy(X_log, y_log, galaxy_ids)
    
    # Use same galaxy split for normalized
    train_mask = np.array([g not in set(te_gal) for g in galaxy_ids])
    test_mask = ~train_mask
    Xn_tr = X_norm[train_mask]
    Xn_te = X_norm[test_mask]
    yn_tr = y_norm[train_mask]
    yn_te = y_norm[test_mask]
    
    print(f"\nTrain galaxies: {len(tr_gal)}, Test galaxies: {len(te_gal)}")
    print(f"Train points: {len(Xl_tr)}, Test points: {len(Xl_te)}")
    
    # Run both
    models = {}
    times = {}
    
    # 1. Log space
    model_log, t_log = run_pysr(Xl_tr, yl_tr, "Log Space", str(output_dir), niterations=500)
    models['Log Space'] = model_log
    times['Log Space'] = t_log
    
    # 2. Normalized units
    model_norm, t_norm = run_pysr(Xn_tr, yn_tr, "Normalized", str(output_dir), niterations=500)
    models['Normalized'] = model_norm
    times['Normalized'] = t_norm
    
    # Evaluate
    global results_dict
    results_dict = {}
    results_list = []
    
    res_log, yp_log = evaluate_model(model_log, Xl_te, yl_te, "Log Space", is_log_space=True)
    results_dict['Log Space'] = res_log
    results_list.append(res_log)
    
    res_norm, yp_norm = evaluate_model(model_norm, Xn_te, yn_te, "Normalized", is_log_space=False)
    results_dict['Normalized'] = res_norm
    results_list.append(res_norm)
    
    # Print comparison
    print_comparison(results_list)
    
    # Plot comparison
    X_test_dict = {'Log Space': Xl_te, 'Normalized': Xn_te}
    y_test_dict = {'Log Space': yl_te, 'Normalized': yn_te}
    plot_comparison(models, X_test_dict, y_test_dict, str(output_dir))
    
    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"{'Metric':<20} {'Log Space':<20} {'Normalized':<20}")
    print("-" * 60)
    print(f"{'R² (PySR)':<20} {res_log['r2']:<20.4f} {res_norm['r2']:<20.4f}")
    print(f"{'R² (McGaugh)':<20} {res_log['mcgaug_r2']:<20.4f} {res_norm['mcgaug_r2']:<20.4f}")
    print(f"{'RMSE (PySR)':<20} {res_log['rmse']:<20.4f} {res_norm['rmse']:<20.4f}")
    print(f"{'Training time':<20} {t_log:<20.1f}s {t_norm:<20.1f}s")
    print()
    print(f"Log Space best eq: {res_log['best_eq']}")
    print(f"Normalized best eq: {res_norm['best_eq']}")
    
    return models, results_dict


if __name__ == '__main__':
    models, results = main()
