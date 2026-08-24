"""
Mass-to-Light Ratio Optimization
================================
Optimizes M/L_disk and M/L_bul to minimize scatter in the RAR relation.

The idea: if RAR is universal, the true M/L values should minimize
the scatter in the g_obs vs g_bar relation.

References:
    Lelli, McGaugh, Schombert (2016) - SPARC Mass Models
    Schombert, McGaugh, Lelli (2022) - M/L ratios from SPARC
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy.optimize import minimize
import sys
import time

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.data.load_sparc import load_sparc_data, compute_derived_quantities, parse_mass_models

# Physical constants
KPC_TO_M = 3.08567758128e19
KM_S_TO_M_S = 1000.0


def compute_rar_scatter(df: pd.DataFrame, ml_disk: float, ml_bul: float) -> float:
    """
    Compute RAR scatter for given M/L values.
    
    Uses the power-law RAR fit: log10(g_obs) = a * log10(g_bar) + b
    Scatter = RMS of residuals from best-fit line.
    
    Parameters
    ----------
    df : pd.DataFrame
        Raw SPARC data
    ml_disk : float
        Mass-to-light ratio for disk
    ml_bul : float
        Mass-to-light ratio for bulge
        
    Returns
    -------
    float
        RMS scatter in log10 space
    """
    # Compute derived quantities with given M/L
    df_ml = compute_derived_quantities(df, ml_disk=ml_disk, ml_bul=ml_bul)
    
    # Filter out NaN and unphysical points for fitting
    mask = (df_ml['g_bar'] > 0) & (df_ml['g_obs'] > 0)
    df_fit = df_ml[mask]
    
    if len(df_fit) < 10:
        return 1e10
    
    log_g_obs = np.log10(df_fit['g_obs'].values)
    log_g_bar = np.log10(df_fit['g_bar'].values)
    
    # Fit power-law: log10(g_obs) = a * log10(g_bar) + b
    # Using simple linear regression
    A = np.vstack([log_g_bar, np.ones_like(log_g_bar)]).T
    coeffs, residuals, rank, s = np.linalg.lstsq(A, log_g_obs, rcond=None)
    
    # Predicted values
    log_g_obs_pred = A @ coeffs
    
    # RMS scatter
    scatter = np.sqrt(np.mean((log_g_obs - log_g_obs_pred)**2))
    
    return scatter


def compute_rar_scatter_fixed_slope(df: pd.DataFrame, ml_disk: float, ml_bul: float,
                                     fixed_slope: float = 0.666) -> float:
    """
    Compute RAR scatter with fixed power-law slope.
    
    Uses: log10(g_obs) = 0.666 * log10(g_bar) + b
    Only optimizes the intercept.
    
    Parameters
    ----------
    df : pd.DataFrame
        Raw SPARC data
    ml_disk : float
        Mass-to-light ratio for disk
    ml_bul : float
        Mass-to-light ratio for bulge
    fixed_slope : float
        Fixed power-law slope (default: 0.666 from PySR)
        
    Returns
    -------
    float
        RMS scatter
    """
    df_ml = compute_derived_quantities(df, ml_disk=ml_disk, ml_bul=ml_bul)
    
    mask = (df_ml['g_bar'] > 0) & (df_ml['g_obs'] > 0)
    df_fit = df_ml[mask]
    
    if len(df_fit) < 10:
        return 1e10
    
    log_g_obs = np.log10(df_fit['g_obs'].values)
    log_g_bar = np.log10(df_fit['g_bar'].values)
    
    # Fixed slope, optimize intercept
    A = np.vstack([log_g_bar, np.ones_like(log_g_bar)]).T
    # Use fixed slope: log_g_obs = fixed_slope * log_g_bar + b
    # => b = log_g_obs - fixed_slope * log_g_bar
    b = np.mean(log_g_obs - fixed_slope * log_g_bar)
    log_g_obs_pred = fixed_slope * log_g_bar + b
    
    scatter = np.sqrt(np.mean((log_g_obs - log_g_obs_pred)**2))
    
    return scatter


def grid_search_ml(df: pd.DataFrame, 
                   ml_disk_range=(0.2, 1.0), 
                   ml_bul_range=(0.2, 1.0),
                   n_steps: int = 20,
                   use_fixed_slope: bool = True) -> pd.DataFrame:
    """
    Grid search over M/L_disk and M/L_bul to minimize RAR scatter.
    
    Parameters
    ----------
    df : pd.DataFrame
        Raw SPARC data
    ml_disk_range : tuple
        Range of M/L_disk to search
    ml_bul_range : tuple
        Range of M/L_bul to search
    n_steps : int
        Number of steps in each dimension
    use_fixed_slope : bool
        If True, use fixed slope from PySR (0.666)
        If False, fit both slope and intercept
        
    Returns
    -------
    pd.DataFrame
        Grid search results
    """
    print("=" * 60)
    print("M/L Grid Search")
    print("=" * 60)
    print(f"M/L_disk range: {ml_disk_range}")
    print(f"M/L_bul range: {ml_bul_range}")
    print(f"Steps: {n_steps} x {n_steps} = {n_steps**2} points")
    print(f"Fixed slope: {use_fixed_slope}")
    
    ml_disk_vals = np.linspace(ml_disk_range[0], ml_disk_range[1], n_steps)
    ml_bul_vals = np.linspace(ml_bul_range[0], ml_bul_range[1], n_steps)
    
    results = []
    scatter_func = compute_rar_scatter_fixed_slope if use_fixed_slope else compute_rar_scatter
    
    start_time = time.time()
    
    for i, ml_d in enumerate(ml_disk_vals):
        for j, ml_b in enumerate(ml_bul_vals):
            scatter = scatter_func(df, ml_d, ml_b)
            results.append({
                'ml_disk': ml_d,
                'ml_bul': ml_b,
                'scatter': scatter,
            })
        
        # Progress
        if (i + 1) % 5 == 0:
            elapsed = time.time() - start_time
            print(f"  Progress: {i+1}/{n_steps} rows ({elapsed:.1f}s)")
    
    total_time = time.time() - start_time
    print(f"Grid search completed in {total_time:.1f}s")
    
    results_df = pd.DataFrame(results)
    
    # Find best
    best_idx = results_df['scatter'].idxmin()
    best = results_df.loc[best_idx]
    
    print(f"\nBest M/L_disk: {best['ml_disk']:.3f}")
    print(f"Best M/L_bul: {best['ml_bul']:.3f}")
    print(f"Minimum scatter: {best['scatter']:.4f} (log10 units)")
    
    return results_df


def optimize_ml_scipy(df: pd.DataFrame, 
                      ml_disk_bounds=(0.1, 2.0),
                      ml_bul_bounds=(0.1, 2.0),
                      use_fixed_slope: bool = True) -> dict:
    """
    Use scipy.optimize to find optimal M/L values.
    
    Parameters
    ----------
    df : pd.DataFrame
        Raw SPARC data
    ml_disk_bounds : tuple
        Bounds for M/L_disk
    ml_bul_bounds : tuple
        Bounds for M/L_bul
    use_fixed_slope : bool
        If True, use fixed slope from PySR
        
    Returns
    -------
    dict
        Optimization results
    """
    print("=" * 60)
    print("M/L Optimization (scipy)")
    print("=" * 60)
    
    scatter_func = compute_rar_scatter_fixed_slope if use_fixed_slope else compute_rar_scatter
    
    def objective(x):
        ml_d, ml_b = x
        return scatter_func(df, ml_d, ml_b)
    
    bounds = [ml_disk_bounds, ml_bul_bounds]
    
    # Try multiple starting points
    start_points = [
        [0.5, 0.5],
        [0.3, 0.7],
        [0.7, 0.3],
        [1.0, 0.5],
        [0.5, 1.0],
    ]
    
    best_result = None
    best_scatter = np.inf
    
    for sp in start_points:
        result = minimize(objective, sp, bounds=bounds, method='L-BFGS-B',
                          options={'maxiter': 100, 'ftol': 1e-8})
        
        if result.fun < best_scatter:
            best_scatter = result.fun
            best_result = result
    
    print(f"\nBest M/L_disk: {best_result.x[0]:.4f}")
    print(f"Best M/L_bul: {best_result.x[1]:.4f}")
    print(f"Minimum scatter: {best_result.fun:.6f} (log10 units)")
    print(f"Converged: {best_result.success}")
    
    return {
        'ml_disk': best_result.x[0],
        'ml_bul': best_result.x[1],
        'scatter': best_result.fun,
        'success': best_result.success,
        'nfev': best_result.nfev,
    }


def plot_ml_results(grid_results: pd.DataFrame, opt_result: dict = None,
                    output_dir: str = None):
    """
    Plot M/L optimization results.
    
    Parameters
    ----------
    grid_results : pd.DataFrame
        Grid search results
    opt_result : dict
        Scipy optimization results (optional)
    output_dir : str
        Directory to save figures
    """
    sns.set_style("whitegrid")
    sns.set_context("paper", font_scale=1.3)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Plot 1: 2D scatter plot
    ax = axes[0]
    scatter_plot = ax.scatter(grid_results['ml_disk'], grid_results['ml_bul'],
                               c=grid_results['scatter'], cmap='viridis_r',
                               s=30, alpha=0.8)
    plt.colorbar(scatter_plot, ax=ax, label='RAR Scatter (log10 RMS)')
    
    # Mark best point
    best_idx = grid_results['scatter'].idxmin()
    best = grid_results.loc[best_idx]
    ax.plot(best['ml_disk'], best['ml_bul'], 'r*', markersize=15, 
            label=f"Best: M/L_d={best['ml_disk']:.2f}, M/L_b={best['ml_bul']:.2f}")
    
    if opt_result:
        ax.plot(opt_result['ml_disk'], opt_result['ml_bul'], 'rs', markersize=10,
                label=f"Scipy: M/L_d={opt_result['ml_disk']:.2f}, M/L_b={opt_result['ml_bul']:.2f}")
    
    ax.set_xlabel('M/L_disk')
    ax.set_ylabel('M/L_bul')
    ax.set_title('RAR Scatter vs M/L')
    ax.legend(fontsize=9)
    
    # Plot 2: 1D slices at optimal values
    ax = axes[1]
    
    # Slice at optimal M/L_bul
    ml_bul_opt = best['ml_bul']
    slice_bul = grid_results[np.abs(grid_results['ml_bul'] - ml_bul_opt) < 0.01]
    ax.plot(slice_bul['ml_disk'], slice_bul['scatter'], 'b-o', markersize=4,
            label=f'M/L_bul = {ml_bul_opt:.2f}')
    
    # Slice at optimal M/L_disk
    ml_disk_opt = best['ml_disk']
    slice_disk = grid_results[np.abs(grid_results['ml_disk'] - ml_disk_opt) < 0.01]
    ax.plot(slice_disk['ml_bul'], slice_disk['scatter'], 'r-s', markersize=4,
            label=f'M/L_disk = {ml_disk_opt:.2f}')
    
    ax.set_xlabel('M/L')
    ax.set_ylabel('RAR Scatter (log10 RMS)')
    ax.set_title('1D Slices at Optimal M/L')
    ax.legend(fontsize=9)
    
    plt.tight_layout()
    
    if output_dir:
        fig_path = Path(output_dir) / 'figures' / 'ml_optimization.png'
        fig_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(fig_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to {fig_path}")
    
    plt.show()


def compute_ml_impact(df: pd.DataFrame, ml_disk: float, ml_bul: float) -> pd.DataFrame:
    """
    Compute the impact of M/L on derived quantities.
    
    Parameters
    ----------
    df : pd.DataFrame
        Raw SPARC data
    ml_disk : float
        Optimal M/L_disk
    ml_bul : float
        Optimal M/L_bul
        
    Returns
    -------
    pd.DataFrame
        DataFrame with both M/L=1 and optimal M/L quantities
    """
    # M/L = 1 (original)
    df_ml1 = compute_derived_quantities(df, ml_disk=1.0, ml_bul=1.0)
    
    # Optimal M/L
    df_opt = compute_derived_quantities(df, ml_disk=ml_disk, ml_bul=ml_bul)
    
    # Compare
    comparison = df_ml1[['ID', 'R', 'Vobs', 'Vbar', 'g_obs', 'g_bar', 'Vdm']].copy()
    comparison.columns = ['ID', 'R', 'Vobs', 'Vbar_ML1', 'g_obs', 'g_bar_ML1', 'Vdm_ML1']
    
    comparison['Vbar_opt'] = df_opt['Vbar']
    comparison['g_bar_opt'] = df_opt['g_bar']
    comparison['Vdm_opt'] = df_opt['Vdm']
    
    # Changes
    comparison['Vbar_ratio'] = comparison['Vbar_opt'] / comparison['Vbar_ML1']
    comparison['g_bar_ratio'] = comparison['g_bar_opt'] / comparison['g_bar_ML1']
    
    # Count negative DM points
    n_neg_ml1 = (comparison['Vdm_ML1'].isna()).sum()
    n_neg_opt = (comparison['Vdm_opt'].isna()).sum()
    
    print(f"\nImpact of M/L optimization:")
    print(f"  M/L=1:   {n_neg_ml1} negative DM points ({100*n_neg_ml1/len(comparison):.1f}%)")
    print(f"  Optimal: {n_neg_opt} negative DM points ({100*n_neg_opt/len(comparison):.1f}%)")
    print(f"  Reduction: {n_neg_ml1 - n_neg_opt} points ({100*(n_neg_ml1-n_neg_opt)/len(comparison):.1f}%)")
    
    return comparison


def main():
    """Main function for M/L optimization."""
    base_dir = Path(__file__).parent.parent.parent
    data_path = base_dir / 'data' / 'sparc' / 'MassModels_Lelli2016c.mrt'
    output_dir = base_dir / 'output'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load raw data (no flags needed for optimization)
    print("Loading SPARC data...")
    df = parse_mass_models(str(data_path))
    print(f"Loaded {len(df)} data points from {df['ID'].nunique()} galaxies")
    
    # Method 1: Grid search
    print("\n--- Method 1: Grid Search ---")
    grid_results = grid_search_ml(df, 
                                   ml_disk_range=(0.2, 1.0),
                                   ml_bul_range=(0.2, 1.0),
                                   n_steps=20,
                                   use_fixed_slope=True)
    
    # Method 2: Scipy optimization
    print("\n--- Method 2: Scipy Optimization ---")
    opt_result = optimize_ml_scipy(df, 
                                    ml_disk_bounds=(0.1, 2.0),
                                    ml_bul_bounds=(0.1, 2.0),
                                    use_fixed_slope=True)
    
    # Plot results
    plot_ml_results(grid_results, opt_result, output_dir=str(output_dir))
    
    # Compute impact
    print("\n--- Impact Analysis ---")
    comparison = compute_ml_impact(df, 
                                    ml_disk=opt_result['ml_disk'],
                                    ml_bul=opt_result['ml_bul'])
    
    # Save results
    results_summary = {
        'grid_search_best': {
            'ml_disk': float(grid_results.loc[grid_results['scatter'].idxmin(), 'ml_disk']),
            'ml_bul': float(grid_results.loc[grid_results['scatter'].idxmin(), 'ml_bul']),
            'scatter': float(grid_results.loc[grid_results['scatter'].idxmin(), 'scatter']),
        },
        'scipy_optimization': opt_result,
    }
    
    import json
    results_path = output_dir / 'ml_optimization_results.json'
    with open(results_path, 'w') as f:
        json.dump(results_summary, f, indent=2)
    print(f"\nResults saved to {results_path}")
    
    return results_summary, comparison


if __name__ == '__main__':
    results, comparison = main()
