"""
DM Halo Profile Discovery with PySR
====================================
Uses symbolic regression to discover the functional form of dark matter
contribution Vdm as a function of radius and galaxy properties.

Compares with known profiles: NFW, Burkert, Einasto.

References:
    Navarro, Frenk, White (1996) - NFW profile
    Burkert (1995) - Burkert profile
    Einasto (1965) - Einasto profile
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from pysr import PySRRegressor
from scipy.optimize import curve_fit
import pickle
import time
import sys

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.data.load_sparc import load_sparc_data, compute_derived_quantities, parse_mass_models

# Physical constants
KPC_TO_M = 3.08567758128e19
KM_S_TO_M_S = 1000.0
G = 6.67430e-11  # m^3 kg^-1 s^-2
MSUN = 1.98847e30  # kg
PARSEC_TO_M = 3.08567758128e16


# === Known DM Halo Profiles ===

def nfw_vcirc(R, V200, c, R200=200):
    """
    NFW profile: circular velocity as function of radius.
    
    Vc^2(R) = V200^2 * [ln(1+cx) - cx/(1+cx)] / [x * (ln(1+c) - c/(1+c))]
    where x = R / R200
    
    Parameters
    ----------
    R : array-like
        Radius in kpc
    V200 : float
        Circular velocity at R200 in km/s
    c : float
        Concentration parameter
    R200 : float
        Virial radius in kpc
        
    Returns
    -------
    array-like
        Circular velocity in km/s
    """
    x = R / R200
    # NFW: M(<R) = 4πρsRs^3 [ln(1+R/Rs) - R/Rs/(1+R/Rs)]
    # Vc^2 = G * M(<R) / R
    # V200^2 = G * M200 / R200
    # M200 = 4πρsRs^3 [ln(1+c) - c/(1+c)]
    # Vc^2/V200^2 = [ln(1+cx) - cx/(1+cx)] / [x * (ln(1+c) - c/(1+c))]
    
    term = np.log(1 + c * x) - (c * x) / (1 + c * x)
    denom = x * (np.log(1 + c) - c / (1 + c))
    
    # Avoid division by zero at x=0
    denom = np.maximum(denom, 1e-10)
    
    Vc = V200 * np.sqrt(term / denom)
    return Vc


def burkert_vcirc(R, V0, R0):
    """
    Burkert profile: circular velocity.
    
    Vc^2(R) = (πGρ0R0^2) * [ln(1+x) - arctan(x) + 0.5*ln(1+x^2)] / x
    where x = R / R0
    
    Parameters
    ----------
    R : array-like
        Radius in kpc
    V0 : float
        Characteristic velocity in km/s
    R0 : float
        Core radius in kpc
        
    Returns
    -------
    array-like
        Circular velocity in km/s
    """
    x = R / R0
    # V0^2 = πGρ0R0^2 (characteristic velocity squared)
    term = np.log(1 + x) - np.arctan(x) + 0.5 * np.log(1 + x**2)
    Vc = V0 * np.sqrt(term / np.maximum(x, 1e-10))
    return Vc


def einasto_vcirc(R, Vmax, Rmax, n):
    """
    Einasto profile: circular velocity (approximate).
    
    Parameters
    ----------
    R : array-like
        Radius in kpc
    Vmax : float
        Maximum circular velocity in km/s
    Rmax : float
        Radius of maximum velocity in kpc
    n : float
        Einasto index (n~4 for NFW-like, n~1 for cored)
        
    Returns
    -------
    array-like
        Circular velocity in km/s
    """
    # Simplified Einasto Vc
    x = R / Rmax
    # Vc ~ Vmax * (x^0.5) * exp(-(2n)*(x^(1/n) - 1)/3)  (approximate)
    # This is a rough approximation; full Einasto requires numerical integration
    exponent = - (2 * n / 3) * (x**(1/n) - 1)
    Vc = Vmax * np.sqrt(x) * np.exp(exponent)
    return Vc


def prepare_dm_data(df: pd.DataFrame, ml_disk: float = 0.47, ml_bul: float = 1.04) -> tuple:
    """
    Prepare data for DM halo profile PySR fitting.
    
    Parameters
    ----------
    df : pd.DataFrame
        Raw SPARC data
    ml_disk : float
        Optimal M/L_disk (default: 0.47 from Phase 3)
    ml_bul : float
        Optimal M/L_bul (default: 1.04 from Phase 3)
        
    Returns
    -------
    tuple
        (X, y, galaxy_ids, df_processed)
    """
    # Compute derived quantities with optimal M/L
    df_proc = compute_derived_quantities(df, ml_disk=ml_disk, ml_bul=ml_bul)
    
    # Filter: only points with positive Vdm
    mask = df_proc['Vdm'].notna() & (df_proc['Vdm'] > 0) & (df_proc['Vobs'] > 0)
    df_fit = df_proc[mask].copy()
    
    print(f"DM data: {len(df_fit)} points from {df_fit['ID'].nunique()} galaxies")
    print(f"  (removed {len(df_proc) - len(df_fit)} points with negative/NaN Vdm)")
    
    # Features: log10(R), log10(Vgas), log10(Vdisk), log10(Vbul), log10(SBdisk)
    # Target: log10(Vdm)
    
    features = []
    feature_names = []
    
    # Radius
    df_fit['logR'] = np.log10(df_fit['R'])
    features.append('logR')
    feature_names.append('log10(R)')
    
    # Baryonic components
    for col in ['Vgas', 'Vdisk', 'Vbul']:
        df_fit[f'log_{col}'] = np.log10(np.maximum(df_fit[col], 1e-10))
        features.append(f'log_{col}')
        feature_names.append(f'log10({col})')
    
    # Surface brightness
    for col in ['SBdisk', 'SBbul']:
        df_fit[f'log_{col}'] = np.log10(np.maximum(df_fit[col], 1e-10))
        features.append(f'log_{col}')
        feature_names.append(f'log10({col})')
    
    # Distance
    df_fit['logD'] = np.log10(df_fit['D'])
    features.append('logD')
    feature_names.append('log10(D)')
    
    # Target
    df_fit['logVdm'] = np.log10(df_fit['Vdm'])
    
    X = df_fit[features].values
    y = df_fit['logVdm'].values
    galaxy_ids = df_fit['ID'].values
    
    print(f"Features: {feature_names}")
    print(f"X shape: {X.shape}, y shape: {y.shape}")
    
    return X, y, galaxy_ids, df_fit, features


def train_test_split_by_galaxy(X, y, galaxy_ids, test_frac=0.2, random_state=42):
    """Split data by galaxy."""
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


def run_pysr_dm(X_train, y_train, feature_names, output_dir: str = None,
                niterations: int = 500) -> PySRRegressor:
    """
    Run PySR to discover DM halo profile equation.
    
    Parameters
    ----------
    X_train : ndarray
        Training features
    y_train : ndarray
        Training targets (log10(Vdm))
    feature_names : list
        Names of features
    output_dir : str
        Directory to save model
    niterations : int
        Number of PySR iterations
        
    Returns
    -------
    PySRRegressor
        Trained model
    """
    print("=" * 60)
    print("PySR: Discovering DM Halo Profile")
    print("=" * 60)
    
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
        variable_names=feature_names,
    )
    
    print(f"Training with {len(X_train)} data points...")
    print(f"Features: {feature_names}")
    print(f"Target: log10(Vdm)")
    print(f"Iterations: {niterations}")
    
    start_time = time.time()
    model.fit(X_train, y_train)
    elapsed = time.time() - start_time
    
    print(f"\nCompleted in {elapsed:.1f} seconds")
    print(f"Best equation: {model.sympy()}")
    
    if hasattr(model, 'equations_') and len(model.equations_) > 0:
        print(f"Best complexity: {model.equations_.iloc[0]['complexity']}")
        print(f"Best score: {model.equations_.iloc[0]['score']}")
    
    # Save model
    if output_dir:
        model_path = Path(output_dir) / 'pysr_dm_profile_model.pkl'
        with open(model_path, 'wb') as f:
            pickle.dump(model, f)
        print(f"Model saved to {model_path}")
    
    return model


def fit_known_profiles(df_fit: pd.DataFrame) -> dict:
    """
    Fit known DM profiles (NFW, Burkert) to individual galaxies.
    
    Parameters
    ----------
    df_fit : pd.DataFrame
        Processed data with Vdm
        
    Returns
    -------
    dict
        Fitting results
    """
    print("\n" + "=" * 60)
    print("Fitting Known DM Profiles")
    print("=" * 60)
    
    results = []
    
    for galaxy_id in df_fit['ID'].unique():
        gal_data = df_fit[df_fit['ID'] == galaxy_id].sort_values('R')
        
        if len(gal_data) < 5:
            continue
        
        R = gal_data['R'].values
        Vdm = gal_data['Vdm'].values
        
        # Skip if Vdm has NaN
        if np.any(np.isnan(Vdm)):
            continue
        
        # NFW fit
        try:
            # Rough bounds for NFW parameters
            popt_nfw, _ = curve_fit(
                lambda R, V200, c: nfw_vcirc(R, V200, c, R200=200),
                R, Vdm,
                p0=[np.max(Vdm), 5],
                bounds=([10, 1], [500, 50]),
                maxfev=5000
            )
            nfw_rms = np.sqrt(np.mean((nfw_vcirc(R, *popt_nfw, R200=200) - Vdm)**2))
        except:
            popt_nfw = [np.nan, np.nan]
            nfw_rms = np.nan
        
        # Burkert fit
        try:
            popt_burk, _ = curve_fit(
                burkert_vcirc,
                R, Vdm,
                p0=[np.max(Vdm), np.max(R)/2],
                bounds=([10, 0.1], [500, 100]),
                maxfev=5000
            )
            burk_rms = np.sqrt(np.mean((burkert_vcirc(R, *popt_burk) - Vdm)**2))
        except:
            popt_burk = [np.nan, np.nan]
            burk_rms = np.nan
        
        results.append({
            'ID': galaxy_id,
            'n_points': len(gal_data),
            'nfw_V200': popt_nfw[0],
            'nfw_c': popt_nfw[1],
            'nfw_rms': nfw_rms,
            'burkert_V0': popt_burk[0],
            'burkert_R0': popt_burk[1],
            'burkert_rms': burk_rms,
        })
    
    results_df = pd.DataFrame(results)
    
    # Summary statistics
    print(f"\nFitted {len(results_df)} galaxies:")
    print(f"  NFW: mean RMS = {results_df['nfw_rms'].mean():.1f} km/s (median: {results_df['nfw_rms'].median():.1f})")
    print(f"  Burkert: mean RMS = {results_df['burkert_rms'].mean():.1f} km/s (median: {results_df['burkert_rms'].median():.1f})")
    
    # Which profile fits better?
    better_nfw = (results_df['nfw_rms'] < results_df['burkert_rms']).sum()
    better_burk = (results_df['burkert_rms'] < results_df['nfw_rms']).sum()
    print(f"\n  NFW fits better: {better_nfw} galaxies")
    print(f"  Burkert fits better: {better_burk} galaxies")
    
    return results_df


def plot_dm_results(model, X_test, y_test, df_fit, profile_results,
                    output_dir: str = None):
    """Plot DM profile results."""
    sns.set_style("whitegrid")
    sns.set_context("paper", font_scale=1.3)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # Plot 1: PySR predictions vs actual
    ax = axes[0, 0]
    y_pred = model.predict(X_test)
    ax.scatter(y_test, y_pred, c='blue', alpha=0.3, s=5)
    min_val = min(min(y_test), min(y_pred))
    max_val = max(max(y_test), max(y_pred))
    ax.plot([min_val, max_val], [min_val, max_val], 'k--', lw=1)
    ax.set_xlabel(r'$\log_{10}(V_{\rm DM})$ actual')
    ax.set_ylabel(r'$\log_{10}(V_{\rm DM})$ predicted')
    ax.set_title('PySR: DM Halo Profile')
    
    # Plot 2: NFW vs Burkert comparison
    ax = axes[0, 1]
    if profile_results is not None and len(profile_results) > 0:
        ax.scatter(profile_results['nfw_rms'], profile_results['burkert_rms'],
                  alpha=0.5, s=20)
        min_rms = min(profile_results['nfw_rms'].min(), profile_results['burkert_rms'].min())
        max_rms = max(profile_results['nfw_rms'].max(), profile_results['burkert_rms'].max())
        ax.plot([min_rms, max_rms], [min_rms, max_rms], 'k--', lw=1)
        ax.set_xlabel('NFW RMS (km/s)')
        ax.set_ylabel('Burkert RMS (km/s)')
        ax.set_title('NFW vs Burkert Fit Quality')
        
        # Add text
        better_nfw = (profile_results['nfw_rms'] < profile_results['burkert_rms']).sum()
        better_burk = (profile_results['burkert_rms'] < profile_results['nfw_rms']).sum()
        ax.text(0.05, 0.95, f'NFW better: {better_nfw}\nBurkert better: {better_burk}',
                transform=ax.transAxes, fontsize=10, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # Plot 3: Example galaxy fits
    ax = axes[1, 0]
    example_galaxies = ['NGC2403', 'NGC3198', 'NGC6503', 'DDO154']
    colors = ['blue', 'green', 'red', 'purple']
    
    for i, gal in enumerate(example_galaxies):
        gal_data = df_fit[df_fit['ID'] == gal].sort_values('R')
        if len(gal_data) < 5:
            continue
        
        R = gal_data['R'].values
        Vdm = gal_data['Vdm'].values
        
        ax.plot(R, Vdm, 'o-', color=colors[i], markersize=3, label=gal, alpha=0.7)
        
        # NFW fit
        try:
            popt, _ = curve_fit(
                lambda R, V200, c: nfw_vcirc(R, V200, c, R200=200),
                R, Vdm,
                p0=[np.max(Vdm), 5],
                bounds=([10, 1], [500, 50]),
                maxfev=5000
            )
            R_smooth = np.linspace(min(R), max(R), 100)
            ax.plot(R_smooth, nfw_vcirc(R_smooth, *popt, R200=200), 
                    '--', color=colors[i], alpha=0.5)
        except:
            pass
    
    ax.set_xlabel('R (kpc)')
    ax.set_ylabel('V_DM (km/s)')
    ax.set_title('Example Galaxies: Data & NFW Fit')
    ax.legend(fontsize=8)
    
    # Plot 4: PySR equation complexity
    ax = axes[1, 1]
    if hasattr(model, 'equations_'):
        eqs = model.equations_
        ax.plot(eqs['complexity'], eqs['score'], 'o-', markersize=4)
        ax.set_xlabel('Complexity')
        ax.set_ylabel('Score')
        ax.set_title('PySR: Complexity vs Score')
    
    plt.tight_layout()
    
    if output_dir:
        fig_path = Path(output_dir) / 'figures' / 'dm_profile_results.png'
        fig_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(fig_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to {fig_path}")
    
    plt.show()


def print_best_equations(model, top_n=10):
    """Print best equations."""
    print("\n" + "=" * 60)
    print(f"Top {top_n} PySR Equations for DM Halo Profile")
    print("=" * 60)
    
    eqs = model.equations_.head(top_n)
    for i, (_, row) in enumerate(eqs.iterrows()):
        print(f"\n{i+1}. Complexity={row['complexity']}, Score={row['score']:.4f}")
        print(f"   {row['sympy_format']}")
        if 'loss' in row:
            print(f"   Loss: {row['loss']:.6f}")


def main():
    """Main function."""
    base_dir = Path(__file__).parent.parent.parent
    data_path = base_dir / 'data' / 'sparc' / 'MassModels_Lelli2016c.mrt'
    output_dir = base_dir / 'output'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load data
    print("Loading SPARC data...")
    df = parse_mass_models(str(data_path))
    
    # Prepare DM data with optimal M/L
    X, y, galaxy_ids, df_fit, feature_names = prepare_dm_data(
        df, ml_disk=0.47, ml_bul=1.04
    )
    
    # Split
    X_train, X_test, y_train, y_test, train_gal, test_gal = \
        train_test_split_by_galaxy(X, y, galaxy_ids)
    
    print(f"\nTrain galaxies: {len(train_gal)}, Test galaxies: {len(test_gal)}")
    print(f"Train points: {len(X_train)}, Test points: {len(X_test)}")
    
    # Run PySR
    model = run_pysr_dm(X_train, y_train, feature_names,
                         output_dir=str(output_dir),
                         niterations=300)
    
    # Print equations
    print_best_equations(model)
    
    # Fit known profiles
    profile_results = fit_known_profiles(df_fit)
    
    # Plot
    plot_dm_results(model, X_test, y_test, df_fit, profile_results,
                    output_dir=str(output_dir))
    
    return model, profile_results


if __name__ == '__main__':
    model, profile_results = main()
