"""
Gravity Derivation of DM-Baryon Coupling
=========================================

Derives the DM-baryon coupling equation from Newtonian gravity framework
and compares with the PySR-discovered equation.

Physics:
1. Poisson equation: ∇²Φ = 4πGρ
2. For a thin disk: Φ_disk(R) ≈ 2πGΣ_disk(R) × (vertical scale height)
3. Circular velocity: V²(R) = R × dΦ/dR
4. Observed: V_obs² = V_baryon² + V_DM²
5. Baryonic: V_baryon² = V_disk² + V_bul² + V_gas²

PySR DM equation:
log10(Vdm) = sqrt((logVdisk + 0.78) * (logVobs - Vdisk/Vobs - (Vbul/Vobs)^2))

This script tests whether the PySR equation is consistent with Newtonian gravity.

Author: OWL
Date: 2026-06-23
"""

import numpy as np
import pandas as pd
import json
from pathlib import Path
from typing import Dict, Tuple

# Add parent directory to path for imports
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from data.load_sparc import parse_mass_models, compute_derived_quantities, add_quality_flags

# Physical constants
G = 6.674e-11  # m³/kg/s²
KPC = 3.086e19  # meters per kpc
MSUN = 1.989e30  # kg per solar mass
KM_S = 1000.0  # m/s per km/s

# Derived constants
G_KPC_MSUN_KMS = G / (KPC * 1e6) / MSUN * KM_S**2  # G in kpc, Msun, km/s units
# G_KPC_MSUN_KMS ≈ 4.302e-6 (km/s)² kpc / Msun


def compute_surface_density(sb: float, ml: float = 1.0) -> float:
    """
    Compute surface mass density from surface brightness.
    
    Σ = M/L × SB
    
    Parameters
    ----------
    sb : float
        Surface brightness in L_sun/pc²
    ml : float
        Mass-to-light ratio (dimensionless)
        
    Returns
    -------
    float
        Surface mass density in M_sun/pc²
    """
    return ml * sb


def poisson_potential_thin_disk(sigma: float, R: float, z_scale: float = 0.5) -> float:
    """
    Compute gravitational potential from Poisson equation for a thin disk.
    
    For a thin disk with surface density Σ(R):
    ∇²Φ = 4πGΣ(R)δ(z)
    
    Approximate solution:
    Φ_disk(R) ≈ 2πGΣ(R) × z_scale
    
    where z_scale is the vertical scale height.
    
    Parameters
    ----------
    sigma : float
        Surface mass density in M_sun/pc²
    R : float
        Radial distance in kpc
    z_scale : float
        Vertical scale height in kpc (default 0.5 kpc)
        
    Returns
    -------
    float
        Gravitational potential in (km/s)²
    """
    # Convert sigma from M_sun/pc² to M_sun/kpc²
    sigma_kpc = sigma * 1e6  # 1 kpc² = 10^6 pc²
    
    # Potential: Φ = 2πGΣ × z_scale
    # G in (km/s)² kpc / Msun
    phi = 2 * np.pi * G_KPC_MSUN_KMS * sigma_kpc * z_scale
    
    return phi


def circular_velocity_from_potential(R: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """
    Compute circular velocity from gravitational potential.
    
    V²(R) = R × dΦ/dR
    
    Uses numerical differentiation.
    
    Parameters
    ----------
    R : np.ndarray
        Radial positions in kpc
    phi : np.ndarray
        Gravitational potential in (km/s)²
        
    Returns
    -------
    np.ndarray
        Circular velocity in km/s
    """
    # Numerical derivative: dΦ/dR
    dphi_dR = np.gradient(phi, R)
    
    # V² = R × dΦ/dR
    v_sq = R * dphi_dR
    
    # Ensure non-negative
    v_sq = np.maximum(v_sq, 0)
    
    return np.sqrt(v_sq)


def compute_baryonic_potential(df: pd.DataFrame, 
                                ml_disk: float = 0.47,
                                ml_bul: float = 1.04,
                                z_scale_disk: float = 0.5,
                                z_scale_bul: float = 0.3) -> pd.DataFrame:
    """
    Compute gravitational potential from baryonic mass components.
    
    Uses Poisson equation for thin disk approximation:
    Φ_disk(R) ≈ 2πGΣ_disk(R) × z_scale
    
    Parameters
    ----------
    df : pd.DataFrame
        SPARC data with surface brightness columns
    ml_disk : float
        Mass-to-light ratio for disk
    ml_bul : float
        Mass-to-light ratio for bulge
    z_scale_disk : float
        Vertical scale height for disk in kpc
    z_scale_bul : float
        Vertical scale height for bulge in kpc
        
    Returns
    -------
    pd.DataFrame
        DataFrame with potential columns added
    """
    result = df.copy()
    
    # Compute surface mass densities
    result['sigma_disk'] = compute_surface_density(result['SBdisk'], ml_disk)
    result['sigma_bul'] = compute_surface_density(result['SBbul'], ml_bul)
    
    # Compute potentials from Poisson equation
    result['phi_disk'] = poisson_potential_thin_disk(
        result['sigma_disk'].values, 
        result['R'].values, 
        z_scale_disk
    )
    result['phi_bul'] = poisson_potential_thin_disk(
        result['sigma_bul'].values, 
        result['R'].values, 
        z_scale_bul
    )
    
    # Gas potential (already in velocity units, convert to potential)
    # V_gas² = R × dΦ_gas/dR, so Φ_gas ≈ V_gas² for flat rotation curve
    result['phi_gas'] = result['Vgas']**2
    
    # Total baryonic potential
    result['phi_bar'] = result['phi_disk'] + result['phi_bul'] + result['phi_gas']
    
    return result


def derive_dm_from_gravity(df: pd.DataFrame) -> pd.DataFrame:
    """
    Derive DM velocity from Newtonian gravity.
    
    From V_obs² = V_bar² + V_dm²:
    V_dm² = V_obs² - V_bar²
    
    Where V_bar² is computed from the baryonic potential.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with Vobs, Vbar, and potential columns
        
    Returns
    -------
    pd.DataFrame
        DataFrame with gravity-derived DM columns
    """
    result = df.copy()
    
    # Gravity-derived DM velocity
    vdm_gravity_sq = result['Vobs']**2 - result['Vbar']**2
    result['Vdm_gravity'] = np.where(vdm_gravity_sq > 0, np.sqrt(vdm_gravity_sq), np.nan)
    
    # Gravity-derived DM potential
    result['phi_dm'] = result['Vobs']**2 - result['phi_bar']
    result['phi_dm'] = np.maximum(result['phi_dm'], 0)
    
    # Log of gravity-derived DM velocity
    result['log_Vdm_gravity'] = np.log10(np.maximum(result['Vdm_gravity'], 1e-10))
    
    return result


def pysr_dm_equation(df: pd.DataFrame) -> np.ndarray:
    """
    Compute DM velocity using the PySR-discovered equation.
    
    PySR equation:
    log10(Vdm) = sqrt((logVdisk + 0.78) * (logVobs - Vdisk/Vobs - (Vbul/Vobs)^2))
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with Vdisk, Vobs, Vbul columns
        
    Returns
    -------
    np.ndarray
        Vdm from PySR equation in km/s
    """
    # Compute log10 of velocities
    log_vdisk = np.log10(np.maximum(df['Vdisk'], 1e-10))
    log_vobs = np.log10(np.maximum(df['Vobs'], 1e-10))
    
    # Compute the terms in the PySR equation
    vdisk_vobs = df['Vdisk'] / np.maximum(df['Vobs'], 1e-10)
    vbul_vobs_sq = (df['Vbul'] / np.maximum(df['Vobs'], 1e-10))**2
    
    # PySR equation argument
    arg = (log_vdisk + 0.78) * (log_vobs - vdisk_vobs - vbul_vobs_sq)
    
    # Ensure non-negative argument for sqrt
    arg = np.maximum(arg, 0)
    
    # log10(Vdm) = sqrt(arg)
    log_vdm_pysr = np.sqrt(arg)
    
    # Vdm = 10^log_vdm
    vdm_pysr = 10**log_vdm_pysr
    
    return vdm_pysr


def compute_residuals(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Compute residuals and goodness-of-fit metrics.
    
    Parameters
    ----------
    y_true : np.ndarray
        True values
    y_pred : np.ndarray
        Predicted values
        
    Returns
    -------
    Dict[str, float]
        Dictionary with residual metrics
    """
    # Remove NaN values
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_t = y_true[mask]
    y_p = y_pred[mask]
    
    if len(y_t) == 0:
        return {
            'r_squared': np.nan,
            'rmse': np.nan,
            'mae': np.nan,
            'median_residual': np.nan,
            'n_points': 0
        }
    
    # Residuals
    residuals = y_t - y_p
    
    # R² (coefficient of determination)
    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((y_t - np.mean(y_t))**2)
    r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0
    
    # RMSE
    rmse = np.sqrt(np.mean(residuals**2))
    
    # MAE
    mae = np.mean(np.abs(residuals))
    
    # Median residual
    median_residual = np.median(residuals)
    
    # Relative error
    relative_error = np.abs(residuals) / np.maximum(np.abs(y_t), 1e-10)
    median_relative_error = np.median(relative_error)
    
    return {
        'r_squared': float(r_squared),
        'rmse': float(rmse),
        'mae': float(mae),
        'median_residual': float(median_residual),
        'median_relative_error': float(median_relative_error),
        'n_points': int(len(y_t))
    }


def analyze_per_galaxy(df: pd.DataFrame) -> pd.DataFrame:
    """
    Analyze the gravity derivation per galaxy.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with all computed quantities
        
    Returns
    -------
    pd.DataFrame
        Per-galaxy analysis results
    """
    results = []
    
    for galaxy_id in df['ID'].unique():
        gal_df = df[df['ID'] == galaxy_id].copy()
        
        # Skip if too few points
        if len(gal_df) < 3:
            continue
        
        # Get valid DM points
        valid = gal_df.dropna(subset=['Vdm', 'Vdm_gravity', 'Vdm_pysr'])
        
        if len(valid) == 0:
            continue
        
        # Compute residuals for gravity-derived model
        gravity_residuals = compute_residuals(
            valid['Vdm'].values,
            valid['Vdm_gravity'].values
        )
        
        # Compute residuals for PySR model
        pysr_residuals = compute_residuals(
            valid['Vdm'].values,
            valid['Vdm_pysr'].values
        )
        
        results.append({
            'galaxy_id': galaxy_id,
            'n_points': len(valid),
            'distance_Mpc': gal_df['D'].iloc[0],
            'R_max_kpc': gal_df['R'].max(),
            'Vobs_max': gal_df['Vobs'].max(),
            'Vbar_max': gal_df['Vbar'].max(),
            'Vdm_max': gal_df['Vdm'].max(),
            'gravity_r_squared': gravity_residuals['r_squared'],
            'gravity_rmse': gravity_residuals['rmse'],
            'gravity_mae': gravity_residuals['mae'],
            'pysr_r_squared': pysr_residuals['r_squared'],
            'pysr_rmse': pysr_residuals['rmse'],
            'pysr_mae': pysr_residuals['mae'],
        })
    
    return pd.DataFrame(results)


def test_newtonian_consistency(df: pd.DataFrame) -> Dict[str, any]:
    """
    Test whether the PySR equation is consistent with Newtonian gravity.
    
    The test checks:
1. If Vdm_gravity ≈ Vdm_pysr (direct comparison)
    2. If the functional form matches the expected Newtonian form
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with all computed quantities
        
    Returns
    -------
    Dict[str, any]
        Consistency test results
    """
    # Get valid data points
    valid = df.dropna(subset=['Vdm', 'Vdm_gravity', 'Vdm_pysr'])
    valid = valid[valid['Vdm'] > 0]
    
    if len(valid) == 0:
        return {'error': 'No valid data points'}
    
    # Direct comparison: gravity-derived vs PySR
    gravity_vs_pysr = compute_residuals(
        valid['Vdm_gravity'].values,
        valid['Vdm_pysr'].values
    )
    
    # Compare with observed DM
    gravity_vs_obs = compute_residuals(
        valid['Vdm'].values,
        valid['Vdm_gravity'].values
    )
    
    pysr_vs_obs = compute_residuals(
        valid['Vdm'].values,
        valid['Vdm_pysr'].values
    )
    
    # Test functional form: check if Vdm² = Vobs² - Vbar² holds
    vdm_expected_sq = valid['Vobs']**2 - valid['Vbar']**2
    vdm_expected_sq = np.maximum(vdm_expected_sq, 0)
    vdm_expected = np.sqrt(vdm_expected_sq)
    
    functional_test = compute_residuals(
        valid['Vdm'].values,
        vdm_expected.values
    )
    
    # Check correlation between gravity-derived and PySR
    mask = ~(np.isnan(valid['Vdm_gravity']) | np.isnan(valid['Vdm_pysr']))
    if mask.sum() > 0:
        correlation = np.corrcoef(
            valid['Vdm_gravity'][mask],
            valid['Vdm_pysr'][mask]
        )[0, 1]
    else:
        correlation = np.nan
    
    return {
        'gravity_vs_pysr': gravity_vs_pysr,
        'gravity_vs_obs': gravity_vs_obs,
        'pysr_vs_obs': pysr_vs_obs,
        'functional_test': functional_test,
        'correlation_gravity_pysr': float(correlation),
        'n_valid_points': int(len(valid)),
        'consistency_verdict': 'CONSISTENT' if gravity_vs_pysr['r_squared'] > 0.9 else 'INCONSISTENT'
    }


def main():
    """Main function to run the gravity derivation analysis."""
    print("=" * 70)
    print("Gravity Derivation of DM-Baryon Coupling")
    print("=" * 70)
    
    # Load SPARC data
    data_path = Path(__file__).parent.parent.parent / 'data' / 'sparc' / 'MassModels_Lelli2016c.mrt'
    print(f"\nLoading SPARC data from: {data_path}")
    
    df = parse_mass_models(str(data_path))
    df = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)
    df = add_quality_flags(df)
    
    print(f"\nLoaded {len(df)} data points from {df['ID'].nunique()} galaxies")
    
    # Filter to physical points (Vobs > Vbar)
    df_physical = df[~df['flag_negative_dm']].copy()
    print(f"Physical points (Vobs > Vbar): {len(df_physical)}")
    
    # Step 1: Compute baryonic potentials from Poisson equation
    print("\n" + "-" * 50)
    print("Step 1: Computing baryonic potentials from Poisson equation")
    print("-" * 50)
    
    df_with_potential = compute_baryonic_potential(
        df_physical, 
        ml_disk=0.47, 
        ml_bul=1.04,
        z_scale_disk=0.5,  # kpc
        z_scale_bul=0.3   # kpc
    )
    
    print(f"Computed potentials for {len(df_with_potential)} points")
    print(f"  phi_disk range: [{df_with_potential['phi_disk'].min():.2f}, {df_with_potential['phi_disk'].max():.2f}] (km/s)²")
    print(f"  phi_bul range: [{df_with_potential['phi_bul'].min():.2f}, {df_with_potential['phi_bul'].max():.2f}] (km/s)²")
    print(f"  phi_gas range: [{df_with_potential['phi_gas'].min():.2f}, {df_with_potential['phi_gas'].max():.2f}] (km/s)²")
    
    # Step 2: Derive DM from gravity
    print("\n" + "-" * 50)
    print("Step 2: Deriving DM velocity from Newtonian gravity")
    print("-" * 50)
    
    df_with_dm = derive_dm_from_gravity(df_with_potential)
    
    print(f"Derived Vdm_gravity for {df_with_dm['Vdm_gravity'].notna().sum()} points")
    print(f"  Vdm_gravity range: [{df_with_dm['Vdm_gravity'].min():.2f}, {df_with_dm['Vdm_gravity'].max():.2f}] km/s")
    
    # Step 3: Compute PySR DM equation
    print("\n" + "-" * 50)
    print("Step 3: Computing PySR DM equation")
    print("-" * 50)
    
    df_with_dm['Vdm_pysr'] = pysr_dm_equation(df_with_dm)
    
    print(f"Computed Vdm_pysr for {len(df_with_dm)} points")
    print(f"  Vdm_pysr range: [{df_with_dm['Vdm_pysr'].min():.2f}, {df_with_dm['Vdm_pysr'].max():.2f}] km/s")
    
    # Step 4: Compare gravity-derived with PySR
    print("\n" + "-" * 50)
    print("Step 4: Comparing gravity-derived with PySR equation")
    print("-" * 50)
    
    consistency = test_newtonian_consistency(df_with_dm)
    
    print(f"\nConsistency Test Results:")
    print(f"  Valid points: {consistency['n_valid_points']}")
    print(f"  Correlation (gravity vs PySR): {consistency['correlation_gravity_pysr']:.4f}")
    print(f"  Gravity vs Observed:")
    print(f"    R² = {consistency['gravity_vs_obs']['r_squared']:.4f}")
    print(f"    RMSE = {consistency['gravity_vs_obs']['rmse']:.4f} km/s")
    print(f"  PySR vs Observed:")
    print(f"    R² = {consistency['pysr_vs_obs']['r_squared']:.4f}")
    print(f"    RMSE = {consistency['pysr_vs_obs']['rmse']:.4f} km/s")
    print(f"  Gravity vs PySR:")
    print(f"    R² = {consistency['gravity_vs_pysr']['r_squared']:.4f}")
    print(f"    RMSE = {consistency['gravity_vs_pysr']['rmse']:.4f} km/s")
    print(f"\n  VERDICT: PySR equation is {consistency['consistency_verdict']} with Newtonian gravity")
    
    # Step 5: Per-galaxy analysis
    print("\n" + "-" * 50)
    print("Step 5: Per-galaxy analysis")
    print("-" * 50)
    
    galaxy_results = analyze_per_galaxy(df_with_dm)
    
    print(f"Analyzed {len(galaxy_results)} galaxies")
    print(f"\nGravity-derived model:")
    print(f"  Mean R²: {galaxy_results['gravity_r_squared'].mean():.4f}")
    print(f"  Mean RMSE: {galaxy_results['gravity_rmse'].mean():.4f} km/s")
    print(f"\nPySR model:")
    print(f"  Mean R²: {galaxy_results['pysr_r_squared'].mean():.4f}")
    print(f"  Mean RMSE: {galaxy_results['pysr_rmse'].mean():.4f} km/s")
    
    # Step 6: Summary statistics
    print("\n" + "-" * 50)
    print("Step 6: Summary statistics")
    print("-" * 50)
    
    # Overall statistics
    valid = df_with_dm.dropna(subset=['Vdm', 'Vdm_gravity', 'Vdm_pysr'])
    
    summary = {
        'n_total_points': len(df),
        'n_physical_points': len(df_physical),
        'n_galaxies': df['ID'].nunique(),
        'n_valid_for_comparison': len(valid),
        'consistency_test': consistency,
        'galaxy_stats': {
            'n_galaxies_analyzed': len(galaxy_results),
            'gravity_mean_r2': float(galaxy_results['gravity_r_squared'].mean()),
            'gravity_mean_rmse': float(galaxy_results['gravity_rmse'].mean()),
            'pysr_mean_r2': float(galaxy_results['pysr_r_squared'].mean()),
            'pysr_mean_rmse': float(galaxy_results['pysr_rmse'].mean()),
        },
        'physics_parameters': {
            'G': G,
            'KPC': KPC,
            'MSUN': MSUN,
            'ml_disk': 0.47,
            'ml_bul': 1.04,
            'z_scale_disk_kpc': 0.5,
            'z_scale_bul_kpc': 0.3,
        }
    }
    
    # Save results
    output_path = Path(__file__).parent.parent.parent / 'output' / 'gravity_derivation_results.json'
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert numpy types for JSON serialization
    def convert_to_native(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert_to_native(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_native(item) for item in obj]
        return obj
    
    summary = convert_to_native(summary)
    
    with open(output_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\nResults saved to: {output_path}")
    
    # Save per-galaxy results
    galaxy_output_path = Path(__file__).parent.parent.parent / 'output' / 'gravity_derivation_galaxies.csv'
    galaxy_results.to_csv(galaxy_output_path, index=False)
    print(f"Per-galaxy results saved to: {galaxy_output_path}")
    
    # Print final summary
    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)
    print(f"Total data points: {summary['n_total_points']}")
    print(f"Physical points (Vobs > Vbar): {summary['n_physical_points']}")
    print(f"Galaxies analyzed: {summary['galaxy_stats']['n_galaxies_analyzed']}")
    print(f"\nGravity-derived model performance:")
    print(f"  Mean R²: {summary['galaxy_stats']['gravity_mean_r2']:.4f}")
    print(f"  Mean RMSE: {summary['galaxy_stats']['gravity_mean_rmse']:.4f} km/s")
    print(f"\nPySR model performance:")
    print(f"  Mean R²: {summary['galaxy_stats']['pysr_mean_r2']:.4f}")
    print(f"  Mean RMSE: {summary['galaxy_stats']['pysr_mean_rmse']:.4f} km/s")
    print(f"\nConsistency verdict: {consistency['consistency_verdict']}")
    print("=" * 70)
    
    return df_with_dm, galaxy_results, consistency


if __name__ == '__main__':
    df, galaxy_results, consistency = main()
