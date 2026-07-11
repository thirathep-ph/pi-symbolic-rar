"""
Final PySR Run: Physical Constants + Dimensionless Features + High Parsimony
==============================================================================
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

# Physical constants (SI)
A0 = 1.2e-10       # m/s^2 (MOND)
G = 6.674e-11      # m^3/kg/s^2
C = 2.998e8        # m/s
H0 = 67.4 * 1000 / (3.086e22)  # s^-1 (67.4 km/s/Mpc)
MSUN = 1.989e30    # kg
PC = 3.086e16      # m
KPC = 3.086e19     # m
MPC = 3.086e22     # m
HBAR = 1.055e-34   # J*s
MP = 1.673e-27     # kg (proton)
RHOCRIT = 8.6e-27  # kg/m^3


def create_dimensionless_features(df):
    """Create ALL dimensionless features from data + physical constants."""
    df_ml = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)
    
    # SI conversions
    R_m = df_ml['R'].values * KPC
    Vobs_ms = df_ml['Vobs'].values * 1000
    Vgas_ms = df_ml['Vgas'].values * 1000
    Vdisk_ms = df_ml['Vdisk'].values * 1000
    Vbul_ms = df_ml['Vbul'].values * 1000
    g_obs = df_ml['g_obs'].values
    g_bar = df_ml['g_bar'].values
    SBdisk = df_ml['SBdisk'].values
    SBbul = df_ml['SBbul'].values
    D_m = df_ml['D'].values * MPC
    
    # Gas fraction
    gas_frac = df_ml['Vgas'].values**2 / (df_ml['Vobs'].values**2 + 1e-10)
    
    features = {}
    
    # === DATA FEATURES (dimensionless) ===
    features['g_bar_a0'] = g_bar / A0
    features['gas_frac'] = gas_frac
    features['Vobs_c'] = Vobs_ms / C
    features['Vdisk_Vobs'] = Vdisk_ms / (Vobs_ms + 1e-10)
    features['Vbul_Vobs'] = Vbul_ms / (Vobs_ms + 1e-10)
    features['Vgas_Vobs'] = Vgas_ms / (Vobs_ms + 1e-10)
    features['R_Hubble'] = R_m * H0 / C
    features['SB_phys'] = SBdisk * G / (H0 * C)
    
    # === DYNAMICAL FEATURES ===
    features['acc_ratio'] = Vobs_ms**2 / (R_m * A0)
    features['virial'] = Vobs_ms / np.sqrt(G * MSUN / (R_m + 1e-10))
    features['mass_light'] = Vobs_ms**2 * R_m / (G * MSUN)
    features['dyn_time'] = Vobs_ms**3 / (G * MSUN * H0)
    features['baryon_frac'] = (Vdisk_ms**2 + Vbul_ms**2) / (Vobs_ms**2 + 1e-10)
    
    # === COSMOLOGICAL FEATURES ===
    features['overdensity'] = RHOCRIT * R_m**3 / MSUN
    features['expansion'] = H0**2 * R_m**2 / (Vobs_ms**2 + 1e-10)
    features['hubble_flow'] = Vobs_ms / (H0 * R_m + 1e-10)
    
    # === QUANTUM FEATURES ===
    features['deBroglie'] = HBAR / (MP * Vobs_ms * R_m + 1e-10)
    n = len(Vobs_ms)
    features['quantum_cosmo'] = np.full(n, HBAR * H0 / (MP * C**2))
    features['mond_quantum'] = np.full(n, A0 * HBAR / (MP * C**3))
    
    # === MOND FEATURES ===
    features['sqrt_gbar_a0'] = np.sqrt(g_bar / A0)
    features['log_gbar_a0'] = np.log10(g_bar / A0 + 1e-30)
    features['a0_gbar'] = A0 / (g_bar + 1e-30)
    
    # Target
    features['g_obs_a0'] = g_obs / A0
    
    feature_names = [k for k in features.keys() if k != 'g_obs_a0']
    target = features['g_obs_a0']
    
    X = np.column_stack([features[k] for k in feature_names])
    y = target
    
    # Filter valid
    valid = np.isfinite(X).all(axis=1) & np.isfinite(y)
    X, y = X[valid], y[valid]
    
    print(f"Features ({len(feature_names)}):")
    for i, name in enumerate(feature_names):
        print(f"  x{i}: {name}")
    print(f"\nTotal valid points: {len(y)}")
    
    return X, y, feature_names, df_ml['ID'].values[valid]


def create_dm_features(df):
    """Create DM profile features."""
    df_ml = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)
    mask = df_ml['Vdm'].notna() & (df_ml['Vdm'] > 0)
    df_dm = df_ml[mask].copy()
    
    R_m = df_dm['R'].values * KPC
    Vobs_ms = df_dm['Vobs'].values * 1000
    Vgas_ms = df_dm['Vgas'].values * 1000
    Vdisk_ms = df_dm['Vdisk'].values * 1000
    Vbul_ms = df_dm['Vbul'].values * 1000
    
    features = {
        'logVobs': np.log10(Vobs_ms),
        'logVdisk': np.log10(Vdisk_ms + 1e-10),
        'logVbul': np.log10(Vbul_ms + 1e-10),
        'logVgas': np.log10(Vgas_ms + 1e-10),
        'logR': np.log10(R_m),
        'Vdisk_Vobs': Vdisk_ms / (Vobs_ms + 1e-10),
        'Vbul_Vobs': Vbul_ms / (Vobs_ms + 1e-10),
        'Vgas_Vobs': Vgas_ms / (Vobs_ms + 1e-10),
    }
    
    feature_names = list(features.keys())
    X = np.column_stack([features[k] for k in feature_names])
    y = np.log10(df_dm['Vdm'].values * 1000)  # log10(Vdm in m/s)
    
    valid = np.isfinite(X).all(axis=1) & np.isfinite(y)
    X, y = X[valid], y[valid]
    
    print(f"\nDM features ({len(feature_names)}):")
    for i, name in enumerate(feature_names):
        print(f"  x{i}: {name}")
    print(f"Total valid points: {len(y)}")
    
    return X, y, feature_names, df_dm['ID'].values[valid]


def run_pysr(X_train, y_train, fnames, output_dir, name, n_iter=100):
    """Run PySR with high parsimony to avoid meaningless constants."""
    print(f"\n{'='*70}")
    print(f"PySR: {name}")
    print(f"{'='*70}")
    
    model = PySRRegressor(
        niterations=n_iter,
        binary_operators=["+", "-", "*", "/"],
        unary_operators=["exp", "log", "sqrt"],
        complexity_of_operators={"/": 2, "exp": 3, "log": 3, "sqrt": 2},
        maxsize=20, populations=15, model_selection="best",
        verbosity=1,
        parsimony=0.01,  # Higher = prefers features over constants
        turbo=True, batching=True, batch_size=500,
    )
    
    print(f"Training: {len(X_train)} points, {X_train.shape[1]} features")
    print(f"Parsimony: 0.01 (high - prefers features over constants)")
    
    start = time.time()
    model.fit(X_train, y_train, variable_names=fnames)
    elapsed = time.time() - start
    
    print(f"\nCompleted in {elapsed:.1f}s")
    print(f"Best equation: {model.sympy()}")
    
    # Check if equation uses physical features or meaningless constants
    best_eq = str(model.sympy())
    has_constants = any(c.isdigit() for c in best_eq.split('.')[0] if len(best_eq.split('.')[0]) > 3)
    
    model_path = Path(output_dir) / 'pysr_models' / f'{name}_final.pkl'
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    
    print(f"\nTop 10 Equations:")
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
    
    # RAR with physical constants
    X, y, fnames, gids = create_dimensionless_features(df)
    np.random.seed(42)
    unique_gal = np.unique(gids)
    n_test = max(1, int(len(unique_gal) * 0.2))
    test_gal = set(np.random.choice(unique_gal, n_test, replace=False))
    train_mask = np.array([g not in test_gal for g in gids])
    
    model_rar = run_pysr(X[train_mask], y[train_mask], fnames, output_dir, 'rar')
    
    # DM profile
    X, y, fnames, gids = create_dm_features(df)
    train_mask = np.array([g not in test_gal for g in gids])
    model_dm = run_pysr(X[train_mask], y[train_mask], fnames, output_dir, 'dm')


if __name__ == '__main__':
    main()
