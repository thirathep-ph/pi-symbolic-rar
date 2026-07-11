"""
Galactic Natural Units + Physical Constants
============================================
Re-run PySR with ALL data features and physical constants
in Galactic Natural Units for dimensional consistency.

Galactic Natural Units:
- Length: 1 kpc = 3.086e19 m
- Time: 1 Myr = 3.156e13 s  
- Mass: 1e12 Msun = 1.989e42 kg
- Velocity: 978 km/s
- Acceleration: 3.1e-11 m/s^2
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

# Galactic Natural Units
KPC = 3.086e19      # m
MYR = 3.156e13      # s
M12 = 1.989e42      # kg (1e12 Msun)
V_GAL = KPC / MYR   # 978 km/s
A_GAL = KPC / MYR**2  # 3.1e-11 m/s^2

# Physical constants (in Galactic Natural Units)
G_GAL = 6.674e-11 * M12 * MYR**2 / KPC**3  # G in kpc^3 / (1e12 Msun) / Myr^2
C_GAL = 3e8 * MYR / KPC  # c in kpc/Myr
A0_GAL = 1.2e-10 / A_GAL  # a0 in galactic acceleration units
MSUN_GAL = 1.989e30 / M12  # Msun in galactic mass units
PC_GAL = 3.086e16 / KPC  # pc in kpc
MPC_GAL = 3.086e22 / KPC  # Mpc in kpc
HBAR_GAL = 1.055e-34 * MYR / (M12 * KPC**2)  # hbar in galactic units
MP_GAL = 1.673e-27 / M12  # proton mass in galactic units


def prepare_galactic_data(df):
    """Prepare data in Galactic Natural Units."""
    print("=" * 70)
    print("Galactic Natural Units Data")
    print("=" * 70)
    
    df_ml = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)
    
    # RAR data
    mask_rar = (df_ml['g_bar'] > 1e-13) & (df_ml['g_obs'] > 1e-13)
    df_rar = df_ml[mask_rar].copy()
    
    # DM data
    mask_dm = df_ml['Vdm'].notna() & (df_ml['Vdm'] > 0)
    df_dm = df_ml[mask_dm].copy()
    
    print(f"RAR data: {len(df_rar)} points")
    print(f"DM data: {len(df_dm)} points")
    print(f"\nGalactic Natural Units:")
    print(f"  Length: 1 kpc")
    print(f"  Time: 1 Myr")
    print(f"  Mass: 1e12 Msun")
    print(f"  Velocity: {V_GAL:.0f} km/s")
    print(f"  Acceleration: {A_GAL:.2e} m/s^2")
    
    return df_rar, df_dm


def create_features_rar(df_rar):
    """Create RAR features in Galactic Natural Units."""
    # Data features
    features = {
        'g_bar': df_rar['g_bar'].values / A_GAL,
        'gas_frac': (df_rar['Vgas']**2 / (df_rar['Vobs']**2 + 1e-10)).values,
        'R': df_rar['R'].values,  # already in kpc
        'Vobs': df_rar['Vobs'].values / V_GAL,
        'Vdisk': df_rar['Vdisk'].values / V_GAL,
        'Vbul': df_rar['Vbul'].values / V_GAL,
        'SBdisk': df_rar['SBdisk'].values,  # L_sun/pc^2
        'SBbul': df_rar['SBbul'].values,
        'D': df_rar['D'].values,  # Mpc
    }
    
    # Physical constants (broadcast to same length)
    n = len(df_rar)
    constants = {
        'a0': np.full(n, A0_GAL),
        'G': np.full(n, G_GAL),
        'c': np.full(n, C_GAL),
        'Msun': np.full(n, MSUN_GAL),
        'pc': np.full(n, PC_GAL),
        'Mpc': np.full(n, MPC_GAL),
        'hbar': np.full(n, HBAR_GAL),
        'mp': np.full(n, MP_GAL),
    }
    
    # Combine
    all_features = {**features, **constants}
    feature_names = list(all_features.keys())
    X = np.column_stack([all_features[k] for k in feature_names])
    y = df_rar['g_obs'].values / A_GAL
    
    print(f"\nRAR features ({len(feature_names)}):")
    for i, name in enumerate(feature_names):
        print(f"  x{i}: {name}")
    
    return X, y, feature_names, df_rar['ID'].values


def create_features_dm(df_dm):
    """Create DM profile features in Galactic Natural Units."""
    features = {
        'R': df_dm['R'].values,
        'Vobs': df_dm['Vobs'].values / V_GAL,
        'Vgas': df_dm['Vgas'].values / V_GAL,
        'Vdisk': df_dm['Vdisk'].values / V_GAL,
        'Vbul': df_dm['Vbul'].values / V_GAL,
        'SBdisk': df_dm['SBdisk'].values,
        'SBbul': df_dm['SBbul'].values,
        'D': df_dm['D'].values,
    }
    
    n = len(df_dm)
    constants = {
        'a0': np.full(n, A0_GAL),
        'G': np.full(n, G_GAL),
        'c': np.full(n, C_GAL),
        'Msun': np.full(n, MSUN_GAL),
        'pc': np.full(n, PC_GAL),
    }
    
    all_features = {**features, **constants}
    feature_names = list(all_features.keys())
    X = np.column_stack([all_features[k] for k in feature_names])
    y = np.log10(df_dm['Vdm'].values)  # log for numerical stability
    
    print(f"\nDM features ({len(feature_names)}):")
    for i, name in enumerate(feature_names):
        print(f"  x{i}: {name}")
    
    return X, y, feature_names, df_dm['ID'].values


def run_pysr(X_train, y_train, feature_names, output_dir, name, n_iter=200):
    """Run PySR with Galactic Natural Units."""
    print(f"\n{'='*70}")
    print(f"PySR: {name} (Galactic Natural Units)")
    print(f"{'='*70}")
    
    model = PySRRegressor(
        niterations=n_iter,
        binary_operators=["+", "-", "*", "/", "^"],
        unary_operators=["exp", "log", "sqrt", "abs"],
        constraints={"^": (-1, 1)},
        nested_constraints={"exp": {"exp": 0, "log": 0}, "log": {"log": 0, "exp": 0}},
        complexity_of_operators={"/": 2, "^": 2, "exp": 3, "log": 3, "sqrt": 2},
        maxsize=30, populations=15, model_selection="best",
        verbosity=1, parsimony=0.001, turbo=True,
        batching=True, batch_size=500,
    )
    
    print(f"Training: {len(X_train)} points, {X_train.shape[1]} features")
    start = time.time()
    model.fit(X_train, y_train, variable_names=feature_names)
    elapsed = time.time() - start
    
    print(f"\nCompleted in {elapsed:.1f}s")
    print(f"Best equation: {model.sympy()}")
    
    # Save
    model_path = Path(output_dir) / 'pysr_models' / f'{name}_galactic.pkl'
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    
    # Print top equations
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
    df_rar, df_dm = prepare_galactic_data(df)
    
    # RAR
    X, y, fnames, gids = create_features_rar(df_rar)
    np.random.seed(42)
    unique_gal = np.unique(gids)
    n_test = max(1, int(len(unique_gal) * 0.2))
    test_gal = set(np.random.choice(unique_gal, n_test, replace=False))
    train_mask = np.array([g not in test_gal for g in gids])
    model_rar = run_pysr(X[train_mask], y[train_mask], fnames, output_dir, 'rar')
    
    # DM profile
    X, y, fnames, gids = create_features_dm(df_dm)
    train_mask = np.array([g not in test_gal for g in gids])
    model_dm = run_pysr(X[train_mask], y[train_mask], fnames, output_dir, 'dm')


if __name__ == '__main__':
    main()
