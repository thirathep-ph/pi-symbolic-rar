"""
Cross-Validation for Universal Function
========================================
Test whether the universal function generalizes to held-out galaxies.
"""
import numpy as np
from pathlib import Path
from scipy.optimize import curve_fit
import json
import sys
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, str(Path(__file__).parent.parent))
from data.load_sparc import parse_mass_models, compute_derived_quantities

A0 = 1.2e-10

def compute_pi_groups(df, ml_disk=0.47, ml_bul=1.04):
    """Compute dimensionless Pi groups (Pi1, Pi2) from SPARC mass models.

    Parameters
    ----------
    df : pd.DataFrame
        Raw SPARC mass model data.
    ml_disk : float, optional
        Mass-to-light ratio for the disk (default 0.47).
    ml_bul : float, optional
        Mass-to-light ratio for the bulge (default 1.04).

    Returns
    -------
    tuple of np.ndarray
        Pi1  -- V_DM / V_baryon ratio
        Pi2  -- g_bar / a0 normalized baryonic acceleration
        ids  -- galaxy IDs corresponding to each data point
    """
    df_ml = compute_derived_quantities(df, ml_disk=ml_disk, ml_bul=ml_bul)
    mask = df_ml['Vdm'].notna() & (df_ml['Vdm'] > 0)
    dm = df_ml[mask].copy()
    
    Vdm = dm['Vdm'].values
    Vb = dm['Vbar'].values
    g_bar = dm['g_bar'].values
    
    Pi1 = Vdm / (Vb + 1e-30)
    Pi2 = g_bar / A0
    
    valid = np.isfinite(Pi1) & np.isfinite(Pi2) & (Pi1 > 0) & (Pi2 > 0) & (Pi1 < 50)
    return Pi1[valid], Pi2[valid], dm['ID'].values[valid]

def fit_power_law(Pi2_c, Pi1_m):
    """Fit the simple power-law Pi1 = A * Pi2^alpha via curve_fit.

    Parameters
    ----------
    Pi2_c : np.ndarray
        Bin-centre Pi2 values.
    Pi1_m : np.ndarray
        Mean Pi1 values per bin.

    Returns
    -------
    np.ndarray or None
        [A, alpha] fitted parameters, or None if convergence fails.
    """
    def power(x, A, alpha):
        return A * x**alpha
    try:
        popt, _ = curve_fit(power, Pi2_c, Pi1_m, p0=[0.8, -0.3])
        return popt
    except:
        return None

def bin_data(Pi1, Pi2, n_bins=30):
    """Log-spaced binning of Pi1 by Pi2 with geometric-mean bin centres.

    Parameters
    ----------
    Pi1 : np.ndarray
        Pi1 values to average within bins.
    Pi2 : np.ndarray
        Pi2 values used as the binning variable.
    n_bins : int, optional
        Number of log-spaced bins (default 30).

    Returns
    -------
    tuple of np.ndarray
        Pi2_c -- geometric-mean Pi2 bin centres
        Pi1_m -- median Pi1 per bin
    """
    Pi2_bins = np.logspace(np.log10(max(Pi2.min(), 1e-4)), np.log10(Pi2.max()), n_bins+1)
    Pi1_m, Pi2_c = [], []
    for i in range(n_bins):
        m = (Pi2 >= Pi2_bins[i]) & (Pi2 < Pi2_bins[i+1])
        if m.sum() < 3:
            continue
        Pi1_m.append(np.median(Pi1[m]))
        Pi2_c.append(np.sqrt(Pi2_bins[i] * Pi2_bins[i+1]))
    return np.array(Pi2_c), np.array(Pi1_m)

def compute_r2(Pi2_c, Pi1_m, A, alpha):
    """Compute R^2 for a power-law model with given parameters.

    Parameters
    ----------
    Pi2_c : np.ndarray
        Bin-centre Pi2 values.
    Pi1_m : np.ndarray
        Observed mean Pi1 per bin.
    A : float
        Power-law amplitude.
    alpha : float
        Power-law exponent.

    Returns
    -------
    float
        Coefficient of determination.
    """
    pred = A * Pi2_c**alpha
    ss_res = np.sum((Pi1_m - pred)**2)
    ss_tot = np.sum((Pi1_m - np.mean(Pi1_m))**2)
    return 1 - ss_res / ss_tot

def main():
    """Run 5-fold galaxy-level cross-validation of the universal power-law function.

    Galaxies are split into 5 folds by galaxy ID. The model is fit on training
    galaxies and evaluated on held-out galaxies to test whether the universal
    function generalizes to unseen galaxies. Results are saved to JSON.
    """
    data_path = Path(__file__).parent.parent.parent / 'data' / 'sparc' / 'MassModels_Lelli2016c.mrt'
    print("Loading data...")
    df = parse_mass_models(str(data_path))
    
    Pi1_all, Pi2_all, ids_all = compute_pi_groups(df)
    
    unique_galaxies = np.unique(ids_all)
    n_galaxies = len(unique_galaxies)
    
    # 5-fold CV: galaxies are held out at the galaxy level, not the data-point level
    n_folds = 5
    np.random.seed(42)
    np.random.shuffle(unique_galaxies)
    fold_size = n_galaxies // n_folds
    
    cv_results = {'folds': [], 'train_r2': [], 'test_r2': [], 'train_alpha': [], 'test_alpha': []}
    
    for fold in range(n_folds):
        start = fold * fold_size
        end = start + fold_size if fold < n_folds - 1 else n_galaxies
        
        test_gals = set(unique_galaxies[start:end])
        train_gals = set(unique_galaxies[:start].tolist() + unique_galaxies[end:].tolist())
        
        # Create boolean masks for training and held-out galaxies
        train_mask = np.array([g in train_gals for g in ids_all])
        test_mask = np.array([g in test_gals for g in ids_all])
        
        Pi2_train_c, Pi1_train_m = bin_data(Pi1_all[train_mask], Pi2_all[train_mask])
        Pi2_test_c, Pi1_test_m = bin_data(Pi1_all[test_mask], Pi2_all[test_mask])
        
        # Fit power law on training galaxies
        popt = fit_power_law(Pi2_train_c, Pi1_train_m)
        if popt is None:
            continue
        
        A, alpha = popt
        train_r2 = compute_r2(Pi2_train_c, Pi1_train_m, A, alpha)
        test_r2 = compute_r2(Pi2_test_c, Pi1_test_m, A, alpha)  # Generalization to unseen galaxies
        
        cv_results['folds'].append(fold + 1)
        cv_results['train_r2'].append(float(train_r2))
        cv_results['test_r2'].append(float(test_r2))
        cv_results['train_alpha'].append(float(alpha))
        cv_results['test_alpha'].append(float(alpha))
        
        print(f"Fold {fold+1}: train_R2={train_r2:.4f}, test_R2={test_r2:.4f}, alpha={alpha:.4f}")
    
    # Summary: mean +/- std across folds quantifies stability and generalization
    print(f"\n{'='*50}")
    print(f"CV Summary ({n_folds}-fold by galaxy)")
    print(f"{'='*50}")
    print(f"Train R²: {np.mean(cv_results['train_r2']):.4f} +/- {np.std(cv_results['train_r2']):.4f}")
    print(f"Test R²:  {np.mean(cv_results['test_r2']):.4f} +/- {np.std(cv_results['test_r2']):.4f}")
    print(f"Alpha:    {np.mean(cv_results['train_alpha']):.4f} +/- {np.std(cv_results['train_alpha']):.4f}")
    
    # Save per-fold results to JSON for downstream analysis
    output_path = Path(__file__).parent.parent.parent / 'output' / 'cv_results.json'
    with open(output_path, 'w') as f:
        json.dump(cv_results, f, indent=2)
    print(f"Saved to: {output_path}")

if __name__ == '__main__':
    main()
