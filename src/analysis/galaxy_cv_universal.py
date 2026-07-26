"""
Galaxy-level 5-fold cross-validation of the universal function.
Tests whether the power law Π₁ = A × Π₂^α is robust to held-out galaxies.
"""

import json
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.load_sparc import parse_mass_models, compute_derived_quantities

A0 = 1.2e-10


def load_data():
    """Load SPARC data and compute dimensionless Pi1 / Pi2 quantities.

    Parses the SPARC mass-model table, computes derived quantities
    (Vdm, Vbar, g_bar) with fixed disk/bulge M/L, and constructs the
    dimensionless variables Pi1 = Vdm / Vbar and Pi2 = g_bar / a₀.
    Non-physical and extreme-outlier points are filtered out.

    Returns
    -------
    pd.DataFrame
        Filtered data with columns 'ID', 'Pi1', 'Pi2' and the original
        radial-point index, ready for cross-validation fitting.
    """
    data_path = PROJECT_ROOT / "data" / "sparc" / "MassModels_Lelli2016c.mrt"

    df = parse_mass_models(str(data_path))
    df_ml = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)
    # Keep only galaxies with valid, positive dark-matter velocities
    mask = df_ml["Vdm"].notna() & (df_ml["Vdm"] > 0)
    dm = df_ml[mask].copy()

    # Construct dimensionless PI quantities used by the universal relation
    dm["Pi1"] = dm["Vdm"] / (dm["Vbar"] + 1e-30)
    dm["Pi2"] = dm["g_bar"] / A0

    # Filter out missing/infinite values and extreme outliers (Pi1 >= 50)
    valid = (
        dm["Pi1"].notna()
        & dm["Pi2"].notna()
        & (dm["Pi1"] > 0)
        & (dm["Pi2"] > 0)
        & (dm["Pi1"] < 50)
    )
    dm = dm[valid].copy()
    return dm


def galaxy_cv(df, n_folds=5):
    """Run n-fold galaxy-level cross-validation of the power-law fit.

    Randomly splits unique galaxies into n_folds. On each fold:
    1. Fits  Π₁ = A × Π₂^α via least-squares linear regression in log space.
    2. Evaluates R² on the training sample and on the held-out test galaxies.

    Parameters
    ----------
    df : pd.DataFrame
        Data with columns 'ID' (galaxy identifier), 'Pi1', 'Pi2'.
    n_folds : int, optional
        Number of cross-validation folds (default 5).

    Returns
    -------
    list of dict
        Per-fold results, each containing fold, n_train, n_test,
        points_train, points_test, A, alpha, r2_train, r2_test.
    """
    galaxies = df["ID"].unique()
    np.random.seed(42)
    np.random.shuffle(galaxies)
    fold_size = len(galaxies) // n_folds

    print(f"Total galaxies: {len(galaxies)}")
    print(f"Total points: {len(df)}")
    print(f"Fold size: ~{fold_size} galaxies\n")

    fold_results = []

    for fold in range(n_folds):
        # Split galaxies into train / test for this fold
        start = fold * fold_size
        end = start + fold_size if fold < n_folds - 1 else len(galaxies)
        test_ids = set(galaxies[start:end])
        train_ids = set(galaxies) - test_ids

        train = df[df["ID"].isin(train_ids)]
        test = df[df["ID"].isin(test_ids)]

        # Log-transform the PI quantities for linear fitting
        x_train = np.log10(train["Pi2"].values)
        y_train = np.log10(train["Pi1"].values)
        x_test = np.log10(test["Pi2"].values)
        y_test = np.log10(test["Pi1"].values)

        # Least-squares fit: log10(Pi1) = log10(A) + alpha * log10(Pi2)
        A = np.vstack([x_train, np.ones_like(x_train)]).T
        coeffs = np.linalg.lstsq(A, y_train, rcond=None)[0]
        alpha, logA = coeffs[0], coeffs[1]
        A_fit = 10 ** logA

        # Predictions in linear space for R² computation
        y_pred_train = A_fit * train["Pi2"].values ** alpha
        y_pred_test = A_fit * test["Pi2"].values ** alpha

        def calc_r2(y_obs, y_pred):
            """Compute the coefficient of determination R²."""
            ss_res = np.sum((y_obs - y_pred) ** 2)
            ss_tot = np.sum((y_obs - np.mean(y_obs)) ** 2)
            return 1 - ss_res / ss_tot if ss_tot > 0 else 0

        r2_train = calc_r2(train["Pi1"].values, y_pred_train)
        r2_test = calc_r2(test["Pi1"].values, y_pred_test)

        fold_results.append({
            "fold": fold + 1,
            "n_train": len(train_ids),
            "n_test": len(test_ids),
            "points_train": int(len(train)),
            "points_test": int(len(test)),
            "A": float(A_fit),
            "alpha": float(alpha),
            "r2_train": float(r2_train),
            "r2_test": float(r2_test),
        })

        print(f"Fold {fold + 1}: A={A_fit:.4f}, alpha={alpha:.4f}, "
              f"R2_train={r2_train:.4f}, R2_test={r2_test:.4f}")

    return fold_results


def analyze_results(results):
    """Aggregate cross-validation results and build the output summary.

    Computes mean and standard deviation of alpha, A, and R² across all
    folds, prints a summary table, and returns a structured dictionary
    ready for JSON serialisation.

    Parameters
    ----------
    results : list of dict
        Per-fold results from galaxy_cv().

    Returns
    -------
    dict
        Output with keys 'metadata', 'folds', and 'summary' containing
        aggregate statistics.
    """
    alphas = [r["alpha"] for r in results]
    As = [r["A"] for r in results]
    r2_trains = [r["r2_train"] for r in results]
    r2_tests = [r["r2_test"] for r in results]

    print(f"\nCross-validation summary:")
    print(f"  alpha: mean={np.mean(alphas):.4f}, std={np.std(alphas):.4f}")
    print(f"  A:     mean={np.mean(As):.4f}, std={np.std(As):.4f}")
    print(f"  R2_train: mean={np.mean(r2_trains):.4f}")
    print(f"  R2_test:  mean={np.mean(r2_tests):.4f} (std={np.std(r2_tests):.4f})")
    print(f"  Overfit delta: {np.mean(r2_trains) - np.mean(r2_tests):.4f}")

    output = {
        "metadata": {
            "method": "5-fold galaxy-level CV",
            "model": "Pi1 = A * Pi2^alpha",
            "fit_method": "log-space linear regression",
            "a0": A0,
        },
        "folds": results,
        "summary": {
            "alpha_mean": float(np.mean(alphas)),
            "alpha_std": float(np.std(alphas)),
            "A_mean": float(np.mean(As)),
            "A_std": float(np.std(As)),
            "r2_train_mean": float(np.mean(r2_trains)),
            "r2_test_mean": float(np.mean(r2_tests)),
            "r2_test_std": float(np.std(r2_tests)),
        },
    }
    return output


def main():
    """Run the galaxy-level cross-validation pipeline.

    Loads SPARC data, performs 5-fold galaxy-level CV, aggregates the
    per-fold results, and writes the output JSON to
    output/galaxy_cv_results.json.
    """
    print("=" * 70)
    print("Galaxy-Level 5-Fold Cross-Validation")
    print("=" * 70)

    dm = load_data()
    fold_results = galaxy_cv(dm, n_folds=5)
    output = analyze_results(fold_results)

    output_path = PROJECT_ROOT / "output" / "galaxy_cv_results.json"
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nSaved: {output_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
