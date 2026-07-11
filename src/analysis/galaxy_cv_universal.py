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


def main():
    data_path = PROJECT_ROOT / "data" / "sparc" / "MassModels_Lelli2016c.mrt"

    print("=" * 70)
    print("Galaxy-Level 5-Fold Cross-Validation")
    print("=" * 70)

    df = parse_mass_models(str(data_path))
    df_ml = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)
    mask = df_ml["Vdm"].notna() & (df_ml["Vdm"] > 0)
    dm = df_ml[mask].copy()

    dm["Pi1"] = dm["Vdm"] / (dm["Vbar"] + 1e-30)
    dm["Pi2"] = dm["g_bar"] / A0

    valid = (
        dm["Pi1"].notna()
        & dm["Pi2"].notna()
        & (dm["Pi1"] > 0)
        & (dm["Pi2"] > 0)
        & (dm["Pi1"] < 50)
    )
    dm = dm[valid].copy()

    galaxies = dm["ID"].unique()
    np.random.seed(42)
    np.random.shuffle(galaxies)
    fold_size = len(galaxies) // 5

    print(f"\nTotal galaxies: {len(galaxies)}")
    print(f"Total points: {len(dm)}")
    print(f"Fold size: ~{fold_size} galaxies\n")

    fold_results = []

    for fold in range(5):
        start = fold * fold_size
        end = start + fold_size if fold < 4 else len(galaxies)
        test_ids = set(galaxies[start:end])
        train_ids = set(galaxies) - test_ids

        train = dm[dm["ID"].isin(train_ids)]
        test = dm[dm["ID"].isin(test_ids)]

        x_train = np.log10(train["Pi2"].values)
        y_train = np.log10(train["Pi1"].values)
        x_test = np.log10(test["Pi2"].values)
        y_test = np.log10(test["Pi1"].values)

        A = np.vstack([x_train, np.ones_like(x_train)]).T
        coeffs = np.linalg.lstsq(A, y_train, rcond=None)[0]
        alpha, logA = coeffs[0], coeffs[1]
        A_fit = 10**logA

        y_pred_train = A_fit * train["Pi2"].values**alpha
        y_pred_test = A_fit * test["Pi2"].values**alpha

        def calc_r2(y_obs, y_pred):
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

        print(f"Fold {fold+1}: A={A_fit:.4f}, alpha={alpha:.4f}, "
              f"R2_train={r2_train:.4f}, R2_test={r2_test:.4f}")

    alphas = [r["alpha"] for r in fold_results]
    As = [r["A"] for r in fold_results]
    r2_trains = [r["r2_train"] for r in fold_results]
    r2_tests = [r["r2_test"] for r in fold_results]

    print(f"\nCross-validation summary:")
    print(f"  alpha: mean={np.mean(alphas):.4f}, std={np.std(alphas):.4f}")
    print(f"  A:     mean={np.mean(As):.4f}, std={np.std(As):.4f}")
    print(f"  R2_train: mean={np.mean(r2_trains):.4f}")
    print(f"  R2_test:  mean={np.mean(r2_tests):.4f} (std={np.std(r2_tests):.4f})")
    print(f"  Overfit delta: {np.mean(r2_trains)-np.mean(r2_tests):.4f}")

    output = {
        "metadata": {
            "method": "5-fold galaxy-level CV",
            "model": "Pi1 = A * Pi2^alpha",
            "fit_method": "log-space linear regression",
            "a0": A0,
        },
        "folds": fold_results,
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

    output_path = PROJECT_ROOT / "output" / "galaxy_cv_results.json"
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nSaved: {output_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
