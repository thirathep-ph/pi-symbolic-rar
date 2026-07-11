"""
Physically-Constrained PySR: Symbolic Regression on Dimensionless Variables
===========================================================================
Runs PySR on the dimensionless groups (Pi1, Pi2) from Buckingham Pi theorem,
ensuring all discovered equations are dimensionally consistent by construction.

Pi1 = V_DM / V_bar
Pi2 = g_bar / a0

Usage:
    python src/analysis/dimensional_pysr.py
"""

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "sparc" / "MassModels_Lelli2016c.mrt"
BAYESIAN_ML_PATH = PROJECT_ROOT / "output" / "bayesian_ml_results.json"
OUTPUT_PATH = PROJECT_ROOT / "output" / "dimensional_pysr_results.json"
MODEL_PATH = PROJECT_ROOT / "output" / "pysr_dimensionless_model.pkl"
OUTPUT_DIR = PROJECT_ROOT / "output"

A0 = 1.2e-10

sys.path.insert(0, str(PROJECT_ROOT))
from src.data.load_sparc import parse_mass_models, compute_derived_quantities


def load_data(ml_disk=0.47, ml_bul=1.04):
    """Load SPARC data and compute Pi1, Pi2 with given M/L ratios."""
    df = parse_mass_models(str(DATA_PATH))
    df = compute_derived_quantities(df, ml_disk=ml_disk, ml_bul=ml_bul)
    mask = df["Vdm"].notna() & (df["Vdm"] > 0)
    dm = df[mask].copy()
    Pi1 = dm["Vdm"].values / dm["Vbar"].values
    Pi2 = dm["g_bar"].values / A0
    valid = np.isfinite(Pi1) & np.isfinite(Pi2) & (Pi1 > 0) & (Pi2 > 0) & (Pi1 < 50)
    return Pi1[valid], Pi2[valid]


def fit_power_law(Pi1, Pi2):
    """Log-space linear fit: log(Pi1) = log(A) + alpha * log(Pi2)."""
    coeffs = np.polyfit(np.log10(Pi2), np.log10(Pi1), 1)
    alpha = coeffs[0]
    logA = coeffs[1]
    A = 10 ** logA
    pred = A * Pi2 ** alpha
    ss_res = np.sum((np.log10(Pi1) - np.log10(pred)) ** 2)
    ss_tot = np.sum((np.log10(Pi1) - np.mean(np.log10(Pi1))) ** 2)
    r2 = 1 - ss_res / ss_tot
    return A, alpha, r2


def main():
    print("=" * 60)
    print("Phase 2: Physically-Constrained PySR on Pi1 vs Pi2")
    print("=" * 60)

    print("\n[1/4] Loading SPARC data with global M/L...")
    Pi1, Pi2 = load_data()
    print(f"  Valid data points: {len(Pi1)}")

    print("\n[2/4] Fitting power law (log-space linear fit)...")
    A, alpha, r2 = fit_power_law(Pi1, Pi2)
    print(f"  Pi1 = {A:.4f} x Pi2^({alpha:.4f})")
    print(f"  R^2 (log-space): {r2:.4f}")
    gamma = 1 + 2 * alpha
    print(f"  DM-baryon coupling gamma = {gamma:.4f}")

    print("\n[3/4] Trying PySR dimensionless symbolic regression...")
    try:
        from pysr import PySRRegressor
        model = PySRRegressor(
            niterations=500,
            binary_operators=["+", "-", "*", "/", "^"],
            unary_operators=["exp", "log", "sqrt"],
            maxsize=15,
            populations=20,
            model_selection="best",
            elementwise_loss="L2DistLoss()",
            parsimony=0.0001,
            verbosity=0,
            temp_equation_file=False,
        )
        # Use raw Pi2 and Pi1 (no log transform) to let PySR discover power laws
        X = Pi2.reshape(-1, 1)
        y = Pi1
        model.fit(X, y)
        eqn = model.sympy()
        print(f"  Best equation: {eqn}")
        best = model.get_best()
        score = best.get("score", best.get("mse", 0))
        print(f"  Best score: {score:.4f}")
        import pickle
        with open(MODEL_PATH, "wb") as f:
            pickle.dump(model, f)
        print(f"  Model saved to {MODEL_PATH}")
    except ImportError:
        print("  PySR not available, skipping symbolic regression")
        model = None
    except Exception as e:
        print(f"  PySR failed: {e}")
        model = None

    print("\n[4/4] Saving results...")
    results = {
        "method": "Log-space linear fit on Pi1 vs Pi2",
        "n_data_points": len(Pi1),
        "ml_ratios": {"disk": 0.47, "bul": 1.04},
        "power_law": {
            "A": A,
            "alpha": alpha,
            "r2_log": r2,
            "gamma": gamma,
        },
    }
    if model is not None:
        eqn_str = str(model.sympy())
        best = model.get_best()
        score = best.get("score", best.get("mse", 0))
        results["pysr"] = {
            "equation": eqn_str,
            "score": float(score) if score else None,
        }
    with open(OUTPUT_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Results saved to {OUTPUT_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    main()
