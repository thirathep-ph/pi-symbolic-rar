"""
Bootstrap Confidence Intervals for Universal Function Parameters
================================================================
Universal function:  Pi1 = A * Pi2^(-alpha) * (1 + Pi2^beta)^gamma
where Pi1 = V_DM / V_baryon, Pi2 = g_bar / a0.

Best-fit parameters (reference): A=0.8105, alpha=0.2883, beta=2.7430, gamma=-0.0370.

Procedure
---------
1. Load SPARC data via src/data/load_sparc.py.
2. Compute Pi1, Pi2 for every valid data point.
3. Repeat 1000 times:
   a. Resample data points with replacement.
   b. Re-bin by Pi2 (30 log-spaced bins).
   c. Re-fit the generalized function.
   d. Store the four parameters.
4. Compute 95 % confidence intervals (2.5th and 97.5th percentiles).
5. Print mean, std, 95 % CI for each parameter.
6. Save results to output/bootstrap_results.json.
"""

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

warnings.filterwarnings("ignore")

# Ensure project root is on path so `src.data.load_sparc` is importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.load_sparc import parse_mass_models, compute_derived_quantities  # noqa: E402

# MOND acceleration scale
A0 = 1.2e-10  # m/s^2

# Reference best-fit parameters (for reporting only)
REF_PARAMS = {"A": 0.8105, "alpha": 0.2883, "beta": 2.7430, "gamma": -0.0370}

# Bootstrap configuration
N_BOOTSTRAPS = 1000
N_BINS = 30
CONFIDENCE = 0.95
RANDOM_SEED = 42


def compute_pi_groups(df: pd.DataFrame):
    """Compute Pi1 = Vdm/Vbar and Pi2 = g_bar/a0, returning clean arrays."""
    mask = df["Vdm"].notna() & (df["Vdm"] > 0)
    dm = df[mask]

    Vdm = dm["Vdm"].values  # km/s
    Vb = dm["Vbar"].values  # km/s
    g_bar = dm["g_bar"].values  # m/s^2

    Pi1 = Vdm / (Vb + 1e-30)
    Pi2 = g_bar / A0

    valid = (
        np.isfinite(Pi1)
        & np.isfinite(Pi2)
        & (Pi1 > 0)
        & (Pi2 > 0)
        & (Pi1 < 50)
    )
    return Pi1[valid], Pi2[valid]


def bin_by_pi2(Pi2: np.ndarray, Pi1: np.ndarray, n_bins: int = N_BINS):
    """Bin data by Pi2 (log-spaced) and return bin centres, mean Pi1, counts."""
    lo = max(Pi2.min(), 1e-4)
    hi = Pi2.max()
    edges = np.logspace(np.log10(lo), np.log10(hi), n_bins + 1)

    centres, means, counts = [], [], []
    for i in range(n_bins):
        m = (Pi2 >= edges[i]) & (Pi2 < edges[i + 1])
        if m.sum() < 3:
            continue
        centres.append(np.sqrt(edges[i] * edges[i + 1]))  # geometric mean
        means.append(np.median(Pi1[m]))
        counts.append(int(m.sum()))

    return np.array(centres), np.array(means), np.array(counts)


def generalized_fn(x, A, alpha, beta, gamma):
    """Pi1 = A * Pi2^(-alpha) * (1 + Pi2^beta)^gamma"""
    return A * x ** (-alpha) * (1.0 + x ** beta) ** gamma


def fit_generalized(Pi2_c: np.ndarray, Pi1_m: np.ndarray):
    """Fit the generalized function, returning (A, alpha, beta, gamma) or None."""
    popt, _ = curve_fit(
        generalized_fn,
        Pi2_c,
        Pi1_m,
        p0=[1.0, 0.25, 1.0, -0.5],
        bounds=([0.0, -2.0, 0.0, -3.0], [20.0, 2.0, 5.0, 3.0]),
        maxfev=50000,
    )
    return popt  # (A, alpha, beta, gamma)


def main():
    print("=" * 60)
    print("Bootstrap Confidence Intervals — Universal Function")
    print("=" * 60)

    # 1. Load SPARC data
    print("\n[1/4] Loading SPARC data...")
    data_path = PROJECT_ROOT / "data" / "sparc" / "MassModels_Lelli2016c.mrt"
    df = parse_mass_models(str(data_path))
    df_ml = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)

    # 2. Compute Pi groups
    print("\n[2/4] Computing Pi groups...")
    Pi1, Pi2 = compute_pi_groups(df_ml)
    n_points = len(Pi1)
    print(f"  Valid data points: {n_points}")
    print(f"  Pi1 median={np.median(Pi1):.3f}, mean={np.mean(Pi1):.3f}")
    print(f"  Pi2 range=[{Pi2.min():.3e}, {Pi2.max():.3e}]")

    # 3. Bootstrap iterations
    print(f"\n[3/4] Running {N_BOOTSTRAPS} bootstrap iterations...")
    rng = np.random.default_rng(RANDOM_SEED)
    param_samples = []  # list of (A, alpha, beta, gamma)
    n_failures = 0

    for i in range(N_BOOTSTRAPS):
        # Resample data points with replacement
        idx = rng.integers(0, n_points, size=n_points)
        Pi1_b, Pi2_b = Pi1[idx], Pi2[idx]

        # Re-bin by Pi2
        Pi2_c, Pi1_m, _ = bin_by_pi2(Pi2_b, Pi1_b, n_bins=N_BINS)

        if len(Pi2_c) < 5:
            n_failures += 1
            continue

        # Re-fit
        try:
            popt = fit_generalized(Pi2_c, Pi1_m)
            param_samples.append(popt)
        except RuntimeError:
            n_failures += 1
            continue

        if (i + 1) % 200 == 0:
            print(f"  Completed {i + 1}/{N_BOOTSTRAPS} iterations...")

    param_arr = np.array(param_samples)  # shape (n_success, 4)
    n_success = len(param_arr)
    print(f"  Successful fits: {n_success}/{N_BOOTSTRAPS}  (failures: {n_failures})")

    # 4. Compute statistics
    print("\n[4/4] Computing confidence intervals and saving results...")
    param_names = ["A", "alpha", "beta", "gamma"]
    lower_q = (1 - CONFIDENCE) / 2 * 100  # 2.5 %
    upper_q = (1 + CONFIDENCE) / 2 * 100  # 97.5 %

    results = {
        "metadata": {
            "n_bootstraps": N_BOOTSTRAPS,
            "n_successful": n_success,
            "n_failures": n_failures,
            "n_bins": N_BINS,
            "confidence_level": CONFIDENCE,
            "random_seed": RANDOM_SEED,
            "n_data_points": int(n_points),
            "a0": A0,
            "ml_disk": 0.47,
            "ml_bulge": 1.04,
            "reference_best_fit": REF_PARAMS,
        },
        "parameters": {},
    }

    print()
    print(f"  {'Param':<8s} {'Mean':>10s} {'Std':>10s} "
          f"{'2.5%':>10s} {'97.5%':>10s} {'Ref':>10s}")
    print("  " + "-" * 58)

    for j, name in enumerate(param_names):
        samples = param_arr[:, j]
        mean = float(np.mean(samples))
        std = float(np.std(samples))
        lo = float(np.percentile(samples, lower_q))
        hi = float(np.percentile(samples, upper_q))
        ref = REF_PARAMS[name]

        results["parameters"][name] = {
            "mean": mean,
            "std": std,
            "ci_lower": lo,
            "ci_upper": hi,
            "reference": ref,
            "samples": samples.tolist(),
        }

        print(f"  {name:<8s} {mean:10.4f} {std:10.4f} "
              f"{lo:10.4f} {hi:10.4f} {ref:10.4f}")

    print("  " + "-" * 58)

    # Save
    output_path = PROJECT_ROOT / "output" / "bootstrap_results.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n  Saved to: {output_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
