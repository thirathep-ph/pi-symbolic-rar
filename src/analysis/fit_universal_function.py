"""
Universal Function Fitting for SPARC RAR Data
==============================================
Loads SPARC data, computes dimensionless Pi groups:
    Pi1 = V_DM / V_baryon
    Pi2 = g_bar / a0
Bins by Pi2, computes mean Pi1 per bin, and fits multiple functional forms:
    a. Power law:               Pi1 = A * Pi2^alpha
    b. MOND interpolation:      Pi1 = A * Pi2^(-1/4) * (1 + Pi2^(1/2))^(-1/2)
    c. Generalized:             Pi1 = A * Pi2^(-alpha) * (1 + Pi2^beta)^gamma
    d. Log:                     Pi1 = A * log10(Pi2) + B
    e. PySR-like:               Pi1 = sqrt((log10(Pi2) + c1) * (c2 - 1/Pi2))
Reports R^2 for each fit and saves results to output/universal_function_fits.json.
"""

import json
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

warnings.filterwarnings("ignore")

# Ensure project root is on path so `src.data.load_sparc` is importable
# __file__ is src/analysis/fit_universal_function.py, so go up 2 levels to reach d:\pysr_sparc
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.load_sparc import parse_mass_models, compute_derived_quantities  # noqa: E402

# MOND acceleration scale
A0 = 1.2e-10  # m/s^2


def r_squared(y_obs: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute the coefficient of determination (R^2) for predicted vs observed values.

    Parameters
    ----------
    y_obs : np.ndarray
        Observed (true) values.
    y_pred : np.ndarray
        Predicted values from the model.

    Returns
    -------
    float
        R^2 in [0, 1]; 1 = perfect fit, 0 = no predictive skill.
    """
    ss_res = np.sum((y_obs - y_pred) ** 2)
    ss_tot = np.sum((y_obs - np.mean(y_obs)) ** 2)
    if ss_tot == 0:
        return 0.0
    return 1.0 - ss_res / ss_tot


def bin_by_pi2(Pi2: np.ndarray, Pi1: np.ndarray, n_bins: int = 40):
    """Bin Pi1 by Pi2 using log-spaced bins and compute per-bin statistics.

    Geometric-mean bin centres are used to preserve log-space symmetry.
    Bins with fewer than 3 data points are discarded.

    Parameters
    ----------
    Pi2 : np.ndarray
        Pi2 values (g_bar / a0) used as the binning variable.
    Pi1 : np.ndarray
        Pi1 values (V_DM / V_baryon) to average within bins.
    n_bins : int, optional
        Number of log-spaced bins (default 40).

    Returns
    -------
    tuple of np.ndarray
        centres -- geometric-mean Pi2 of each bin
        means   -- median Pi1 in each bin
        stds    -- standard deviation of Pi1 in each bin
        counts  -- number of data points per bin
    """
    lo = max(Pi2.min(), 1e-4)
    hi = Pi2.max()
    edges = np.logspace(np.log10(lo), np.log10(hi), n_bins + 1)

    centres, means, stds, counts = [], [], [], []
    for i in range(n_bins):
        m = (Pi2 >= edges[i]) & (Pi2 < edges[i + 1])
        if m.sum() < 3:
            continue
        centres.append(np.sqrt(edges[i] * edges[i + 1]))  # geometric mean
        means.append(np.median(Pi1[m]))
        stds.append(np.std(Pi1[m]))
        counts.append(int(m.sum()))

    return (
        np.array(centres),
        np.array(means),
        np.array(stds),
        np.array(counts),
    )


def fit_power_law(Pi2_c: np.ndarray, Pi1_m: np.ndarray):
    """Fit a simple power law: Pi1 = A * Pi2^alpha.

    Parameters
    ----------
    Pi2_c : np.ndarray
        Bin-centre Pi2 values.
    Pi1_m : np.ndarray
        Mean Pi1 values per bin.

    Returns
    -------
    dict
        Form string, fitted parameters {'A', 'alpha'}, and R^2.
    """

    def fn(x, A, alpha):
        return A * x ** alpha

    popt, _ = curve_fit(fn, Pi2_c, Pi1_m, p0=[1.0, 0.5], maxfev=20000)
    pred = fn(Pi2_c, *popt)
    return {
        "form": "Pi1 = A * Pi2^alpha",
        "params": {"A": float(popt[0]), "alpha": float(popt[1])},
        "r2": float(r_squared(Pi1_m, pred)),
    }


def fit_mond_interp(Pi2_c: np.ndarray, Pi1_m: np.ndarray):
    """Fit the MOND-inspired interpolation form: Pi1 = A * Pi2^(-1/4) * (1 + Pi2^(1/2))^(-1/2).

    Derived from the standard MOND interpolating function nu(y) = 1/sqrt(1 + 1/y)
    recast in Pi-space.

    Parameters
    ----------
    Pi2_c : np.ndarray
        Bin-centre Pi2 values.
    Pi1_m : np.ndarray
        Mean Pi1 values per bin.

    Returns
    -------
    dict
        Form string, fitted parameter {'A'}, and R^2.
    """

    def fn(x, A):
        return A * x ** (-0.25) * (1.0 + x ** 0.5) ** (-0.5)

    popt, _ = curve_fit(fn, Pi2_c, Pi1_m, p0=[1.0], maxfev=20000)
    pred = fn(Pi2_c, *popt)
    return {
        "form": "Pi1 = A * Pi2^(-1/4) * (1 + Pi2^(1/2))^(-1/2)",
        "params": {"A": float(popt[0])},
        "r2": float(r_squared(Pi1_m, pred)),
    }


def fit_generalized(Pi2_c: np.ndarray, Pi1_m: np.ndarray):
    """Fit a generalized 4-parameter form: Pi1 = A * Pi2^(-alpha) * (1 + Pi2^beta)^gamma.

    Nests the MOND interpolation function (beta=1/2, gamma=-1/2) and the simple
    power law (gamma=0) as special cases, letting the data select the best shape.

    Parameters
    ----------
    Pi2_c : np.ndarray
        Bin-centre Pi2 values.
    Pi1_m : np.ndarray
        Mean Pi1 values per bin.

    Returns
    -------
    dict
        Form string, fitted parameters {'A', 'alpha', 'beta', 'gamma'}, and R^2.
    """

    def fn(x, A, alpha, beta, gamma):
        return A * x ** (-alpha) * (1.0 + x ** beta) ** gamma

    popt, _ = curve_fit(
        fn,
        Pi2_c,
        Pi1_m,
        p0=[1.0, 0.25, 1.0, -0.5],
        bounds=([0.0, -2.0, 0.0, -3.0], [20.0, 2.0, 5.0, 3.0]),
        maxfev=50000,
    )
    pred = fn(Pi2_c, *popt)
    return {
        "form": "Pi1 = A * Pi2^(-alpha) * (1 + Pi2^beta)^gamma",
        "params": {
            "A": float(popt[0]),
            "alpha": float(popt[1]),
            "beta": float(popt[2]),
            "gamma": float(popt[3]),
        },
        "r2": float(r_squared(Pi1_m, pred)),
    }


def fit_log(Pi2_c: np.ndarray, Pi1_m: np.ndarray):
    """Fit a logarithmic form: Pi1 = A * log10(Pi2) + B.

    Parameters
    ----------
    Pi2_c : np.ndarray
        Bin-centre Pi2 values.
    Pi1_m : np.ndarray
        Mean Pi1 values per bin.

    Returns
    -------
    dict
        Form string, fitted parameters {'A', 'B'}, and R^2.
    """

    def fn(x, A, B):
        return A * np.log10(x) + B

    popt, _ = curve_fit(fn, Pi2_c, Pi1_m, p0=[0.5, 1.0], maxfev=20000)
    pred = fn(Pi2_c, *popt)
    return {
        "form": "Pi1 = A * log10(Pi2) + B",
        "params": {"A": float(popt[0]), "B": float(popt[1])},
        "r2": float(r_squared(Pi1_m, pred)),
    }


def fit_pysr(Pi2_c: np.ndarray, Pi1_m: np.ndarray):
    """Fit a PySR-discovered form: Pi1 = sqrt((log10(Pi2) + c1) * (c2 - 1/Pi2)).

    Discovered via symbolic regression; includes a numerical clamp to prevent
    negative arguments under the square root.

    Parameters
    ----------
    Pi2_c : np.ndarray
        Bin-centre Pi2 values.
    Pi1_m : np.ndarray
        Mean Pi1 values per bin.

    Returns
    -------
    dict
        Form string, fitted parameters {'c1', 'c2'}, and R^2.
    """

    def fn(x, c1, c2):
        inner = (np.log10(x) + c1) * (c2 - 1.0 / (x + 1e-30))
        return np.sqrt(np.maximum(inner, 0.0))

    popt, _ = curve_fit(fn, Pi2_c, Pi1_m, p0=[1.0, 1.0], maxfev=50000)
    pred = fn(Pi2_c, *popt)
    return {
        "form": "Pi1 = sqrt((log10(Pi2) + c1) * (c2 - 1/Pi2))",
        "params": {"c1": float(popt[0]), "c2": float(popt[1])},
        "r2": float(r_squared(Pi1_m, pred)),
    }


def main():
    """Orchestrate the full universal function fitting pipeline.

    Steps
    -----
    1. Load SPARC mass models and compute derived quantities.
    2. Compute dimensionless Pi groups: Pi1 = V_DM / V_b, Pi2 = g_bar / a0.
    3. Bin data by Pi2 to suppress individual-galaxy scatter.
    4. Fit five functional forms (power law, MOND, generalized, log, PySR).
    5. Select the best model by R^2 and save results to JSON.
    """
    data_path = PROJECT_ROOT / "data" / "sparc" / "MassModels_Lelli2016c.mrt"

    print("=" * 60)
    print("Universal Function Fitting for SPARC RAR")
    print("=" * 60)

    # 1. Load SPARC data
    print("\n[1/5] Loading SPARC data...")
    df = parse_mass_models(str(data_path))
    df_ml = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)

    # Keep only points with valid DM velocity (positive Vdm ensures well-defined Pi1)
    mask = df_ml["Vdm"].notna() & (df_ml["Vdm"] > 0)
    dm = df_ml[mask].copy()  # Restrict to galaxies with well-measured DM rotation curves
    print(f"  Data points with valid V_DM: {len(dm)}")

    # 2. Compute Pi groups
    print("\n[2/5] Computing dimensionless Pi groups...")
    Vdm = dm["Vdm"].values  # km/s
    Vb = dm["Vbar"].values  # km/s
    g_bar = dm["g_bar"].values  # m/s^2

    Pi1 = Vdm / (Vb + 1e-30)  # DM-to-baryon velocity ratio
    Pi2 = g_bar / A0  # Baryonic acceleration normalized to the MOND scale

    valid = (
        np.isfinite(Pi1)
        & np.isfinite(Pi2)
        & (Pi1 > 0)
        & (Pi2 > 0)
        & (Pi1 < 50)
    )
    Pi1 = Pi1[valid]
    Pi2 = Pi2[valid]  # Pi1 < 50 removes extreme outliers where V_DM >> V_baryon
    print(f"  Valid points: {len(Pi1)}")
    print(f"  Pi1 (V_DM/V_b): median={np.median(Pi1):.3f}, mean={np.mean(Pi1):.3f}")
    print(
        f"  Pi2 (g_bar/a0): median={np.median(Pi2):.3e}, "
        f"range=[{Pi2.min():.3e}, {Pi2.max():.3e}]"
    )

    # 3. Bin by Pi2 -- log-spaced bins suppress individual-galaxy scatter
    print("\n[3/5] Binning data by Pi2...")
    Pi2_c, Pi1_m, Pi1_s, counts = bin_by_pi2(Pi2, Pi1, n_bins=40)
    print(f"  Bins used: {len(Pi2_c)}")

    # 4. Fit functional forms -- each encodes a different DM-baryon coupling assumption
    print("\n[4/5] Fitting functional forms...")
    fit_fns = {
        "power_law": fit_power_law,
        "mond_interpolation": fit_mond_interp,
        "generalized": fit_generalized,
        "log": fit_log,
        "pysr_like": fit_pysr,
    }

    results = {}
    for name, fn in fit_fns.items():
        try:
            res = fn(Pi2_c, Pi1_m)
            results[name] = res
            print(f"  {name:22s}: R^2 = {res['r2']:.5f}  |  {res['form']}")
            if "params" in res:
                for k, v in res["params"].items():
                    print(f"    {k} = {v:.6g}")
        except Exception as e:
            print(f"  {name:22s}: FAILED ({e})")
            results[name] = {"form": "", "params": {}, "r2": None, "error": str(e)}

    # 5. Report and save
    print("\n[5/5] Summary & saving results...")
    print("-" * 60)
    print(f"{'Model':<22s} {'R^2':>10s}")
    print("-" * 60)
    for name, res in results.items():
        r2 = res.get("r2")
        r2_str = f"{r2:.5f}" if r2 is not None else "FAILED"
        print(f"  {name:<20s} {r2_str:>10s}")
    print("-" * 60)

    best_name = max(
        (k for k in results if results[k].get("r2") is not None),
        key=lambda k: results[k]["r2"],
    )
    print(f"\n  Best model: {best_name} (R^2 = {results[best_name]['r2']:.5f})")

    output = {
        "metadata": {
            "a0": A0,
            "n_raw_points": int(len(Pi1)),
            "n_bins": int(len(Pi2_c)),
            "ml_disk": 0.47,
            "ml_bulge": 1.04,
        },
        "binned_data": {
            "Pi2_bin_center": Pi2_c.tolist(),
            "Pi1_mean": Pi1_m.tolist(),
            "Pi1_std": Pi1_s.tolist(),
            "counts": counts.tolist(),
        },
        "fits": results,
        "best_model": best_name,
    }

    output_path = PROJECT_ROOT / "output" / "universal_function_fits.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\n  Saved to: {output_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
