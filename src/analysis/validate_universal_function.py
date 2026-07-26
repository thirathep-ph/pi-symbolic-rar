"""
Validate Universal Function: BIC/AIC, raw data fit, binning sensitivity
=====================================================================
Tests whether the power law Pi1 = A * Pi2^alpha is genuinely the best form
by comparing with alternatives via BIC/AIC, and checks stability.
"""

import json
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import pearsonr

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.load_sparc import parse_mass_models, compute_derived_quantities

A0 = 1.2e-10


def bic_aic(rss, n, k):
    """Compute BIC and AIC from residual sum of squares.

    Parameters
    ----------
    rss : float
        Residual sum of squares.
    n : int
        Number of data points.
    k : int
        Number of model parameters.

    Returns
    -------
    tuple
        (BIC, AIC) — both set to infinity if n <= k or rss <= 0.
    """
    if n <= k or rss <= 0:
        return np.inf, np.inf
    sigma2 = rss / n
    ll = -0.5 * n * (np.log(2 * np.pi * sigma2) + 1)
    bic = k * np.log(n) - 2 * ll
    aic = 2 * k - 2 * ll
    return bic, aic


def fit_model(x, y, func, p0, bounds=None):
    """Fit an arbitrary model function via curve_fit.

    Wraps scipy.optimize.curve_fit with generous convergence tolerances.

    Parameters
    ----------
    x : np.ndarray
        Independent variable.
    y : np.ndarray
        Dependent variable.
    func : callable
        Model function f(x, *params).
    p0 : list
        Initial parameter guesses.
    bounds : tuple or None
        (lower, upper) bounds on parameters.

    Returns
    -------
    tuple
        (popt, y_pred, rss, r2) or (None, None, inf, -inf) on failure.
    """
    try:
        popt, _ = curve_fit(func, x, y, p0=p0, bounds=bounds,
                            maxfev=50000, ftol=1e-14, xtol=1e-14)
        y_pred = func(x, *popt)
        rss = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r2 = 1 - rss / ss_tot if ss_tot > 0 else 0
        return popt, y_pred, rss, r2
    except Exception as e:
        return None, None, np.inf, -np.inf


def fit_power_log(x, y):
    """Fit Pi1 = A * x^alpha using log-space linear regression (OLS).

    Parameters
    ----------
    x : np.ndarray
        Pi2 values (independent variable).
    y : np.ndarray
        Pi1 values (dependent variable).

    Returns
    -------
    tuple
        (popt, y_pred, rss, r2) where popt = [A, alpha].
    """
    logx = np.log10(x)
    logy = np.log10(y)
    A_log = np.vstack([logx, np.ones_like(logx)]).T
    alpha, logA = np.linalg.lstsq(A_log, logy, rcond=None)[0]
    A = 10 ** logA
    y_pred = A * x ** alpha
    rss = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = 1 - rss / ss_tot if ss_tot > 0 else 0
    return np.array([A, alpha]), y_pred, rss, r2


def bin_data(Pi2, Pi1, n_bins=40):
    """Bin data into log-spaced bins in Pi2, with median Pi1 per bin.

    Parameters
    ----------
    Pi2 : np.ndarray
        Independent variable (Pi2).
    Pi1 : np.ndarray
        Dependent variable (Pi1).
    n_bins : int, optional
        Number of log-spaced bins (default 40).

    Returns
    -------
    tuple
        (centres, means, stds, counts) — geometric centres, median Pi1,
        standard deviation per bin, and bin counts.
    """
    lo = max(Pi2.min(), 1e-4)
    hi = Pi2.max()
    edges = np.logspace(np.log10(lo), np.log10(hi), n_bins + 1)
    centres, means, stds, counts = [], [], [], []
    for i in range(n_bins):
        m = (Pi2 >= edges[i]) & (Pi2 < edges[i + 1])
        if m.sum() < 3:
            continue
        centres.append(np.sqrt(edges[i] * edges[i + 1]))
        means.append(np.median(Pi1[m]))
        stds.append(np.std(Pi1[m]))
        counts.append(int(m.sum()))
    return np.array(centres), np.array(means), np.array(stds), np.array(counts)


def compute_pi_groups(df_ml):
    """Compute Pi1 = V_DM/V_b and Pi2 = g_bar/a0 from a DataFrame.

    Filters to positive, finite values with Pi1 < 50.

    Parameters
    ----------
    df_ml : pd.DataFrame
        DataFrame with columns Vdm, Vbar, g_bar.

    Returns
    -------
    tuple
        (Pi1, Pi2) arrays.
    """
    mask = df_ml["Vdm"].notna() & (df_ml["Vdm"] > 0)
    dm = df_ml[mask].copy()
    Pi1 = dm["Vdm"].values / (dm["Vbar"].values + 1e-30)
    Pi2 = dm["g_bar"].values / A0
    valid = np.isfinite(Pi1) & np.isfinite(Pi2) & (Pi1 > 0) & (Pi2 > 0) & (Pi1 < 50)
    return Pi1[valid], Pi2[valid]


def main():
    """Run the universal function validation suite.

    Pipeline
    --------
    1. BIC/AIC comparison of competing models on binned data (n_bins=40).
    2. Raw (unbinned) data fits for the same models.
    3. Binning sensitivity test (n_bins = 20, 40, 60).
    4. Residual analysis of the power-law fit.
    5. Save results to JSON.
    """
    data_path = PROJECT_ROOT / "data" / "sparc" / "MassModels_Lelli2016c.mrt"
    print("=" * 70)
    print("Universal Function Validation Suite")
    print("=" * 70)

    df = parse_mass_models(str(data_path))
    df_ml = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)
    Pi1, Pi2 = compute_pi_groups(df_ml)
    print(f"Data points: {len(Pi1)}")

    # === 1. BIC/AIC on binned data ===
    # Bin the data and compare five models using information criteria
    print("\n" + "=" * 70)
    print("1. BIC/AIC Comparison (Binned Data, n_bins=40)")
    print("=" * 70)

    Pi2_c, Pi1_m, Pi1_s, counts = bin_data(Pi2, Pi1, n_bins=40)
    n_bins = len(Pi2_c)
    print(f"  Bins used: {n_bins}")

    # Model definitions — five functional forms compared via BIC/AIC
    def power_func(x, A, alpha):
        """Simple power-law: Pi1 = A * Pi2^alpha."""
        return A * x ** alpha
    def generalized_func(x, A, alpha, beta, gamma):
        """Generalized form: Pi1 = A * Pi2^(-a) * (1 + Pi2^b)^g."""
        return A * x ** (-alpha) * (1 + x ** beta) ** gamma
    def mond_interp_func(x, A):
        """MOND interpolating function: Pi1 = A * Pi2^(-1/4) * (1+sqrt(Pi2))^(-1/2)."""
        return A * x ** (-0.25) * (1 + x ** 0.5) ** (-0.5)
    def mond_deep_func(x, A):
        """MOND deep-MOND limit: Pi1 = A * Pi2^(-1/4)."""
        return A * x ** (-0.25)
    def log_func(x, A, B):
        """Logarithmic form: Pi1 = A * log10(Pi2) + B."""
        return A * np.log10(x) + B

    models = {
        "power_law": {"func": power_func, "p0": [1.0, -0.3], "n_p": 2,
                      "label": "Pi1 = A * Pi2^alpha"},
        "generalized": {"func": generalized_func, "p0": [1.0, 0.3, 2.0, -0.04],
                        "n_p": 4, "label": "Pi1 = A * Pi2^(-a) * (1+Pi2^b)^g",
                        "bounds": ([0.0, -2.0, 0.0, -3.0], [20.0, 2.0, 5.0, 3.0])},
        "mond_interp": {"func": mond_interp_func, "p0": [1.0], "n_p": 1,
                        "label": "Pi1 = A * Pi2^(-1/4) * (1+sqrt(Pi2))^(-1/2)"},
        "mond_deep": {"func": mond_deep_func, "p0": [0.9], "n_p": 1,
                      "label": "Pi1 = A * Pi2^(-1/4)"},
        "log": {"func": log_func, "p0": [-1.0, 1.0], "n_p": 2,
                "label": "Pi1 = A * log10(Pi2) + B"},
    }

    n_valid = 0
    binned_results = {}
    for name, cfg in models.items():
        bounds = cfg.get("bounds")
        if name == "power_law":
            popt, y_pred, rss, r2 = fit_power_log(Pi2_c, Pi1_m)
            popt_p = popt
        else:
            popt_p, y_pred, rss, r2 = fit_model(Pi2_c, Pi1_m, cfg["func"],
                                                cfg["p0"], bounds)
        bic_val, aic_val = bic_aic(rss, n_bins, cfg["n_p"])
        binned_results[name] = {
            "label": cfg["label"], "n_params": cfg["n_p"],
            "params": popt_p.tolist() if popt_p is not None else None,
            "rss": float(rss), "r2": float(r2),
            "bic": float(bic_val), "aic": float(aic_val),
        }
        if popt_p is not None:
            n_valid += 1
        pstr = ", ".join(f"{p:.4f}" for p in popt_p) if popt_p is not None else "FAILED"
        print(f"  {name:20s}  R2={r2:.5f}  BIC={bic_val:.1f}  AIC={aic_val:.1f}")
        print(f"    {cfg['label']}")
        print(f"    params: {pstr}")

    valid_keys = [k for k in binned_results if binned_results[k]["params"] is not None]
    if valid_keys:
        best_bic = min(valid_keys, key=lambda k: binned_results[k]["bic"])
        best_aic = min(valid_keys, key=lambda k: binned_results[k]["aic"])
        print(f"  Best by BIC: {best_bic}  |  Best by AIC: {best_aic}")

    # === 2. Raw (unbinned) data fit ===
    # Fit all models directly to unbinned data to avoid binning biases
    print("\n" + "=" * 70)
    print("2. Raw Data Fit (No binning, all points)")
    print("=" * 70)

    x_raw, y_raw = Pi2, Pi1
    n_raw = len(x_raw)
    raw_results = {}
    for name, cfg in models.items():
        bounds = cfg.get("bounds")
        if name == "power_law":
            popt_p, y_pred, rss, r2 = fit_power_log(x_raw, y_raw)
        else:
            popt_p, y_pred, rss, r2 = fit_model(x_raw, y_raw, cfg["func"],
                                                cfg["p0"], bounds)
        bic_val, aic_val = bic_aic(rss, n_raw, cfg["n_p"])
        raw_results[name] = {
            "label": cfg["label"], "n_params": cfg["n_p"],
            "params": popt_p.tolist() if popt_p is not None else None,
            "rss": float(rss), "r2": float(r2),
            "bic": float(bic_val), "aic": float(aic_val),
        }
        pstr = ", ".join(f"{p:.4f}" for p in popt_p) if popt_p is not None else "FAILED"
        print(f"\n  {name:20s}  R2={r2:.5f}  BIC={bic_val:.1f}  AIC={aic_val:.1f}")
        print(f"    params: {pstr}")

    valid_raw = [k for k in raw_results if raw_results[k]["params"] is not None]
    if valid_raw:
        best_bic_raw = min(valid_raw, key=lambda k: raw_results[k]["bic"])
        print(f"  Best by BIC (raw): {best_bic_raw}")

    # === 3. Binning sensitivity ===
    print("\n" + "=" * 70)
    print("3. Binning Sensitivity (n_bins = 20, 40, 60)")
    print("=" * 70)

    binning_results = {}
    for n_bins in [20, 40, 60]:
        Pi2_c_b, Pi1_m_b, _, _ = bin_data(Pi2, Pi1, n_bins=n_bins)
        n = len(Pi2_c_b)
        popt_p, y_pred, rss, r2 = fit_power_log(Pi2_c_b, Pi1_m_b)
        binning_results[n_bins] = {
            "bins_used": n,
            "A": float(popt_p[0]) if popt_p is not None else None,
            "alpha": float(popt_p[1]) if popt_p is not None else None,
            "r2": float(r2),
        }
        A_val = popt_p[0] if popt_p is not None else -1
        alpha_val = popt_p[1] if popt_p is not None else -1
        print(f"  n_bins={n_bins:3d}  bins_used={n:3d}  A={A_val:.4f}  alpha={alpha_val:.4f}  R2={r2:.5f}")

    # === 4. Residual analysis ===
    # Check for trends in residuals against log(Pi2) and autocorrelation
    print("\n" + "=" * 70)
    print("4. Residual Analysis (Power law on binned data)")
    print("=" * 70)

    Pi2_c, Pi1_m, _, _ = bin_data(Pi2, Pi1, n_bins=40)
    popt_p, y_pred, _, _ = fit_power_log(Pi2_c, Pi1_m)
    residuals = (Pi1_m - y_pred) / Pi1_m
    residual_r, residual_p = pearsonr(np.log10(Pi2_c), residuals)
    print(f"  Mean residual: {np.mean(residuals):.4f}")
    print(f"  Std residual:  {np.std(residuals):.4f}")
    print(f"  Residual vs log(Pi2): r={residual_r:.4f}, p={residual_p:.4f}")
    print(f"  Autocorrelation: {np.corrcoef(residuals[:-1], residuals[1:])[0,1]:.4f}")

    # === 5. Save results ===
    output = {
        "metadata": {"n_data_points": int(n_raw), "a0": A0,
                     "ml_disk": 0.47, "ml_bul": 1.04},
        "binned_40": {"n_bins": int(len(Pi2_c)), "fits": binned_results,
                      "best_bic": best_bic, "best_aic": best_aic},
        "raw_fit": {"n_points": int(n_raw), "fits": raw_results,
                    "best_bic": best_bic_raw},
        "binning_sensitivity": binning_results,
        "residuals": {"mean": float(np.mean(residuals)),
                      "std": float(np.std(residuals)),
                      "pearson_r": float(residual_r),
                      "pearson_p": float(residual_p),
                      "autocorr": float(np.corrcoef(residuals[:-1], residuals[1:])[0, 1])},
    }

    # Save compiled results to JSON
    output_path = PROJECT_ROOT / "output" / "validate_universal_function.json"
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\n  Saved to: {output_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
