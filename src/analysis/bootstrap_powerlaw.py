"""
Bootstrap Confidence Intervals: Power Law Universal Function
Pi1 = A * Pi2^alpha
Method: Log-space linear fit on unbinned data (no binning)
"""
import json, sys, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from src.data.load_sparc import parse_mass_models, compute_derived_quantities

A0 = 1.2e-10
N_BOOT = 5000

def run():
    """Run bootstrap resampling for the power-law universal function Pi1 = A * Pi2^alpha.

    Fits in log-space via polyfit on unbinned SPARC data, then resamples with
    replacement N_BOOT times to estimate 95% confidence intervals for the amplitude
    A, the slope alpha, and the derived RAR slope gamma = 1 + 2*alpha. Also computes
    a binned R^2 using the full-data parameters. Saves results to JSON.
    """
    data_path = PROJECT_ROOT / "data" / "sparc" / "MassModels_Lelli2016c.mrt"
    df = parse_mass_models(str(data_path))
    df_ml = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)

    mask = df_ml["Vdm"].notna() & (df_ml["Vdm"] > 0)
    dm = df_ml[mask].copy()

    Pi1 = dm["Vdm"].values / (dm["Vbar"].values + 1e-30)
    Pi2 = dm["g_bar"].values / A0
    valid = np.isfinite(Pi1) & (Pi1 > 0) & np.isfinite(Pi2) & (Pi2 > 0) & (Pi1 < 50)
    Pi1, Pi2 = Pi1[valid], Pi2[valid]

    # Full data fit on unbinned data to establish baseline parameters
    logx, logy = np.log10(Pi2), np.log10(Pi1)
    coeffs = np.polyfit(logx, logy, 1)
    alpha0, logA0 = coeffs[0], coeffs[1]
    A0_val = 10**logA0
    print(f"Full data: A={A0_val:.4f}, alpha={alpha0:.4f}, gamma={1+2*alpha0:.4f}")

    # Bootstrap resampling with replacement to estimate parameter uncertainties
    n = len(Pi1)
    As, alphas = [], []  # Collect bootstrap parameter estimates
    for _ in range(N_BOOT):
        idx = np.random.randint(0, n, n)  # Resample with replacement
        logx_b = np.log10(Pi2[idx] + 1e-30)
        logy_b = np.log10(Pi1[idx] + 1e-30)
        c = np.polyfit(logx_b, logy_b, 1)
        As.append(10**c[1]); alphas.append(c[0])

    As, alphas = np.array(As), np.array(alphas)
    gamma = 1 + 2 * alphas  # Derived RAR slope: g_obs ~ g_bar^gamma in low-acceleration regime

    p = lambda x: (np.percentile(x, 2.5), np.percentile(x, 97.5))

    print(f"\n{'-'*60}")
    print(f"{'Parameter':<10s} {'Mean':>8s} {'Std':>8s} {'CI_low':>8s} {'CI_high':>8s}")
    print(f"{'-'*60}")
    print(f"{'A':<10s} {As.mean():>8.4f} {As.std():>8.4f} {p(As)[0]:>8.4f} {p(As)[1]:>8.4f}")
    print(f"{'alpha':<10s} {alphas.mean():>8.4f} {alphas.std():>8.4f} {p(alphas)[0]:>8.4f} {p(alphas)[1]:>8.4f}")
    print(f"{'gamma':<10s} {gamma.mean():>8.4f} {gamma.std():>8.4f} {p(gamma)[0]:>8.4f} {p(gamma)[1]:>8.4f}")

    # Binned R2 with full-data parameters -- evaluates fit quality on log-spaced bins
    lo, hi = max(Pi2.min(), 1e-4), Pi2.max()
    edges = np.logspace(np.log10(lo), np.log10(hi), 41)
    centres, means = [], []
    for j in range(40):
        m = (Pi2 >= edges[j]) & (Pi2 < edges[j+1])
        if m.sum() >= 3:
            centres.append(np.sqrt(edges[j] * edges[j+1]))
            means.append(np.median(Pi1[m]))
    centres, means = np.array(centres), np.array(means)
    pred = A0_val * centres**alpha0  # Predict using full-sample best-fit parameters
    r2_binned = 1 - np.sum((means-pred)**2) / np.sum((means-np.mean(means))**2)
    print(f"\nBinned R2: {r2_binned:.4f}")

    result = {
        "method": "Log-space linear fit on unbinned data",
        "n_bootstrap": N_BOOT,
        "n_successful": len(As),
        "full_data": {"A": float(A0_val), "alpha": float(alpha0), "gamma": float(1+2*alpha0),
                      "binned_R2": float(r2_binned)},
        "A": {"mean": float(As.mean()), "std": float(As.std()),
              "ci_lower": float(p(As)[0]), "ci_upper": float(p(As)[1])},
        "alpha": {"mean": float(alphas.mean()), "std": float(alphas.std()),
                  "ci_lower": float(p(alphas)[0]), "ci_upper": float(p(alphas)[1])},
        "gamma": {"mean": float(gamma.mean()), "std": float(gamma.std()),
                  "ci_lower": float(p(gamma)[0]), "ci_upper": float(p(gamma)[1])},
    }

    out_path = PROJECT_ROOT / "output" / "bootstrap_powerlaw_results.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved: {out_path}")

if __name__ == "__main__":
    run()
