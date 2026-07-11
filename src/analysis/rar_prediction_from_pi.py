"""
RAR Prediction from Buckingham Pi Universal Function

Tests: given Pi1 = A * Pi2^alpha, does this reproduce the observed RAR?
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
A_POWER = 0.746
ALPHA = -0.298


def main():
    data_path = PROJECT_ROOT / "data" / "sparc" / "MassModels_Lelli2016c.mrt"

    print("=" * 70)
    print("RAR Prediction from Buckingham Pi Universal Function")
    print("=" * 70)

    df = parse_mass_models(str(data_path))
    df_ml = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)

    # All points (no Vdm filter needed for RAR)
    g_bar = df_ml["g_bar"].values
    g_obs_true = df_ml["g_obs"].values

    # Buckingham Pi -> RAR prediction
    Pi2 = g_bar / A0

    # g_DM = Pi1^2 * g_bar = (A * Pi2^alpha)^2 * g_bar
    #     = A^2 * (g_bar/a0)^(2*alpha) * g_bar
    #     = A^2 * a0^(-2*alpha) * g_bar^(1+2*alpha)
    #
    # With alpha = -0.298: 1+2*alpha = 0.404

    g_dm_pred = A_POWER**2 * A0**(-2*ALPHA) * g_bar**(1 + 2*ALPHA)
    g_obs_pred = g_bar + g_dm_pred

    # Sanity checks
    print(f"\nData statistics:")
    print(f"  g_bar: [{g_bar.min():.3e}, {g_bar.max():.3e}]")
    print(f"  g_obs_true: [{g_obs_true.min():.3e}, {g_obs_true.max():.3e}]")
    print(f"  g_obs_pred: [{g_obs_pred.min():.3e}, {g_obs_pred.max():.3e}]")
    print(f"  n_valid: {np.sum(np.isfinite(g_obs_pred))}/{len(g_obs_pred)}")

    # Debug: compare a few representative points by binning
    n_bins = 20
    lo = max(g_bar.min(), 1e-13)
    edges = np.logspace(np.log10(lo), np.log10(g_bar.max()), n_bins + 1)

    print(f"\nBinned comparison (20 bins):")
    print(f"{'g_bar range':<20s} {'N':>5s} {'true g_obs':>12s} {'pred g_obs':>12s} {'ratio':>8s}")

    totals = {"ss_res": 0.0, "ss_tot": 0.0}
    for i in range(n_bins):
        m = (g_bar >= edges[i]) & (g_bar < edges[i + 1])
        if m.sum() < 3:
            continue
        gb_mid = np.sqrt(edges[i] * edges[i + 1])
        true_m = np.median(g_obs_true[m])
        pred_m = np.median(g_obs_pred[m])
        gb_str = f"{edges[i]:.2e}-{edges[i+1]:.2e}"
        print(f"{gb_str:<20s} {m.sum():>5d} {true_m:>12.4e} {pred_m:>12.4e} {true_m/pred_m:>8.3f}")

        log_true = np.log10(g_obs_true[m])
        log_pred = np.log10(g_obs_pred[m])
        totals["ss_res"] += np.sum((log_true - log_pred) ** 2)
        totals["ss_tot"] += np.sum((log_true - np.mean(log_true)) ** 2)

    r2 = 1 - totals["ss_res"] / totals["ss_tot"] if totals["ss_tot"] > 0 else 0

    # Also compute the RAR power law fit for comparison
    x = np.log10(g_bar)
    y = np.log10(g_obs_true)
    A_fit = np.vstack([x, np.ones_like(x)]).T
    coeffs = np.linalg.lstsq(A_fit, y, rcond=None)[0]
    rar_slope, rar_intercept = coeffs[0], coeffs[1]
    rar_pred = 10 ** (rar_slope * x + rar_intercept)
    ss_res_rar = np.sum((y - np.log10(rar_pred)) ** 2)
    ss_tot_rar = np.sum((y - np.mean(y)) ** 2)
    r2_rar = 1 - ss_res_rar / ss_tot_rar if ss_tot_rar > 0 else 0

    print(f"\nRAR direct fit: g_obs ~ g_bar^{rar_slope:.4f}  R2={r2_rar:.4f}")
    print(f"Buckingham Pi R2 (log, binned): {r2:.4f}")

    # Save
    results = {
        "metadata": {
            "description": "RAR prediction from Buckingham Pi",
            "universal_function": f"Pi1 = {A_POWER} * Pi2^{ALPHA}",
        },
        "rar_direct": {"slope": float(rar_slope), "intercept": float(rar_intercept), "r2": float(r2_rar)},
        "buckingham_prediction": {"r2_binned": float(r2)},
    }

    output_path = PROJECT_ROOT / "output" / "rar_prediction_results.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nSaved: {output_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
