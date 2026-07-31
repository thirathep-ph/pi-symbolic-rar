"""
Robustness checks for the SPARC universal function
==================================================
Two tests requested during the critical review:

A. Cut robustness: the paper discards points with V_obs < V_bar (371 of 3391
   points, 11%). This is a selection on the dependent variable. Refit the
   binned power law with progressively stricter cuts (V_obs > c * V_bar) and
   report how alpha responds.

B. Galaxy block bootstrap: points within one galaxy are correlated (shared
   distance, shared Upsilon, shared inclination), so per-point bootstrap may
   understate the uncertainty. Resample galaxies with replacement and refit;
   gives the uncertainty that respects galaxy-level correlation.
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

warnings_ignored = None  # noqa: F841

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.load_sparc import parse_mass_models, compute_derived_quantities  # noqa: E402

A0 = 1.2e-10
ML_DISK = 0.47
ML_BUL = 1.04


def compute_pi(df_ml):
    Vdm = df_ml["Vdm"].values
    Vb = df_ml["Vbar"].values
    g_bar = df_ml["g_bar"].values
    Pi1 = Vdm / (Vb + 1e-30)
    Pi2 = g_bar / A0
    valid = (
        np.isfinite(Pi1) & np.isfinite(Pi2) & (Pi1 > 0) & (Pi2 > 0) & (Pi1 < 50)
    )
    return Pi1[valid], Pi2[valid]


def binned_alpha(Pi1, Pi2, n_bins=40):
    lo = max(Pi2.min(), 1e-4)
    hi = Pi2.max()
    edges = np.logspace(np.log10(lo), np.log10(hi), n_bins + 1)
    cx, mx = [], []
    for i in range(n_bins):
        m = (Pi2 >= edges[i]) & (Pi2 < edges[i + 1])
        if m.sum() < 3:
            continue
        cx.append(np.sqrt(edges[i] * edges[i + 1]))
        mx.append(np.median(Pi1[m]))
    cx = np.array(cx)
    mx = np.array(mx)
    if len(cx) < 3:
        return np.nan, np.nan, np.nan

    def fn(x, A, alpha):
        return A * x ** alpha

    popt, _ = curve_fit(fn, cx, mx, p0=[1.0, 0.5], maxfev=20000)
    pred = fn(cx, *popt)
    ss_res = np.sum((np.log10(mx) - np.log10(pred)) ** 2)
    ss_tot = np.sum((np.log10(mx) - np.log10(mx).mean()) ** 2)
    return popt[0], popt[1], 1.0 - ss_res / ss_tot
    pred = A * cx ** alpha
    ss_res = np.sum((np.log10(mx) - np.log10(pred)) ** 2)
    ss_tot = np.sum((np.log10(mx) - np.log10(mx).mean()) ** 2)
    return A, alpha, 1.0 - ss_res / ss_tot


def main():
    data_path = PROJECT_ROOT / "data" / "sparc" / "MassModels_Lelli2016c.mrt"
    df = parse_mass_models(str(data_path))
    df_ml = compute_derived_quantities(df, ml_disk=ML_DISK, ml_bul=ML_BUL)

    print("=" * 62)
    print("A. Cut robustness: V_obs > c * V_bar")
    print("=" * 62)
    print(f"{'cut':<18s}{'n_points':>10s}{'n_gal':>8s}{'alpha':>10s}{'A':>10s}{'R2':>8s}")
    cut_results = {}
    for c in [1.0, 1.05, 1.1, 1.2, 1.5]:
        sub = df_ml[df_ml["Vobs"] > c * df_ml["Vbar"]].copy()
        Pi1, Pi2 = compute_pi(sub)
        A, alpha, r2 = binned_alpha(Pi1, Pi2)
        n_gal = sub["ID"].nunique()
        cut_results[str(c)] = {
            "n_points": int(len(Pi1)),
            "n_gal": int(n_gal),
            "alpha": round(float(alpha), 4),
            "A": round(float(A), 4),
            "r2": round(float(r2), 4),
        }
        print(f"{'Vobs > ' + str(c) + ' Vbar':<18s}{len(Pi1):>10d}{n_gal:>8d}"
              f"{alpha:>10.4f}{A:>10.4f}{r2:>8.4f}")

    print()
    print("=" * 62)
    print("B. Galaxy block bootstrap (1000 resamples)")
    print("=" * 62)
    Pi1_all, Pi2_all = compute_pi(df_ml)
    # recompute point IDs aligned to the Pi1/Pi2 filter
    Vdm = df_ml["Vdm"].values
    Vb = df_ml["Vbar"].values
    g_bar = df_ml["g_bar"].values
    p1 = Vdm / (Vb + 1e-30)
    p2 = g_bar / A0
    valid = np.isfinite(p1) & np.isfinite(p2) & (p1 > 0) & (p2 > 0) & (p1 < 50)
    point_ids = df_ml["ID"].values[valid]
    p1 = p1[valid]
    p2 = p2[valid]

    galaxies = np.unique(point_ids)
    rng = np.random.default_rng(42)
    alphas = []
    n_boot = 1000
    for _ in range(n_boot):
        g = rng.choice(galaxies, size=len(galaxies), replace=True)
        m = np.isin(point_ids, g)
        A, alpha, _ = binned_alpha(p1[m], p2[m])
        if np.isfinite(alpha):
            alphas.append(alpha)
    alphas = np.array(alphas)
    print(f"  n_galaxies = {len(galaxies)}, baseline n_points = {len(Pi1_all)}")
    print(f"  alpha: mean = {alphas.mean():.4f}, std = {alphas.std():.4f}")
    lo, hi = np.percentile(alphas, [2.5, 97.5])
    print(f"  95% CI = [{lo:.4f}, {hi:.4f}]")
    print(f"  per-point bootstrap paper value: -0.298 +/- 0.006")

    output = {
        "cut_robustness": cut_results,
        "galaxy_block_bootstrap": {
            "n_resamples": n_boot,
            "n_galaxies": int(len(galaxies)),
            "alpha_mean": float(alphas.mean()),
            "alpha_std": float(alphas.std()),
            "ci95": [float(lo), float(hi)],
        },
    }
    out_path = PROJECT_ROOT / "output" / "robustness_checks.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved to: {out_path}")


if __name__ == "__main__":
    main()
