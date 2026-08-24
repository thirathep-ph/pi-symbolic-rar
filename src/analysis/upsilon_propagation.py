"""
Monte-Carlo propagation of per-galaxy mass-to-light uncertainty
================================================================
The paper fixes Upsilon_disk = 0.47 and Upsilon_bul = 1.04 (posterior means
from bayesian_ml.py are 0.635 / 1.129 for the 124 galaxies that converged).
The two-stage NUTS posteriors in output/bayesian_ml_results.json carry
per-galaxy uncertainty.  Here we propagate that uncertainty into the binned
power-law slope alpha of the universal function by Monte Carlo:

  for each draw k:
    sample (Upsilon_d, Upsilon_b) per galaxy from its lognormal posterior
    recompute Vbar, g_bar, Pi1, Pi2 on the paper's fixed 3020-point set
    drop points where Pi1^2 <= 0 in that draw
    refit the binned power law (same 40-bin pipeline as the paper)

The resulting spread of alpha is the contribution of Upsilon uncertainty
to the slope.  Baselines for comparison:
  - binned fit at fixed (0.47, 1.04):           alpha = -0.2989
  - per-point bootstrap:                        alpha = -0.298 +/- 0.006
  - galaxy block bootstrap CI:                  [-0.318, -0.259]
  - single refit at global two-stage means:     (0.635, 1.129) cross-check
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.load_sparc import parse_mass_models, compute_derived_quantities  # noqa: E402

A0 = 1.2e-10
ML_DISK = 0.47
ML_BUL = 1.04
KPC_M = 3.08567758128e19
N_DRAWS = 500
if "--quick" in sys.argv or os.environ.get("REPRO_QUICK") == "1":
    N_DRAWS = 50
SEED = 42


def lognormal_params(m, s):
    """Mean/std of a lognormal from posterior mean and std of the variable."""
    sigma_l = np.sqrt(np.log(1.0 + (s / m) ** 2))
    mu_l = np.log(m) - 0.5 * sigma_l ** 2
    return mu_l, sigma_l


def binned_alpha(Pi1, Pi2, n_bins=40):
    """Paper pipeline: 40 log bins, bin median, power law in linear space."""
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


def main():
    data_path = PROJECT_ROOT / "data" / "sparc" / "MassModels_Lelli2016c.mrt"
    df0 = parse_mass_models(str(data_path))
    df_base = compute_derived_quantities(df0, ML_DISK, ML_BUL)

    Vdm = df_base["Vdm"].values
    Vb = df_base["Vbar"].values
    g_bar0 = df_base["g_bar"].values
    Pi1_0 = Vdm / (Vb + 1e-30)
    Pi2_0 = g_bar0 / A0
    valid = np.isfinite(Pi1_0) & np.isfinite(Pi2_0) & (Pi1_0 > 0) & (Pi2_0 > 0) & (Pi1_0 < 50)
    sel = df_base[valid].copy()
    print(f"Fixed point set: {len(sel)} points from {sel['ID'].nunique()} galaxies")

    with open(PROJECT_ROOT / "output" / "bayesian_ml_results.json") as f:
        bl = json.load(f)
    gals = bl["galaxies"]
    print(f"Per-galaxy posteriors available: {len(gals)} galaxies")

    upsd = np.full(len(sel), ML_DISK)
    upsb = np.full(len(sel), ML_BUL)
    par = {}
    for gid, info in gals.items():
        md, sd = info["ml_disk"]["mean"], info["ml_disk"]["std"]
        mb, sb = info["ml_bul"]["mean"], info["ml_bul"]["std"]
        par[gid] = (
            lognormal_params(md, sd),
            lognormal_params(mb, sb),
        )

    rng = np.random.default_rng(SEED)
    gids = sel["ID"].values
    gbar_grid = (sel["Vgas"].values ** 2)
    vd2 = sel["Vdisk"].values ** 2
    vb2 = sel["Vbul"].values ** 2
    g_obs = (sel["Vobs"].values * 1000.0) ** 2 / (sel["R"].values * KPC_M)

    alphas = np.zeros(N_DRAWS)
    amps = np.zeros(N_DRAWS)
    r2s = np.zeros(N_DRAWS)
    ns = np.zeros(N_DRAWS)

    for k in range(N_DRAWS):
        ud = np.empty(len(sel))
        ub = np.empty(len(sel))
        for i, gid in enumerate(gids):
            if gid in par:
                (mu_d, s_d), (mu_b, s_b) = par[gid]
                ud[i] = np.exp(rng.normal(mu_d, s_d))
                ub[i] = np.exp(rng.normal(mu_b, s_b))
            else:
                ud[i] = ML_DISK
                ub[i] = ML_BUL
        Vbar = np.sqrt(gbar_grid + ud * vd2 + ub * vb2)
        g_bar = (Vbar * 1000.0) ** 2 / (sel["R"].values * KPC_M)
        pi1_sq = g_obs / g_bar - 1.0
        m = np.isfinite(pi1_sq) & (pi1_sq > 1e-10) & (g_bar > 0)
        Pi1 = np.sqrt(pi1_sq[m])
        Pi2 = g_bar[m] / A0
        m2 = Pi1 < 50.0
        Pi1 = Pi1[m2]
        Pi2 = Pi2[m2]
        ns[k] = Pi1.size
        A, alpha, r2 = binned_alpha(Pi1, Pi2, 40)
        amps[k] = A
        alphas[k] = alpha
        r2s[k] = r2

    lo, hi = np.percentile(alphas, [2.5, 97.5])
    print(f"MC propagation: alpha mean={alphas.mean():.4f} std={alphas.std():.4f}")
    print(f"  CI95 = [{lo:.4f}, {hi:.4f}]  (baseline -0.2989, block CI [-0.318, -0.259])")
    print(f"  A mean={amps.mean():.4f} std={amps.std():.4f}")
    print(f"  R2 mean={r2s.mean():.4f}")
    print(f"  points retained: mean={ns.mean():.0f} min={ns.min():.0f}")

    ud_g = np.full(len(sel), ML_DISK)
    ub_g = np.full(len(sel), ML_BUL)
    for i, gid in enumerate(gids):
        if gid in gals:
            ud_g[i] = bl["summary"]["ml_disk_global"]["mean"]
            ub_g[i] = bl["summary"]["ml_bul_global"]["mean"]
    Vbar = np.sqrt(gbar_grid + ud_g * vd2 + ub_g * vb2)
    g_bar = (Vbar * 1000.0) ** 2 / (sel["R"].values * KPC_M)
    pi1_sq = g_obs / g_bar - 1.0
    m = np.isfinite(pi1_sq) & (pi1_sq > 1e-10) & (g_bar > 0)
    A, alpha, r2 = binned_alpha(np.sqrt(pi1_sq[m]), g_bar[m] / A0, 40)
    print(f"Two-stage-mean refit: alpha={alpha:.4f} A={A:.4f} R2={r2:.4f}")

    out = {
        "method": "MC propagation of per-galaxy Upsilon posteriors "
                  "(bayesian_ml_results.json), fixed 3020-point set",
        "n_draws": N_DRAWS,
        "alpha_mean": float(alphas.mean()),
        "alpha_std": float(alphas.std()),
        "alpha_ci95": [float(lo), float(hi)],
        "A_mean": float(amps.mean()),
        "A_std": float(amps.std()),
        "r2_mean": float(r2s.mean()),
        "n_retained_mean": float(ns.mean()),
        "two_stage_mean_refit": {"alpha": float(alpha), "A": float(A), "r2": float(r2)},
        "baselines": {
            "binned_fixed": -0.2989,
            "per_point_bootstrap": "-0.298 +/- 0.006",
            "block_bootstrap_ci95": [-0.318, -0.259],
        },
    }
    out_path = PROJECT_ROOT / "output" / "upsilon_propagation.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
