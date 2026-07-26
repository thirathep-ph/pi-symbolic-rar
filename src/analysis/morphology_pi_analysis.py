"""
Morphology and Residual Analysis of the Pi1-Pi2 Relation
=========================================================
1. Fit global power law Pi1 = A * Pi2^alpha
2. Compute per-galaxy Pi1 residuals from the global fit
3. Correlate residuals with T-type, Vflat, Q, gas fraction
4. Fit morphology-stratified (early/intermediate/late) power laws
5. Compare slopes and test universality

This script does NOT claim discovery of the stratification.
It simply checks whether the relation is consistent across Hubble types.
"""

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.load_sparc import load_sparc_with_metadata

OUTPUT_DIR = PROJECT_ROOT / "output"
A0 = 1.2e-10


def power_law(x, A, alpha):
    """Power-law function Pi1 = A * Pi2^alpha."""
    return A * x**alpha


def fit_power_law(x, y):
    """Fit power-law Pi1 = A * Pi2^alpha via log-space linear regression with bootstrap.

    Performs OLS in log-log space and estimates parameter uncertainties
    through bootstrap resampling (n=1000).

    Parameters
    ----------
    x : np.ndarray
        Pi2 values (independent variable).
    y : np.ndarray
        Pi1 values (dependent variable).

    Returns
    -------
    dict
        Fitted amplitude A, exponent alpha, R-squared, bootstrap standard
        errors on A and alpha, 95% confidence interval on alpha, and sample size.
    """
    logx = np.log10(x)
    logy = np.log10(y)
    A_fit = np.vstack([logx, np.ones_like(logx)]).T
    coeffs, residuals, _, _ = np.linalg.lstsq(A_fit, logy, rcond=None)
    alpha, logA = coeffs[0], coeffs[1]
    A = 10**logA
    # Predicted values in linear space for R² calculation
    pred = 10 ** (alpha * logx + logA)
    ss_res = np.sum((logy - np.log10(pred)) ** 2)
    ss_tot = np.sum((logy - np.mean(logy)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0

    # Bootstrap uncertainty
    # Resample data with replacement to estimate error on fitted parameters
    n_boot = 1000
    alphas = []
    As = []
    rng = np.random.default_rng(42)
    for _ in range(n_boot):
        idx = rng.integers(0, len(x), len(x))
        bx, by = x[idx], y[idx]
        try:
            lx = np.log10(bx)
            ly = np.log10(by)
            bc = np.linalg.lstsq(np.vstack([lx, np.ones_like(lx)]).T, ly, rcond=None)[0]
            alphas.append(bc[0])
            As.append(10**bc[1])
        except Exception:
            continue

    return {
        "A": float(A),
        "alpha": float(alpha),
        "r2": float(r2),
        "A_stderr": float(np.std(As)),
        "alpha_stderr": float(np.std(alphas)),
        "alpha_ci95": [float(np.percentile(alphas, 2.5)), float(np.percentile(alphas, 97.5))],
        "n": len(x),
    }


def main():
    """Orchestrate morphology-stratified analysis of the Pi1-Pi2 relation.

    Pipeline
    --------
    1. Load SPARC data with Hubble-type metadata.
    2. Fit global power-law Pi1 = A * Pi2^alpha.
    3. Compute per-galaxy residuals from the global fit.
    4. Correlate residuals with galaxy properties (T-type, Vflat, Q, ...).
    5. Fit power-laws stratified by morphology (early/intermediate/late).
    6. Statistically compare slopes across morphological classes.
    7. Check robustness against quality flag cuts.
    8. Explore continuous T-type gradient in per-galaxy alpha.
    9. Save results to JSON.
    """
    print("=" * 70)
    print("Morphology and Residual Analysis of Pi1-Pi2 Relation")
    print("=" * 70)

    # 1. Load data
    print("\n[1] Loading SPARC data with metadata...")
    df = load_sparc_with_metadata(
        str(PROJECT_ROOT / "data" / "sparc" / "MassModels_Lelli2016c.mrt"),
        str(PROJECT_ROOT / "data" / "sparc" / "SPARC_Lelli2016c.mrt"),
    )
    # Filter valid Pi1, Pi2
    valid = (df["Pi1"] > 0) & (df["Pi2"] > 0) & np.isfinite(df["Pi1"]) & np.isfinite(df["Pi2"])
    df = df[valid].copy()
    print(f"  {len(df)} points, {df['ID'].nunique()} galaxies")

    # 2. Global fit
    print("\n[2] Fitting global power law Pi1 = A * Pi2^alpha...")
    global_fit = fit_power_law(df["Pi2"].values, df["Pi1"].values)
    print(f"  A = {global_fit['A']:.4f} +/- {global_fit['A_stderr']:.4f}")
    print(f"  alpha = {global_fit['alpha']:.4f} +/- {global_fit['alpha_stderr']:.4f}")
    print(f"  R2 = {global_fit['r2']:.4f}")
    A_global = global_fit["A"]
    alpha_global = global_fit["alpha"]

    # 3. Per-point residual from global fit
    # residual = ln(Pi1) - ln(A * Pi2^alpha) = ln(Pi1) - ln(A) - alpha * ln(Pi2)
    print("\n[3] Computing per-galaxy residuals...")
    df["residual"] = np.log(df["Pi1"]) - np.log(A_global) - alpha_global * np.log(df["Pi2"])
    df["residual_signed"] = df["residual"]  # same, ln scale

    # Per-galaxy summary
    gal_summary = df.groupby("ID").agg(
        residual_mean=("residual", "mean"),
        residual_std=("residual", "std"),
        residual_count=("residual", "count"),
        Pi1_mean=("Pi1", "median"),
        Pi2_mean=("Pi2", "median"),
        g_bar_mean=("g_bar", "median"),
        T=("T", "first"),
        morph_class=("class", "first"),
        Q=("Q", "first"),
        Vflat=("Vflat", "first"),
        MHI=("MHI", "first"),
        L36=("L36", "first"),
    ).reset_index()

    # Compute gas fraction from ring-level data
    # f_gas = Vgas / (Vgas + Vdisk + Vbul) — the fraction of baryonic
    # rotation support contributed by gas (HI + He).
    gas_by_gal = df.groupby("ID").agg(
        Vgas_mean=("Vgas", "mean"),
        Vdisk_mean=("Vdisk", "mean"),
        Vbul_mean=("Vbul", "mean"),
    ).reset_index()
    gas_by_gal["f_gas"] = gas_by_gal["Vgas_mean"] / (
        gas_by_gal["Vgas_mean"] + gas_by_gal["Vdisk_mean"] + gas_by_gal["Vbul_mean"] + 1e-10
    )
    gal_summary = gal_summary.merge(gas_by_gal[["ID", "f_gas"]], on="ID")

    # DM fraction per galaxy (median of ring-level f_dm)
    dmfrac_gal = df.groupby("ID").agg(f_dm=("f_dm", "median")).reset_index()
    gal_summary = gal_summary.merge(dmfrac_gal, on="ID")

    # Compute Sigma_bar (baryonic surface density) per galaxy
    # Sigma_bar = M/L_disk * SB_disk + M/L_bul * SB_bul  [M_sun/pc^2]
    # Uses the same global M/L values as load_sparc_with_metadata (0.47, 1.04)
    print("\n[3b] Computing baryonic surface density Sigma_bar...")
    ML_DISK, ML_BUL = 0.47, 1.04
    df["Sigma_bar"] = ML_DISK * df["SBdisk"] + ML_BUL * df["SBbul"]
    Sigma_bar_gal = df.groupby("ID")["Sigma_bar"].median().reset_index()
    Sigma_bar_gal.rename(columns={"Sigma_bar": "Sigma_bar_med"}, inplace=True)
    gal_summary = gal_summary.merge(Sigma_bar_gal, on="ID")
    # Also compute mean Sigma_bar weighted by ring area or just median

    # 4. Residual correlations
    print("\n[4] Residual correlations with galaxy properties...")
    correlations = {}
    for prop, label in [("T", "Hubble type T"), ("Vflat", "Vflat (km/s)"),
                         ("Q", "Quality flag Q"), ("f_gas", "Gas fraction"),
                         ("L36", "Luminosity L[3.6]"), ("MHI", "HI mass"),
                         ("Sigma_bar_med", "Sigma_bar (M_sun/pc^2)"),
                         ("f_dm", "DM fraction f_dm")]:
        g = gal_summary.dropna(subset=["residual_mean", prop])
        r_pearson, p_pearson = stats.pearsonr(g["residual_mean"], g[prop])
        r_spearman, p_spearman = stats.spearmanr(g["residual_mean"], g[prop])
        correlations[prop] = {
            "label": label,
            "pearson_r": float(r_pearson),
            "pearson_p": float(p_pearson),
            "spearman_r": float(r_spearman),
            "spearman_p": float(p_spearman),
            "n": len(g),
        }
        sig = "significant" if p_pearson < 0.05 else "not significant"
        print(f"  {label:25s}: r={r_pearson:+.4f} (p={p_pearson:.4f}, {sig})")

    # 5. Morphology-stratified fits
    print("\n[5] Morphology-stratified power law fits...")
    strat_results = {}
    for cls_name, cls_label in [("early", "Early-type (T<=2)"),
                                  ("intermediate", "Intermediate (T=3-6)"),
                                  ("late", "Late-type (T>=7)")]:
        subset = df[df["class"] == cls_name]
        if len(subset) < 50:
            print(f"  {cls_label}: insufficient data ({len(subset)} points)")
            continue
        fit = fit_power_law(subset["Pi2"].values, subset["Pi1"].values)
        strat_results[cls_name] = fit
        strat_results[cls_name]["label"] = cls_label
        strat_results[cls_name]["n_gal"] = subset["ID"].nunique()
        print(f"  {cls_label:30s}: A={fit['A']:.4f}, alpha={fit['alpha']:.4f}+/-{fit['alpha_stderr']:.4f}, R2={fit['r2']:.4f}, n={fit['n']}")

    # 6. Test slope differences between morphological classes
    print("\n[6] Slope comparison between classes...")
    comparisons = []
    classes_available = list(strat_results.keys())
    for i in range(len(classes_available)):
        for j in range(i + 1, len(classes_available)):
            c1, c2 = classes_available[i], classes_available[j]
            a1 = strat_results[c1]["alpha"]
            a2 = strat_results[c2]["alpha"]
            s1 = strat_results[c1]["alpha_stderr"]
            s2 = strat_results[c2]["alpha_stderr"]
            diff = abs(a1 - a2)
            diff_se = np.sqrt(s1**2 + s2**2)
            z = diff / diff_se if diff_se > 0 else 0
            p_val = 2 * (1 - stats.norm.cdf(z))
            comparisons.append({
                "class1": c1, "class2": c2,
                "alpha1": a1, "alpha2": a2,
                "diff": float(diff), "diff_se": float(diff_se),
                "z_score": float(z), "p_value": float(p_val),
                "significant": p_val < 0.05,
            })
            sig_str = "SIGNIFICANT" if p_val < 0.05 else "not significant"
            print(f"  {c1} vs {c2}: delta_alpha={diff:.4f} (z={z:.2f}, p={p_val:.4f}, {sig_str})")

    # 7. Quality-flag robustness
    print("\n[7] Robustness by quality flag...")
    q_results = {}
    for q_label, q_mask in [("Q=1 (high)", df["Q"] == 1),
                              ("Q<=2 (high+medium)", df["Q"] <= 2),
                              ("all Q", df["Q"] > 0)]:
        subset = df[q_mask]
        if len(subset) < 50:
            continue
        fit = fit_power_law(subset["Pi2"].values, subset["Pi1"].values)
        q_results[str(q_label)] = fit
        fit["n_gal"] = subset["ID"].nunique()
        print(f"  {q_label:25s}: A={fit['A']:.4f}, alpha={fit['alpha']:.4f}+/-{fit['alpha_stderr']:.4f}, R2={fit['r2']:.4f}")

    # 8. T-type gradient (T as continuous)
    print("\n[8] Per-galaxy alpha vs T-type...")
    # Fit per-galaxy power laws (only for galaxies with >= 10 points)
    gal_alpha_results = []
    for gal_id, gal_data in df.groupby("ID"):
        if len(gal_data) < 10:
            continue
        try:
            fit = fit_power_law(gal_data["Pi2"].values, gal_data["Pi1"].values)
            gal_alpha_results.append({
                "ID": gal_id,
                "T": gal_data["T"].iloc[0],
                "class": gal_data["class"].iloc[0],
                "alpha": fit["alpha"],
                "alpha_stderr": fit["alpha_stderr"],
                "r2": fit["r2"],
                "n": fit["n"],
            })
        except Exception:
            continue

    gal_alpha_df = pd.DataFrame(gal_alpha_results)
    if len(gal_alpha_df) > 10:
        r_t, p_t = stats.pearsonr(gal_alpha_df["T"], gal_alpha_df["alpha"])
        print(f"  Per-galaxy alpha vs T: r={r_t:.4f}, p={p_t:.4f}")
        # Mean alpha by class
        for cls_name in ["early", "intermediate", "late"]:
            subset = gal_alpha_df[gal_alpha_df["class"] == cls_name]
            if len(subset) > 3:
                print(f"  {cls_name:15s}: mean alpha = {subset['alpha'].mean():.4f} +/- {subset['alpha'].std():.4f} (n={len(subset)})")

    # 9. Build results dictionary for JSON serialization
    results = {
        "metadata": {
            "n_points": int(len(df)),
            "n_galaxies": int(df["ID"].nunique()),
            "a0": A0,
        },
        "global_fit": global_fit,
        "morphology_stratified": strat_results,
        "slope_comparisons": comparisons,
        "quality_robustness": q_results,
        "residual_correlations": correlations,
        "per_galaxy_alpha_vs_T": {
            "pearson_r": float(r_t) if len(gal_alpha_df) > 10 else None,
            "pearson_p": float(p_t) if len(gal_alpha_df) > 10 else None,
            "n_galaxies_with_fit": len(gal_alpha_df),
        },
        "per_galaxy_summary": {
            "residual_mean_overall": float(gal_summary["residual_mean"].mean()),
            "residual_std_overall": float(gal_summary["residual_mean"].std()),
            "residual_mean_range": [float(gal_summary["residual_mean"].min()),
                                     float(gal_summary["residual_mean"].max())],
        },
    }

    output_path = OUTPUT_DIR / "morphology_pi_analysis.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nSaved: {output_path}")

    # Print summary table
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"  Global: Pi1 = {A_global:.3f} * Pi2^({alpha_global:.3f})  R2={global_fit['r2']:.4f}")
    print(f"  Per-galaxy residual scatter: {gal_summary['residual_mean'].std():.4f} (ln units)")
    print(f"  Morphology slopes: ", end="")
    for k, v in strat_results.items():
        print(f"{k}: {v['alpha']:.3f}+/-{v['alpha_stderr']:.3f}  ", end="")
    print()
    for c in comparisons:
        sig = "different" if c["significant"] else "consistent"
        print(f"  {c['class1']} vs {c['class2']}: slopes {sig} (p={c['p_value']:.4f})")
    print("=" * 70)


if __name__ == "__main__":
    main()
