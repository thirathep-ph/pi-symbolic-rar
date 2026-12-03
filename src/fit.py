"""Fit the dimensionless RAR: Pi1 = A * Pi2^alpha.

All numbers written to results/fit.json. Log-space OLS, galaxy-level block
bootstrap, fixed log-uniform binning, M/L systematic band.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.load_sparc import A0, load_sparc_with_metadata

ROOT = Path(__file__).resolve().parent.parent
MASS_MODELS = ROOT / "data" / "sparc" / "MassModels_Lelli2016c.mrt"
CATALOG = ROOT / "data" / "sparc" / "SPARC_Lelli2016c.mrt"
RESULTS = ROOT / "results"

# Artifact convention: every archived result file used these values.
ML_DISK = 0.47
ML_BUL = 1.04

# Fixed before looking at R^2: 34 log-uniform bins, matching the archived run.
N_BINS = 34
N_BOOTSTRAP = 5000
N_FOLDS = 5
SEED = 42


def load_pi(ml_disk: float = ML_DISK, ml_bul: float = ML_BUL) -> pd.DataFrame:
    return load_sparc_with_metadata(str(MASS_MODELS), str(CATALOG), ml_disk, ml_bul)


def ols_log_space(log_pi2: np.ndarray, log_pi1: np.ndarray) -> tuple[float, float, float]:
    """Return (A, alpha, r2) for log Pi1 = log A + alpha log Pi2."""
    design = np.column_stack([np.ones_like(log_pi2), log_pi2])
    coef, *_ = np.linalg.lstsq(design, log_pi1, rcond=None)
    pred = design @ coef
    ss_res = float(np.sum((log_pi1 - pred) ** 2))
    ss_tot = float(np.sum((log_pi1 - log_pi1.mean()) ** 2))
    return float(np.exp(coef[0])), float(coef[1]), 1.0 - ss_res / ss_tot


def binned_fit(pi2: np.ndarray, pi1: np.ndarray, n_bins: int = N_BINS) -> dict:
    """Mean Pi1 per log-uniform Pi2 bin, then fit the binned means."""
    edges = np.logspace(np.log10(pi2.min()), np.log10(pi2.max()), n_bins + 1)
    idx = np.digitize(pi2, edges) - 1
    centers, means, stds, counts = [], [], [], []
    for b in range(n_bins):
        sel = idx == b
        if sel.sum() < 2:
            continue
        centers.append(float(np.exp(np.mean(np.log(pi2[sel])))))
        means.append(float(pi1[sel].mean()))
        stds.append(float(pi1[sel].std()))
        counts.append(int(sel.sum()))
    c, m = np.array(centers), np.array(means)
    A, alpha, r2 = ols_log_space(np.log(c), np.log(m))
    return {
        "n_bins_used": len(c),
        "bin_center_pi2": centers,
        "bin_mean_pi1": means,
        "bin_std_pi1": stds,
        "bin_counts": counts,
        "A": A,
        "alpha": alpha,
        "r2": r2,
    }


def galaxy_bootstrap(df: pd.DataFrame, n_boot: int = N_BOOTSTRAP, seed: int = SEED) -> dict:
    """Resample whole galaxies with replacement; refit each time."""
    ids = df["ID"].unique()
    groups = [g for _, g in df.groupby("ID")]
    rng = np.random.default_rng(seed)
    A_s, a_s = np.empty(n_boot), np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        sub = pd.concat([groups[j] for j in pick], ignore_index=True)
        A_s[i], a_s[i], _ = ols_log_space(np.log(sub["Pi2"].values), np.log(sub["Pi1"].values))
    return {
        "n_bootstrap": n_boot,
        "n_galaxies": int(len(ids)),
        "A": {
            "mean": float(A_s.mean()),
            "std": float(A_s.std(ddof=1)),
            "ci95": [float(np.percentile(A_s, 2.5)), float(np.percentile(A_s, 97.5))],
        },
        "alpha": {
            "mean": float(a_s.mean()),
            "std": float(a_s.std(ddof=1)),
            "ci95": [float(np.percentile(a_s, 2.5)), float(np.percentile(a_s, 97.5))],
        },
    }


def galaxy_cv(df: pd.DataFrame, n_folds: int = N_FOLDS, seed: int = SEED) -> dict:
    """K-fold CV split by galaxy, never by point."""
    ids = df["ID"].unique()
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(ids)
    folds = np.array_split(shuffled, n_folds)
    rows = []
    for k, test_ids in enumerate(folds):
        train = df[~df["ID"].isin(test_ids)]
        test = df[df["ID"].isin(test_ids)]
        A, alpha, r2_tr = ols_log_space(np.log(train["Pi2"].values), np.log(train["Pi1"].values))
        pred = np.log(A) + alpha * np.log(test["Pi2"].values)
        y = np.log(test["Pi1"].values)
        r2_te = 1.0 - float(np.sum((y - pred) ** 2)) / float(np.sum((y - y.mean()) ** 2))
        rows.append(
            {
                "fold": k + 1,
                "n_gal_train": int(len(ids) - len(test_ids)),
                "n_gal_test": int(len(test_ids)),
                "n_points_train": int(len(train)),
                "n_points_test": int(len(test)),
                "A": A,
                "alpha": alpha,
                "r2_train": r2_tr,
                "r2_test": r2_te,
            }
        )
    alphas = np.array([r["alpha"] for r in rows])
    r2s = np.array([r["r2_test"] for r in rows])
    return {
        "n_folds": n_folds,
        "folds": rows,
        "summary": {
            "alpha_mean": float(alphas.mean()),
            "alpha_std": float(alphas.std(ddof=1)),
            "r2_test_mean": float(r2s.mean()),
            "r2_test_std": float(r2s.std(ddof=1)),
        },
    }


def ml_systematic() -> dict:
    """5x5 M/L grid; report the spread of alpha as a systematic, not noise.

    Uses the same unbinned estimator as the headline. The binned estimator would
    fold the binning systematic (measured separately) into this number.
    """
    disk_vals = [0.3, 0.4, 0.47, 0.5, 0.6]
    bul_vals = [0.8, 0.9, 1.04, 1.2, 1.3]
    rows = []
    for md in disk_vals:
        for mb in bul_vals:
            d = load_pi(md, mb)
            A, alpha, r2 = ols_log_space(np.log(d["Pi2"].values), np.log(d["Pi1"].values))
            rows.append(
                {"ml_disk": md, "ml_bul": mb, "A": A, "alpha": alpha,
                 "r2": r2, "n_points": int(len(d))}
            )
    alphas = np.array([r["alpha"] for r in rows])
    return {
        "grid": {"ml_disk": disk_vals, "ml_bul": bul_vals},
        "rows": rows,
        "alpha_min": float(alphas.min()),
        "alpha_max": float(alphas.max()),
        "alpha_half_range": float((alphas.max() - alphas.min()) / 2),
    }


def main() -> dict:
    RESULTS.mkdir(exist_ok=True)
    df = load_pi()
    pi2, pi1 = df["Pi2"].values, df["Pi1"].values

    A, alpha, r2_unbinned = ols_log_space(np.log(pi2), np.log(pi1))
    unbinned = {
        "form": "Pi1 = A * Pi2^alpha",
        "space": "log10 -> natural log OLS",
        "n_points": int(len(df)),
        "n_galaxies": int(df["ID"].nunique()),
        "A": A,
        "alpha": alpha,
        "gamma": 1.0 + 2.0 * alpha,
        "r2_log": r2_unbinned,
        "residual_std_dex": float(np.std(np.log10(pi1) - np.log10(A * pi2 ** alpha), ddof=1)),
    }

    boot = galaxy_bootstrap(df)
    cv = galaxy_cv(df)
    binned = binned_fit(pi2, pi1)
    systematics = ml_systematic()

    out = {
        "metadata": {
            "a0": A0,
            "ml_disk": ML_DISK,
            "ml_bul": ML_BUL,
            "seed": SEED,
            "n_bins": N_BINS,
            "data": str(MASS_MODELS.name),
        },
        "unbinned": unbinned,
        "binned": binned,
        "bootstrap_galaxy_level": boot,
        "cv_galaxy_level": cv,
        "ml_systematic": systematics,
        "systematic_vs_statistical": {
            "alpha_statistical_sigma": boot["alpha"]["std"],
            "alpha_systematic_half_range": systematics["alpha_half_range"],
            "ratio": systematics["alpha_half_range"] / boot["alpha"]["std"],
        },
    }
    (RESULTS / "fit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"unbinned  A={A:.5f} alpha={alpha:.5f} r2_log={r2_unbinned:.5f} n={len(df)}")
    print(f"bootstrap alpha={boot['alpha']['mean']:.5f} +/- {boot['alpha']['std']:.5f}")
    print(f"cv        alpha={cv['summary']['alpha_mean']:.5f} +/- {cv['summary']['alpha_std']:.5f}")
    print(f"binned    alpha={binned['alpha']:.5f} r2={binned['r2']:.5f} ({binned['n_bins_used']} bins)")
    print(f"ml band   alpha in [{systematics['alpha_min']:.4f}, {systematics['alpha_max']:.4f}]")
    return out


if __name__ == "__main__":
    main()
