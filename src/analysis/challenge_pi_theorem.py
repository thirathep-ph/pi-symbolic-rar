"""
Challenge Pi Theorem with Symbolic Regression
===============================================
Test whether the Buckingham Pi universal function Pi1 = AÂ·Pi2^alpha is complete,
or whether additional dimensionless features (morphology, size, gas fraction)
improve the description of SPARC galaxy dynamics.

Two approaches:
A. PySR on dimensionless features: Pi1 = f(Pi2, R/Reff, T, f_gas, ...)
B. PySR on raw physical variables: g_obs = f(g_bar, R, Vdisk, ...)

If Pi2 alone dominates â†’ Pi theorem validated
If extra features significantly improve fit â†’ new discovery
"""

import json
import sys
import warnings
from pathlib import Path

# Fix Unicode for Windows console
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
OUTPUT_DIR = PROJECT_ROOT / "output"

from src.data.load_sparc import (
    parse_mass_models,
    compute_derived_quantities,
    parse_sparc_catalog,
    compute_pi_groups,
    A0,
)

# -----------------------------------------------------------
# 1. Data preparation
# -----------------------------------------------------------

def load_challenge_data():
    """Load SPARC data with Pi groups + additional dimensionless features.

    Reads the mass-models file, computes derived quantities (g_bar, g_obs,
    Vdm, etc.) and Pi groups, then joins catalog metadata (morphology T,
    stellar mass, flat velocity).  Engineers extra dimensionless features
    used by Approach A: R/Reff, gas fraction, log-transformed Pi groups,
    and per-galaxy Vflat/Vbar_max ratio.

    Returns
    -------
    pd.DataFrame
        Cleaned SPARC dataset with columns for Pi1, Pi2, R/Reff, T, f_gas,
        log_Pi1, log_Pi2, Vflat_ratio, Q, and the original SPARC fields.
    """
    mass_path = PROJECT_ROOT / "data" / "sparc" / "MassModels_Lelli2016c.mrt"
    cat_path = PROJECT_ROOT / "data" / "sparc" / "SPARC_Lelli2016c.mrt"

    df = parse_mass_models(str(mass_path))
    df = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)

    # Valid DM points
    mask = df["Vdm"].notna() & (df["Vdm"] > 0)
    df = df[mask].copy()
    df = compute_pi_groups(df)

    # Remove inf/nan
    valid = (
        df["Pi1"].notna()
        & df["Pi2"].notna()
        & (df["Pi1"] > 0)
        & (df["Pi2"] > 0)
        & np.isfinite(df["Pi1"])
        & np.isfinite(df["Pi2"])
    )
    df = df[valid].copy()

    # Join catalog metadata
    cat = parse_sparc_catalog(str(cat_path))
    df = df.merge(
        cat[["ID", "T", "class", "Q", "Vflat", "e_Vflat", "L36", "Reff", "Rdisk"]],
        on="ID",
        how="left",
    )

    # Additional dimensionless features
    # R/Reff: floor at 0.1 kpc avoids division by zero for bulge-dominated galaxies
    df["R_over_Reff"] = df["R"] / np.maximum(df["Reff"], 0.1)
    # Stellar M/L ratios: 0.47 (disk), 1.04 (bulge) from Lelli+2016
    Vbar_sq = df["Vgas"] ** 2 + 0.47 * df["Vdisk"] ** 2 + 1.04 * df["Vbul"] ** 2
    df["f_gas"] = df["Vgas"] ** 2 / (Vbar_sq + 1e-30)  # epsilon avoids div-by-zero
    df["log_Pi2"] = np.log10(df["Pi2"])
    df["log_Pi1"] = np.log10(df["Pi1"])

    # Per-galaxy Vflat/Vbar_max ratio
    gal_max = df.groupby("ID")["Vbar"].max().rename("Vbar_max")
    df = df.merge(gal_max, on="ID")
    df["Vflat_ratio"] = df["Vflat"] / np.maximum(df["Vbar_max"], 1.0)  # floor 1 km/s safe-guard

    # Drop rows with missing metadata
    df = df.dropna(subset=["T", "Reff", "Vflat", "Q"])

    print(f"\nChallenge dataset: {len(df)} points, {df['ID'].nunique()} galaxies")
    return df


def prepare_dimensionless_features(df):
    """Approach A: dimensionless Pi2 plus extra dimensionless features.

    Selects log_Pi2, R/Reff, T, f_gas, Vflat_ratio, and Q as features;
    standardises them to zero-mean unit-variance; and returns the feature
    matrix and target array log_Pi1 for PySR.

    Parameters
    ----------
    df : pd.DataFrame
        Output of ``load_challenge_data()``.

    Returns
    -------
    X : np.ndarray, shape (n_samples, 6)
        Standardised feature matrix.
    y : np.ndarray, shape (n_samples,)
        Target = log10(Pi1).
    feature_cols : list of str
        Names of the six features.
    """
    feature_cols = [
        "log_Pi2",
        "R_over_Reff",
        "T",
        "f_gas",
        "Vflat_ratio",
        "Q",
    ]
    X = df[feature_cols].values.copy()
    y = df["log_Pi1"].values.copy()

    # Z-score standardisation: equalises dynamic range for PySR
    means = np.nanmean(X, axis=0)
    stds = np.nanstd(X, axis=0)
    stds[stds == 0] = 1.0  # constant features contribute zero weight
    X = (X - means) / stds

    print(f"\nDimensionless features ({len(feature_cols)}):")
    for i, col in enumerate(feature_cols):
        r = np.corrcoef(X[:, i], y)[0, 1]
        print(f"  {i}: {col:<15s}  corr(Pi1)={r:.4f}")

    return X, y, feature_cols


def prepare_raw_features(df):
    """Approach B: raw physical variables -> log_g_obs.

    Re-parses the mass models from scratch (ignoring *df*) and computes
    log10 of raw baryonic predictors: g_bar, R, Vdisk, Vbul, Vgas, SBdisk,
    SBbul, and distance D.  Returns a standardised feature matrix and the
    target log10(g_obs) for PySR.

    Parameters
    ----------
    df : pd.DataFrame
        Ignored -- kept for uniform calling convention with
        ``prepare_dimensionless_features``.

    Returns
    -------
    X : np.ndarray, shape (n_samples, 8)
        Standardised raw-feature matrix.
    y : np.ndarray, shape (n_samples,)
        Target = log10(g_obs).
    feature_cols : list of str
        Names of the eight raw features.
    """
    df_r = compute_derived_quantities(
        parse_mass_models(str(PROJECT_ROOT / "data" / "sparc" / "MassModels_Lelli2016c.mrt")),
        ml_disk=0.47,
        ml_bul=1.04,
    )

    feature_cols = [
        "log_g_bar",
        "log_R",
        "log_Vdisk",
        "log_Vbul",
        "log_Vgas",
        "log_SBdisk",
        "log_SBbul",
        "log_D",
    ]
    # Compute log10 of physical variables (floor avoids log(0))
    for col in ["log_R", "log_Vdisk", "log_Vbul", "log_Vgas", "log_SBdisk", "log_SBbul", "log_D"]:
        base = col.replace("log_", "")  # strip prefix to get underlying column name
        df_r[col] = np.log10(np.maximum(df_r[base].values, 1e-10))

    # g_bar and g_obs already computed
    df_r["log_g_bar"] = np.log10(np.maximum(df_r["g_bar"].values, 1e-30))
    df_r["log_g_obs"] = np.log10(np.maximum(df_r["g_obs"].values, 1e-30))

    valid = df_r[feature_cols].notna().all(axis=1) & df_r["log_g_obs"].notna()
    df_r = df_r[valid]
    X = df_r[feature_cols].values
    y = df_r["log_g_obs"].values

    # Standardize
    means = np.nanmean(X, axis=0)
    stds = np.nanstd(X, axis=0)
    stds[stds == 0] = 1.0
    X = (X - means) / stds

    print(f"\nRaw features ({len(feature_cols)}):")
    for i, col in enumerate(feature_cols):
        r = np.corrcoef(X[:, i], y)[0, 1]
        print(f"  {i}: {col:<15s}  corr(g_obs)={r:.4f}")

    return X, y, feature_cols


# -----------------------------------------------------------
# 2. PySR wrapper
# -----------------------------------------------------------

def run_pysr(X, y, feature_names, n_iter=100, label="pysr"):
    """Run PySR symbolic regression and return the fitted model.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix (n_samples, n_features).
    y : np.ndarray
        Target vector (n_samples,).
    feature_names : list of str
        Names for each column of X (used in equation output).
    n_iter : int, optional
        Number of PySR iterations (default 100).
    label : str, optional
        Human-readable label for logging (default ``"pysr"``).

    Returns
    -------
    PySRRegressor
        Fitted PySR model with an ``.equations_`` attribute.
    """
    from pysr import PySRRegressor
    import time

    # Subsample if too large (PySR can be slow)
    n_max = 3000
    if len(y) > n_max:
        rng = np.random.RandomState(42)
        idx = rng.choice(len(y), n_max, replace=False)
        X = X[idx]
        y = y[idx]
        print(f"\nRandom subsample: {len(y)} points")

    model = PySRRegressor(
        niterations=n_iter,
        binary_operators=["+", "-", "*", "/", "^"],
        unary_operators=["log", "sqrt", "abs"],
        constraints={"^": (-1, 1)},
        nested_constraints={"log": {"log": 0}},  # prevent log(log(...)) overfitting
        complexity_of_operators={"/": 2, "^": 2, "log": 3, "sqrt": 2},  # penalise complex ops
        maxsize=25,
        populations=12,
        model_selection="best",
        verbosity=1,
        parsimony=0.001,
        turbo=True,          # speed-up via early-stopping heuristics
        batching=True,        # mini-batch evaluation reduces memory
        batch_size=500,
        variable_names=feature_names,
        random_state=42,
    )

    print(f"\nPySR: {label}")
    print(f"  Features: {feature_names}")
    print(f"  Samples: {len(y)},  Iterations: {n_iter}")

    start = time.time()
    model.fit(X, y)
    elapsed = time.time() - start
    print(f"  Completed in {elapsed:.1f}s")

    return model


# -----------------------------------------------------------
# 3. Analysis and reporting
# -----------------------------------------------------------

def analyze_feature_importance(model, feature_names):
    """Print the top-10 PySR equations and report feature-usage frequency.

    Parameters
    ----------
    model : PySRRegressor
        Fitted model whose ``.equations_`` DataFrame is inspected.
    feature_names : list of str
        Names of the features (used to translate ``x0``, ``x1`` … to
        human-readable labels).
    """
    eqs = model.equations_
    print(f"\n  Complexity  Score   Equation")
    print(f"  {"-"*10} {"-"*8} {"-"*40}")
    # Map x0..xN to feature names (PySR's internal variable naming)
    x_map = {f"x{i}": name for i, name in enumerate(feature_names)}
    for _, row in eqs.head(10).iterrows():
        eq_str = str(row.get("sympy_format", ""))
        # Replace x{i} with feature names for display (longer tokens first to avoid partial subs)
        display_str = eq_str
        for xi, fname in sorted(x_map.items(), key=lambda x: -len(x[0])):
            display_str = display_str.replace(xi, fname)
        print(f"  {row['complexity']:>10d} {row.get('score', 0):>8.4f}  {display_str}")

    # Count how often each feature appears across all equations (usage frequency)
    feature_usage = {f: 0 for f in feature_names}
    total = len(eqs)
    for _, row in eqs.iterrows():
        eq_str = str(row.get("sympy_format", ""))
        for xi, fname in x_map.items():
            if xi in eq_str:
                feature_usage[fname] += 1
    print(f"\n  Feature usage in top equations:")
    for f, count in sorted(feature_usage.items(), key=lambda x: -x[1]):
        print(f"    {f:<15s}: {count}/{total} ({100*count/total:.0f}%)")


def compare_with_single_feature(model, X, y, feature_names):
    """Compare multi-feature PySR against a single-feature linear baseline.

    Fits an OLS regression using *only* log_Pi2 (the Pi-theory variable) and
    reports R² for both the single-feature and the full PySR model.

    Parameters
    ----------
    model : PySRRegressor
        Fitted multi-feature model.
    X : np.ndarray
        Feature matrix used for prediction.
    y : np.ndarray
        True target values.
    feature_names : list of str
        Feature names (must contain ``"log_Pi2"`` for the comparison).

    Returns
    -------
    dict
        ``{"r2_single": float, "r2_multi": float}``, or empty dict if
        ``log_Pi2`` is not in *feature_names*.
    """
    from sklearn.metrics import r2_score

    y_pred_multi = model.predict(X)

    # Single-feature baseline: OLS on log_Pi2 alone (null hypothesis from Pi theorem)
    if "log_Pi2" in feature_names:
        idx = feature_names.index("log_Pi2")
        # log_Pi1 = log_A + alpha * log_Pi2  (i.e. Pi1 = A * Pi2^alpha in linear space)
        x_log = X[:, idx]  # already standardized
        A = np.vstack([x_log, np.ones_like(x_log)]).T
        coeffs = np.linalg.lstsq(A, y, rcond=None)[0]
        y_pred_single = A @ coeffs

        r2_multi = r2_score(y, y_pred_multi)
        r2_single = r2_score(y, y_pred_single)
        print(f"\n  Performance comparison:")
        print(f"    Single feature (log_Pi2): R^2 = {r2_single:.4f}")
        print(f"    Multi-feature PySR:       R^2 = {r2_multi:.4f}")
        print(f"    DeltaR^2 = {r2_multi - r2_single:.4f}")

        return {"r2_single": float(r2_single), "r2_multi": float(r2_multi)}
    return {}


# -----------------------------------------------------------
# 4. Main
# -----------------------------------------------------------

def main():
    """Orchestrate both approaches and save results.

    Runs Approach A (dimensionless features) and Approach B (raw physical
    variables) through PySR, analyses feature importance, compares against
    single-feature baselines, and writes ``challenge_pi_theorem_results.json``
    to the output directory.
    """
    print("=" * 70)
    print("Challenge Pi Theorem with Symbolic Regression")
    print("=" * 70)

    results = {"metadata": {"a0": A0, "universal_function": "Pi1 = 0.746 * Pi2^(-0.298)"}}

    # === Approach A: Dimensionless features ===
    print("\n" + "-" * 70)
    print("APPROACH A: Dimensionless Features (Pi1 = f(Pi2, R/Reff, T, f_gas, ...))")
    print("-" * 70)

    df = load_challenge_data()
    X_a, y_a, feature_names_a = prepare_dimensionless_features(df)

    print("\nRunning PySR on dimensionless features...")
    print("("+ ("This will take several minutes") + ")")
    model_a = run_pysr(X_a, y_a, feature_names_a, n_iter=80, label="dimensionless")
    results["approach_A"] = {
        "feature_names": feature_names_a,
        "n_points": len(y_a),
        "n_galaxies": int(df["ID"].nunique()),
    }

    print("\n" + "-" * 50)
    analyze_feature_importance(model_a, feature_names_a)
    comp_a = compare_with_single_feature(model_a, X_a, y_a, feature_names_a)
    results["approach_A"].update(comp_a)

    # Save best equations
    eqs = model_a.equations_.head(10)
    results["approach_A"]["equations"] = []
    for _, row in eqs.iterrows():
        results["approach_A"]["equations"].append({
            "complexity": int(row["complexity"]),
            "score": float(row.get("score", 0)),
            "equation": str(row.get("sympy_format", "")),
        })

    # === Approach B: Raw physical variables ===
    print("\n" + "-" * 70)
    print("APPROACH B: Raw Physical Variables (g_obs = f(g_bar, R, Vdisk, ...))")
    print("-" * 70)

    X_b, y_b, feature_names_b = prepare_raw_features(df)
    print("\nRunning PySR on raw features...")
    model_b = run_pysr(X_b, y_b, feature_names_b, n_iter=80, label="raw_physical")
    results["approach_B"] = {
        "feature_names": feature_names_b,
        "n_points": len(y_b),
    }

    print("\n" + "-" * 50)
    analyze_feature_importance(model_b, feature_names_b)

    # Compare with single feature (log_g_bar) as linear baseline
    if "log_g_bar" in feature_names_b:
        from sklearn.metrics import r2_score
        idx = feature_names_b.index("log_g_bar")
        x_log = X_b[:, idx]
        # OLS: log_g_obs = beta * log_g_bar + intercept
        A_mat = np.vstack([x_log, np.ones_like(x_log)]).T
        coeffs = np.linalg.lstsq(A_mat, y_b, rcond=None)[0]
        y_pred_single = A_mat @ coeffs
        y_pred_multi_b = model_b.predict(X_b)
        r2_single_b = r2_score(y_b, y_pred_single)
        r2_multi_b = r2_score(y_b, y_pred_multi_b)
        results["approach_B"]["r2_single"] = float(r2_single_b)
        results["approach_B"]["r2_multi"] = float(r2_multi_b)
        print(f"\n  Performance comparison:")
        print(f"    Single feature (log_g_bar): R^2 = {r2_single_b:.4f}")
        print(f"    Multi-feature PySR:         R^2 = {r2_multi_b:.4f}")
        print(f"    DeltaR^2 = {r2_multi_b - r2_single_b:.4f}")

    eqs_b = model_b.equations_.head(10)
    results["approach_B"]["equations"] = []
    for _, row in eqs_b.iterrows():
        results["approach_B"]["equations"].append({
            "complexity": int(row["complexity"]),
            "score": float(row.get("score", 0)),
            "equation": str(row.get("sympy_format", "")),
        })

    # Save intermediate results
    output_path = OUTPUT_DIR / "challenge_pi_theorem_results.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n  Intermediate results saved: {output_path}")

    # === Summary ===
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    if "r2_multi" in results["approach_A"]:
        dr2 = results["approach_A"]["r2_multi"] - results["approach_A"]["r2_single"]
        print(f"  Approach A: DeltaR^2 (multi vs single) = {dr2:.4f}")
        # Thresholds chosen to indicate whether extra features meaningfully improve fit
        if dr2 < 0.02:
            print("  -> Pi theorem VALIDATED: no extra features significantly improve fit")
        elif dr2 < 0.05:
            print("  -> Pi theorem LARGELY VALIDATED: weak extra feature dependence")
        else:
            print("  -> Pi theorem CHALLENGED: additional features improve fit significantly")

    r2_b = results["approach_B"].get("r2_single", 0)
    r2_b_multi = results["approach_B"].get("r2_multi", 0)
    if r2_b_multi > 0:
        print(f"  Approach B: raw PySR R^2 = {r2_b_multi:.4f} vs single-feature R^2 = {r2_b:.4f}")

    # Save results
    output_path = OUTPUT_DIR / "challenge_pi_theorem_results.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n  Results saved: {output_path}")
    print("=" * 70)

    return results


if __name__ == "__main__":
    main()
