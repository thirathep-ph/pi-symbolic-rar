"""Systematic error budget for alpha in Pi1 = A * Pi2^alpha.

Writes results/systematics.json. Every number quoted in README.md comes from here.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.load_sparc import A0, compute_derived_quantities, parse_mass_models
from src.fit import ML_BUL, ML_DISK, N_BINS, load_pi, ols_log_space

ROOT = Path(__file__).resolve().parent.parent
MASS_MODELS = ROOT / "data" / "sparc" / "MassModels_Lelli2016c.mrt"
RESULTS = ROOT / "results"

CUTS = [1.0, 1.05, 1.10, 1.20, 1.50]


def _base(ml_disk: float = ML_DISK, ml_bul: float = ML_BUL) -> pd.DataFrame:
    """Derived quantities before the Vdm>0 cut, so the cut can be varied."""
    return compute_derived_quantities(parse_mass_models(str(MASS_MODELS)), ml_disk=ml_disk, ml_bul=ml_bul)


def selection_cut() -> dict:
    """alpha as a function of the Vobs > k*Vbar threshold."""
    base = _base()
    rows = []
    for k in CUTS:
        sel = base[(base["Vobs"] > k * base["Vbar"]) & np.isfinite(base["Vdm"]) & (base["Vdm"] > 0)]
        pi1 = (sel["Vdm"] / sel["Vbar"]).values
        pi2 = (sel["g_bar"] / A0).values
        A, alpha, r2 = ols_log_space(np.log(pi2), np.log(pi1))
        rows.append(
            {"cut": k, "n_points": int(len(sel)), "n_galaxies": int(sel["ID"].nunique()),
             "A": A, "alpha": alpha, "r2": r2}
        )
    alphas = np.array([r["alpha"] for r in rows])
    return {
        "thresholds": CUTS,
        "rows": rows,
        "alpha_range": float(alphas.max() - alphas.min()),
        "excluded_fraction": float(1.0 - (base["Vdm"] > 0).mean()),
        "excluded_slope": _excluded_slope(base),
    }


def _excluded_slope(base: pd.DataFrame) -> dict:
    """The discarded rings are not a random subset: their log|dV^2| slope differs."""
    gbar = base["g_bar"].values
    dv2 = (base["Vobs"] ** 2 - base["Vbar"] ** 2).values
    ok = np.isfinite(gbar) & np.isfinite(dv2) & (gbar > 0)
    out = {}
    for sign, name in [(1, "retained"), (-1, "excluded")]:
        m = ok & (np.sign(dv2) == sign)
        if m.sum() > 10:
            _, slope, r2 = ols_log_space(np.log(gbar[m]), np.log(np.abs(dv2[m])))
            out[name] = {"n": int(m.sum()), "slope": slope, "r2": r2}
    return out


def weighting(pi1: np.ndarray, pi2: np.ndarray) -> dict:
    """alpha under unweighted / 1-Pi2 / Pi2 weighting."""
    design = np.column_stack([np.ones_like(pi2), np.log(pi2)])
    y = np.log(pi1)
    rows = []
    for name, w in [("unweighted", np.ones_like(pi2)),
                    ("1/Pi2", 1.0 / np.maximum(pi2, 1e-3)),
                    ("Pi2", pi2)]:
        sw = np.sqrt(w)
        coef, *_ = np.linalg.lstsq(design * sw[:, None], y * sw, rcond=None)
        rows.append({"weight": name, "A": float(np.exp(coef[0])), "alpha": float(coef[1])})
    alphas = np.array([r["alpha"] for r in rows])
    return {"rows": rows, "alpha_range": float(alphas.max() - alphas.min())}


def tertile_slopes(pi1: np.ndarray, pi2: np.ndarray) -> dict:
    """Is one power law enough? Fit each third of the log Pi2 range."""
    q = np.quantile(np.log(pi2), [0.0, 1 / 3, 2 / 3, 1.0])
    rows = []
    for i in range(3):
        sel = (np.log(pi2) >= q[i]) & (np.log(pi2) <= q[i + 1])
        A, alpha, r2 = ols_log_space(np.log(pi2[sel]), np.log(pi1[sel]))
        rows.append(
            {"tertile": i + 1, "pi2_min": float(np.exp(q[i])), "pi2_max": float(np.exp(q[i + 1])),
             "n_points": int(sel.sum()), "A": A, "alpha": alpha, "r2": r2}
        )
    alphas = np.array([r["alpha"] for r in rows])
    return {"rows": rows, "alpha_range": float(alphas.max() - alphas.min()),
            "r2_within_max": float(max(r["r2"] for r in rows))}


def estimator_level(df: pd.DataFrame) -> dict:
    """Pooled rings vs one point per galaxy (geometric centroid)."""
    _, alpha_pooled, r2_pooled = ols_log_space(np.log(df["Pi2"].values), np.log(df["Pi1"].values))

    per_gal = []
    cen = []
    for _, g in df.groupby("ID"):
        if len(g) >= 5 and g["Pi2"].std() > 0:
            _, a, _ = ols_log_space(np.log(g["Pi2"].values), np.log(g["Pi1"].values))
            if np.isfinite(a):
                per_gal.append(a)
        if len(g) >= 3:
            cen.append((np.exp(np.mean(np.log(g["Pi2"].values))), np.exp(np.mean(np.log(g["Pi1"].values)))))
    cen = np.array(cen)
    A_c, alpha_c, r2_c = ols_log_space(np.log(cen[:, 0]), np.log(cen[:, 1]))
    per_gal = np.array(per_gal)

    return {
        "pooled_rings": {"n": int(len(df)), "alpha": alpha_pooled, "r2": r2_pooled},
        "galaxy_centroid": {"n": int(len(cen)), "A": A_c, "alpha": alpha_c, "r2": r2_c},
        "per_galaxy_mean": {"n": int(len(per_gal)), "alpha_mean": float(per_gal.mean()),
                            "alpha_median": float(np.median(per_gal)),
                            "alpha_std": float(per_gal.std(ddof=1))},
        "alpha_gap": float(abs(alpha_pooled - alpha_c)),
        "points_per_galaxy": {"min": int(df.groupby("ID").size().min()),
                              "median": float(df.groupby("ID").size().median()),
                              "max": int(df.groupby("ID").size().max())},
    }


def binning_convention(pi1: np.ndarray, pi2: np.ndarray, n_bins: int = N_BINS) -> dict:
    """Arithmetic vs geometric mean of Pi1 per bin."""
    edges = np.logspace(np.log10(pi2.min()), np.log10(pi2.max()), n_bins + 1)
    idx = np.digitize(pi2, edges) - 1
    centers, amean, gmean = [], [], []
    for b in range(n_bins):
        sel = idx == b
        if sel.sum() < 2:
            continue
        centers.append(float(np.exp(np.mean(np.log(pi2[sel])))))
        amean.append(float(pi1[sel].mean()))
        gmean.append(float(np.exp(np.mean(np.log(pi1[sel])))))
    c = np.array(centers)
    out = {}
    for name, vals in [("arithmetic_mean", amean), ("geometric_mean", gmean)]:
        A, alpha, r2 = ols_log_space(np.log(c), np.log(np.array(vals)))
        out[name] = {"A": A, "alpha": alpha, "r2": r2}
    out["n_bins_used"] = len(c)
    out["alpha_range"] = abs(out["arithmetic_mean"]["alpha"] - out["geometric_mean"]["alpha"])
    return out


def a0_invariance(pi1: np.ndarray, pi2: np.ndarray) -> dict:
    """alpha must not depend on a0: it is a unit choice in Pi-space."""
    rows = []
    for scale in [0.7, 1.0, 1.3]:
        A, alpha, _ = ols_log_space(np.log(pi2 * scale), np.log(pi1))
        rows.append({"a0_scale": scale, "A": A, "alpha": alpha})
    return {"rows": rows,
            "alpha_spread": float(max(r["alpha"] for r in rows) - min(r["alpha"] for r in rows))}


def main() -> dict:
    RESULTS.mkdir(exist_ok=True)
    df = load_pi()
    pi1, pi2 = df["Pi1"].values, df["Pi2"].values

    cut = selection_cut()
    wgt = weighting(pi1, pi2)
    tert = tertile_slopes(pi1, pi2)
    est = estimator_level(df)
    binc = binning_convention(pi1, pi2)
    a0i = a0_invariance(pi1, pi2)

    fit = json.loads((RESULTS / "fit.json").read_text(encoding="utf-8"))
    sigma_stat = fit["bootstrap_galaxy_level"]["alpha"]["std"]

    sources = [
        {"source": "mass-to-light grid (5x5)", "delta_alpha": fit["ml_systematic"]["alpha_half_range"]},
        {"source": "estimator weighting", "delta_alpha": wgt["alpha_range"]},
        {"source": "selection cut (1.0 -> 1.5)", "delta_alpha": cut["alpha_range"]},
        {"source": "estimator level (rings -> centroid)", "delta_alpha": est["alpha_gap"]},
        {"source": "binning convention", "delta_alpha": binc["alpha_range"]},
    ]
    for s in sources:
        s["ratio_to_stat"] = s["delta_alpha"] / sigma_stat
    sources.sort(key=lambda s: -s["delta_alpha"])

    out = {
        "metadata": {"ml_disk": ML_DISK, "ml_bul": ML_BUL, "a0": A0, "n_bins": N_BINS},
        "selection_cut": cut,
        "weighting": wgt,
        "tertile_slopes": tert,
        "estimator_level": est,
        "binning_convention": binc,
        "a0_invariance": a0i,
        "error_budget": {
            "alpha_statistical_sigma": sigma_stat,
            "sources": sources,
            "systematic_envelope_linear": float(sum(s["delta_alpha"] for s in sources)),
            "max_single_systematic": sources[0],
        },
    }
    (RESULTS / "systematics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"stat sigma            {sigma_stat:.5f}")
    for s in sources:
        print(f"{s['source']:<38} {s['delta_alpha']:.4f}  ({s['ratio_to_stat']:.1f}x stat)")
    print(f"tertile alpha range   {tert['alpha_range']:.4f}  (max r2 within {tert['r2_within_max']:.3f})")
    print(f"a0 invariance         {a0i['alpha_spread']:.2e}")
    return out


if __name__ == "__main__":
    main()
