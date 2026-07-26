"""
DM Halo Prediction from Universal Function
============================================
Invert the Buckingham Pi universal function Π₁ = 0.746 · Π₂⁻⁰·²⁹⁸
to predict V_DM(R) and ρ_DM(R) per galaxy, then compare with
best-fit NFW and Burkert profiles from direct fitting.

This turns the empirical scaling relation into a predictive tool
for dark matter halo structure without assuming any profile.
"""

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
OUTPUT_DIR = PROJECT_ROOT / "output"
FIGURES_DIR = OUTPUT_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

from src.data.load_sparc import (
    parse_mass_models,
    compute_derived_quantities,
    A0,
    KPC_TO_M,
    KM_S_TO_M_S,
)

# Physical constants
G = 6.67430e-11  # m^3 kg^-1 s^-2
MSUN = 1.98847e30  # kg
KPC_TO_M = 3.08567758128e19
KM_S_TO_M_S = 1000.0

# Universal function parameters
A_PI = 0.746
ALPHA_PI = -0.298


def predict_vdm_from_pi(Vbar, R):
    """Predict V_DM from V_bar and R using the inverted universal function.

    Π₁ = V_DM / V_bar = A · Π₂^α
    Π₂ = g_bar / a₀ = (V_bar² / R) / a₀

    Parameters
    ----------
    Vbar : float or np.ndarray
        Baryonic circular velocity (km/s).
    R : float or np.ndarray
        Radius (kpc).

    Returns
    -------
    float or np.ndarray
        Predicted dark-matter circular velocity V_DM (km/s).
    """
    # Convert baryonic acceleration to m/s²:  g_bar = Vbar² / R
    g_bar = (Vbar * KM_S_TO_M_S) ** 2 / (R * KPC_TO_M)
    Pi2 = g_bar / A0  # Milgrom acceleration scale normalisation
    Pi1 = A_PI * Pi2 ** ALPHA_PI  # universal function: Pi1 = 0.746 * Pi2^{-0.298}
    Vdm_pred = Pi1 * Vbar  # invert Pi1 = Vdm / Vbar
    return Vdm_pred


def enclosed_mass(r_kpc, v_kms):
    """Enclosed mass M(<r) from circular velocity at radius r.

    M(<r) = r * V_circ² / G   (spherical symmetry assumed).

    Parameters
    ----------
    r_kpc : float or np.ndarray
        Radius (kpc).
    v_kms : float or np.ndarray
        Circular velocity (km/s) at *r_kpc*.

    Returns
    -------
    float or np.ndarray
        Enclosed mass (M_sun).
    """
    # Convert to SI units: r [m], v [m/s], then M(<r) = r v² / G, finally Msun
    r_m = r_kpc * KPC_TO_M
    v_ms = v_kms * KM_S_TO_M_S
    return r_m * v_ms ** 2 / G / MSUN


def dm_density(r_kpc, m_dm):
    """Compute ρ_DM(r) from enclosed mass profile via numerical derivative.

    ρ(r) = (1 / 4πr²) · dM/dr   (spherical Jeans equation, isotropic).

    Uses central differences for interior points, forward/backward at edges.

    Parameters
    ----------
    r_kpc : np.ndarray
        Radii (kpc), sorted ascending.
    m_dm : np.ndarray
        Enclosed DM mass (M_sun) at each radius.

    Returns
    -------
    np.ndarray
        DM density ρ(r) in M_sun / m³.
    """
    r = np.asarray(r_kpc, dtype=float)
    M = np.asarray(m_dm, dtype=float)

    r_m = r * KPC_TO_M
    dM_dr = np.zeros_like(r_m)

    # Central differences for interior
    dM_dr[1:-1] = (M[2:] - M[:-2]) / (r_m[2:] - r_m[:-2])
    # Forward at start
    dM_dr[0] = (M[1] - M[0]) / (r_m[1] - r_m[0])
    # Backward at end
    dM_dr[-1] = (M[-1] - M[-2]) / (r_m[-1] - r_m[-2])

    rho = dM_dr / (4 * np.pi * r_m ** 2)  # M_sun / m^3
    return rho


# -----------------------------------------------------------
# NFW and Burkert profile definitions
# -----------------------------------------------------------

def nfw_vcirc(r, rho0, rs):
    """NFW halo circular velocity at radius *r*.

    V_circ² = 4πG ρ₀ r_s³ [ln(1 + r/r_s) - (r/r_s)/(1 + r/r_s)] / r

    Parameters
    ----------
    r : np.ndarray
        Radii (kpc) where the velocity is evaluated.
    rho0 : float
        NFW characteristic density (M_sun / kpc³).
    rs : float
        NFW scale radius (kpc).

    Returns
    -------
    np.ndarray
        Circular velocity (km/s).
    """
    x = r / rs
    M_nfw = 4 * np.pi * rho0 * rs ** 3 * (KPC_TO_M ** 3) * (np.log(1 + x) - x / (1 + x))
    v2 = G * M_nfw / (r * KPC_TO_M)  # m²/s²
    v2_ms = v2 / (KM_S_TO_M_S ** 2)  # km²/s²
    return np.sqrt(np.maximum(v2_ms, 0))

def burkert_vcirc(r, rho0, r0):
    """Burkert halo circular velocity at radius *r*.

    V_circ² = 2πG ρ₀ r₀³ [ln(1 + r/r₀) - arctan(r/r₀)
                          + 0.5 ln(1 + (r/r₀)²)] / r

    Parameters
    ----------
    r : np.ndarray
        Radii (kpc) where the velocity is evaluated.
    rho0 : float
        Burkert characteristic density (M_sun / kpc³).
    r0 : float
        Burkert core radius (kpc).

    Returns
    -------
    np.ndarray
        Circular velocity (km/s).
    """
    x = r / r0
    M_burk = 2 * np.pi * rho0 * r0 ** 3 * (KPC_TO_M ** 3) * (
        np.log(1 + x) - np.arctan(x) + 0.5 * np.log(1 + x ** 2)
    )
    v2 = G * M_burk / (r * KPC_TO_M)
    v2_ms = v2 / (KM_S_TO_M_S ** 2)
    return np.sqrt(np.maximum(v2_ms, 0))


# -----------------------------------------------------------
# Deep profile analysis from existing fits
# -----------------------------------------------------------

def load_deep_profiles():
    """Load per-galaxy best-fit NFW / Burkert profiles from disk.

    Reads the CSV produced by ``deep_profile_analysis.py`` containing
    best-fit parameters (ρ₀, r_s, r₀) for each SPARC galaxy.

    Returns
    -------
    pd.DataFrame or None
        DataFrame with columns ``ID``, ``NFW_rho0``, ``NFW_rs``,
        ``Burkert_rho0``, ``Burkert_r0``, or None if the file is missing.
    """
    path = PROJECT_ROOT / "output" / "deep_profile_analysis.csv"
    if not path.exists():
        print(f"  WARNING: {path} not found. Profile comparison will be skipped.")
        return None
    df = pd.read_csv(path)
    print(f"  Loaded {len(df)} galaxy profile fits")
    return df


# -----------------------------------------------------------
# Per-galaxy analysis
# -----------------------------------------------------------

def analyze_galaxy(gal_id, gal_data, profiles_df=None):
    """Analyze one galaxy: predict V_DM from Pi, compute ρ_DM, compare with true.

    Parameters
    ----------
    gal_id : str
        Galaxy identifier (e.g. ``"NGC2403"``).
    gal_data : pd.DataFrame
        Rows for this galaxy from the SPARC mass-models table.
    profiles_df : pd.DataFrame or None, optional
        Best-fit profile parameters (used only in figure generation, not here).

    Returns
    -------
    dict
        Nested dictionary with keys ``id``, ``r``, ``Vbar``, ``Vobs``,
        ``Vdm_true``, ``Vdm_pred``, ``rho_pred``, ``rho_true``,
        ``Mdm_pred``, ``Mdm_true`` (each a list of floats).
    """
    r = gal_data["R"].values
    Vbar = gal_data["Vbar"].values
    Vobs = gal_data["Vobs"].values
    Vdm_true = gal_data["Vdm"].values

    # Sort by radius (required for numerical derivative in dm_density)
    idx = np.argsort(r)
    r = r[idx]
    Vbar = Vbar[idx]
    Vobs = Vobs[idx]
    Vdm_true = Vdm_true[idx]

    # Predict V_DM from inverted Pi universal function
    Vdm_pred = predict_vdm_from_pi(Vbar, r)

    # Enclosed mass from predicted V_DM -> density via spherical Jeans
    Mdm_pred = enclosed_mass(r, Vdm_pred)
    rho_pred = dm_density(r, Mdm_pred)

    # Same pipeline for the observed V_DM (for comparison)
    Mdm_true = enclosed_mass(r, Vdm_true)
    rho_true = dm_density(r, Mdm_true)

    return {
        "id": gal_id,
        "r": r.tolist(),
        "Vbar": Vbar.tolist(),
        "Vobs": Vobs.tolist(),
        "Vdm_true": Vdm_true.tolist(),
        "Vdm_pred": Vdm_pred.tolist(),
        "rho_pred": rho_pred.tolist(),
        "rho_true": rho_true.tolist(),
        "Mdm_pred": Mdm_pred.tolist(),
        "Mdm_true": Mdm_true.tolist(),
    }


# -----------------------------------------------------------
# Figure generation
# -----------------------------------------------------------

def plot_galaxy_comparison(gal_results, profiles_df, n_repr=6):
    """Plot V_DM (top row) and ρ_DM (bottom row) for representative galaxies.

    Selects galaxies with the widest radial coverage.  Overlays best-fit
    NFW (blue) and Burkert (green) profiles when *profiles_df* is available.

    Parameters
    ----------
    gal_results : dict
        Output of :func:`analyze_galaxy` keyed by galaxy ID.
    profiles_df : pd.DataFrame or None
        Best-fit profile parameters from :func:`load_deep_profiles`.
    n_repr : int, optional
        Number of representative galaxies to plot (default 6).
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  matplotlib not available, skipping figures")
        return

    # Pick galaxies with the most radial bins (best-sampled rotation curves)
    gal_list = list(gal_results.values())
    gal_list.sort(key=lambda g: len(g["r"]), reverse=True)
    selected = gal_list[:n_repr]

    fig, axes = plt.subplots(2, n_repr, figsize=(5 * n_repr, 10))

    for i, gal in enumerate(selected):
        gid = gal["id"]
        r = np.array(gal["r"])
        rho_pred = np.array(gal["rho_pred"])
        rho_true = np.array(gal["rho_true"])
        Vdm_pred = np.array(gal["Vdm_pred"])
        Vdm_true = np.array(gal["Vdm_true"])

        valid_true = rho_true > 0
        valid_pred = rho_pred > 0

        # Top: V_DM profile
        ax = axes[0, i]
        ax.plot(r, Vdm_true, "ko-", ms=4, lw=1.5, label="Observed V_DM")
        ax.plot(r, Vdm_pred, "r--", lw=2, label="Pi theorem prediction")
        ax.set_xlabel("R (kpc)")
        ax.set_ylabel("V_DM (km/s)")
        ax.set_title(gid)
        ax.legend(fontsize=8)

        # Bottom: ρ_DM profile (log-log)
        ax = axes[1, i]
        if valid_true.any():
            ax.loglog(r[valid_true], rho_true[valid_true], "ko-", ms=4, lw=1.5, label="Observed")
        if valid_pred.any():
            ax.loglog(r[valid_pred], rho_pred[valid_pred], "r--", lw=2, label="Pi theorem")
        ax.set_xlabel("R (kpc)")
        ax.set_ylabel("ρ_DM (M_sun / m^3)")

        # Overlay best-fit NFW / Burkert profiles from deep_profile_analysis
        if profiles_df is not None and gid in profiles_df["ID"].values:
            gp = profiles_df[profiles_df["ID"] == gid].iloc[0]
            r_fit = np.logspace(np.log10(r.min() * 0.5), np.log10(r.max() * 2), 100)
            try:
                if "NFW_rho0" in gp and pd.notna(gp["NFW_rho0"]):
                    v_nfw = nfw_vcirc(r_fit, gp["NFW_rho0"], gp["NFW_rs"])
                    M_nfw = enclosed_mass(r_fit, v_nfw)
                    rho_nfw = dm_density(r_fit, M_nfw)
                    ax.loglog(r_fit, rho_nfw, "b-", lw=1, alpha=0.7, label="NFW fit")
                if "Burkert_rho0" in gp and pd.notna(gp["Burkert_rho0"]):
                    v_burk = burkert_vcirc(r_fit, gp["Burkert_rho0"], gp["Burkert_r0"])
                    M_burk = enclosed_mass(r_fit, v_burk)
                    rho_burk = dm_density(r_fit, M_burk)
                    ax.loglog(r_fit, rho_burk, "g-", lw=1, alpha=0.7, label="Burkert fit")
            except Exception:
                pass
            ax.legend(fontsize=7)

    plt.tight_layout()
    path = FIGURES_DIR / "fig4_dm_from_pi.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  Saved: {path}")
    plt.close()


def plot_summary(gal_results, profiles_df):
    """Plot per-galaxy R² histogram and global V_DM scatter plot.

    Parameters
    ----------
    gal_results : dict
        Output of :func:`analyze_galaxy` keyed by galaxy ID.
    profiles_df : pd.DataFrame or None
        Unused; kept for uniform calling convention.

    Returns
    -------
    dict
        ``{"median_r2": float, "mean_r2": float, "n_galaxies": int}``.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    # Compute per-galaxy R² between predicted and true V_DM
    r2_vals = []
    for gid, gal in gal_results.items():
        true = np.array(gal["Vdm_true"])
        pred = np.array(gal["Vdm_pred"])
        valid = (true > 0) & (pred > 0) & np.isfinite(true) & np.isfinite(pred)
        if valid.sum() < 3:  # too few points for meaningful R²
            continue
        ss_res = np.sum((true[valid] - pred[valid]) ** 2)
        ss_tot = np.sum((true[valid] - np.mean(true[valid])) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
        r2_vals.append({"id": gid, "r2": r2})

    r2_vals = sorted(r2_vals, key=lambda x: -x["r2"])

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # R² distribution
    ax = axes[0]
    r2_arr = np.array([v["r2"] for v in r2_vals])
    ax.hist(r2_arr, bins=20, color="steelblue", edgecolor="white")
    ax.axvline(np.median(r2_arr), color="red", ls="--", lw=2,
               label=f"Median R² = {np.median(r2_arr):.3f}")
    ax.axvline(np.mean(r2_arr), color="orange", ls=":", lw=2,
               label=f"Mean R² = {np.mean(r2_arr):.3f}")
    ax.set_xlabel("R² (predicted vs true V_DM)")
    ax.set_ylabel("Number of galaxies")
    ax.legend()

    # Global V_DM scatter plot with 1:1 line
    ax = axes[1]
    all_true = []
    all_pred = []
    for gal in gal_results.values():
        all_true.extend(gal["Vdm_true"])
        all_pred.extend(gal["Vdm_pred"])
    all_true = np.array(all_true)
    all_pred = np.array(all_pred)
    valid = (all_true > 0) & (all_pred > 0) & np.isfinite(all_true) & np.isfinite(all_pred)
    ax.scatter(all_true[valid], all_pred[valid], alpha=0.3, s=2, c="steelblue")
    lims = [0, max(all_true[valid].max(), all_pred[valid].max())]
    ax.plot(lims, lims, "r--", lw=1)
    ax.set_xlabel("True V_DM (km/s)")
    ax.set_ylabel("Predicted V_DM (km/s)")
    ax.set_xlim(lims)
    ax.set_ylim(lims)

    plt.tight_layout()
    path = FIGURES_DIR / "fig5_dm_from_pi_summary.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  Saved: {path}")
    plt.close()

    return {"median_r2": float(np.median(r2_arr)), "mean_r2": float(np.mean(r2_arr)),
            "n_galaxies": len(r2_vals)}


def plot_mass_comparison(gal_results):
    """Plot enclosed DM mass profiles and V_DM prediction ratio.

    Left panel: M_DM(<R) for the first 15 galaxies (predicted in red,
    true in black).  Right panel: V_DM_pred / V_DM_true on log-radius axes.

    Parameters
    ----------
    gal_results : dict
        Output of :func:`analyze_galaxy` keyed by galaxy ID.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    ax = axes[0]
    for gid, gal in list(gal_results.items())[:15]:
        r = np.array(gal["r"])
        M_pred = np.array(gal["Mdm_pred"])
        M_true = np.array(gal["Mdm_true"])
        valid = (M_pred > 0) & (M_true > 0)
        if valid.sum() < 3:
            continue
        ax.loglog(r[valid], M_pred[valid], "r-", lw=1, alpha=0.5)
        ax.loglog(r[valid], M_true[valid], "k--", lw=1, alpha=0.5)
    ax.set_xlabel("R (kpc)")
    ax.set_ylabel("M_DM(<R) (M_sun)")
    ax.set_title("Enclosed DM Mass (red=predicted, black=true)")

    ax = axes[1]
    for gid, gal in list(gal_results.items())[:15]:
        r = np.array(gal["r"])
        M_pred = np.array(gal["Mdm_pred"])
        ratio = np.array(gal["Vdm_pred"]) / np.maximum(np.array(gal["Vdm_true"]), 1)  # floor at 1 km/s
        valid = (r > 0) & np.isfinite(ratio) & (ratio > 0)
        if valid.sum() < 3:
            continue
        ax.semilogx(r[valid], ratio[valid], "o-", ms=3, lw=1, alpha=0.5)
    ax.axhline(1.0, color="gray", ls="--", lw=1)
    ax.set_xlabel("R (kpc)")
    ax.set_ylabel("V_DM_pred / V_DM_true")
    ax.set_title("Prediction Ratio")
    ax.set_ylim(0, 3)

    plt.tight_layout()
    path = FIGURES_DIR / "fig6_dm_mass_comparison.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  Saved: {path}")
    plt.close()


# -----------------------------------------------------------
# Main
# -----------------------------------------------------------

def main():
    """Run the full DM-from-Pi prediction pipeline for all SPARC galaxies.

    Loads SPARC mass models, predicts V_DM via the inverted universal
    function, computes ρ_DM via the spherical Jeans equation, generates
    three publication figures, and writes ``dm_halo_from_pi_results.json``
    to the output directory.
    """
    print("=" * 70)
    print("DM Halo Prediction from Universal Function")
    print(f"  Pi1 = {A_PI} * Pi2^{ALPHA_PI}")
    print("=" * 70)

    profiles_df = load_deep_profiles()

    # Load SPARC data
    mass_path = PROJECT_ROOT / "data" / "sparc" / "MassModels_Lelli2016c.mrt"
    df = parse_mass_models(str(mass_path))
    df = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)

    # Valid DM points
    mask = df["Vdm"].notna() & (df["Vdm"] > 0)
    df = df[mask].copy()

    galaxy_ids = df["ID"].unique()
    print(f"\nAnalyzing {len(galaxy_ids)} galaxies...")

    gal_results = {}
    for gal_id in galaxy_ids:
        gal_data = df[df["ID"] == gal_id]
        try:
            result = analyze_galaxy(gal_id, gal_data, profiles_df)
            gal_results[gal_id] = result
        except Exception as e:
            # Catch per-galaxy failures so one bad galaxy doesn't abort the whole run
            print(f"  Skipping {gal_id}: {e}")

    print(f"  Successfully analyzed {len(gal_results)} galaxies")

    # Summary statistics
    all_r2 = []
    all_true = []
    all_pred = []
    for gal in gal_results.values():
        true = np.array(gal["Vdm_true"])
        pred = np.array(gal["Vdm_pred"])
        valid = (true > 0) & (pred > 0) & np.isfinite(true) & np.isfinite(pred)
        if valid.sum() < 3:
            continue
        ss_res = np.sum((true[valid] - pred[valid]) ** 2)
        ss_tot = np.sum((true[valid] - np.mean(true[valid])) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else -np.inf
        all_r2.append(r2)
        all_true.extend(true[valid].tolist())
        all_pred.extend(pred[valid].tolist())

    all_true = np.array(all_true)
    all_pred = np.array(all_pred)
    r2_global = 1 - np.sum((all_true - all_pred) ** 2) / np.sum((all_true - np.mean(all_true)) ** 2)

    print(f"\n  Per-galaxy R²: median={np.median(all_r2):.3f}, mean={np.mean(all_r2):.3f}")
    print(f"  Global R² (all points): {r2_global:.4f}")
    print(f"  Galaxies with R² > 0.5: {np.sum(np.array(all_r2) > 0.5)}/{len(all_r2)}")

    # Figures
    print("\nGenerating figures...")
    plot_galaxy_comparison(gal_results, profiles_df, n_repr=6)
    summary = plot_summary(gal_results, profiles_df)
    plot_mass_comparison(gal_results)

    # Save results
    results = {
        "metadata": {
            "universal_function": f"Pi1 = {A_PI} * Pi2^{ALPHA_PI}",
            "a0": A0,
            "n_galaxies": len(gal_results),
        },
        "global_r2": float(r2_global),
        "per_galaxy_r2": {
            "median": float(np.median(all_r2)),
            "mean": float(np.mean(all_r2)),
            "n_above_0.5": int(np.sum(np.array(all_r2) > 0.5)),
        },
        "galaxies": gal_results,
    }

    output_path = OUTPUT_DIR / "dm_halo_from_pi_results.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, default=str)  # default=str handles numpy types
    print(f"\n  Results saved: {output_path}")
    print("=" * 70)

    return results


if __name__ == "__main__":
    main()
