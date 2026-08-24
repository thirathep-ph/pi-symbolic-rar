"""
Per-Galaxy Bayesian M/L Optimization
=====================================
Bayesian MCMC estimation of M/L_disk and M/L_bul for each SPARC galaxy
using NumPyro (JAX-backed HMC).

Output: posterior distributions per galaxy, combined results JSON.
"""

import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

warnings.filterwarnings("ignore")

# --quick: reduced MCMC for sanity runs
_QUICK = "--quick" in sys.argv or os.environ.get("REPRO_QUICK") == "1"

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from src.data.load_sparc import parse_mass_models, compute_derived_quantities

DATA_PATH = PROJECT_ROOT / "data" / "sparc" / "MassModels_Lelli2016c.mrt"
OUTPUT_DIR = PROJECT_ROOT / "output"

try:
    import jax
    import jax.numpy as jnp
    import numpyro
    import numpyro.distributions as dist
    from numpyro.infer import MCMC, NUTS
    HAS_NUMPYRO = True
except ImportError:
    HAS_NUMPYRO = False

A0 = 1.2e-10


def fit_rar_exponent(g_bar, g_obs):
    mask = (g_bar > 0) & (g_obs > 0)
    if mask.sum() < 5:
        return np.nan, np.nan
    log_gb = np.log10(g_bar[mask])
    log_go = np.log10(g_obs[mask])
    A = np.vstack([log_gb, np.ones_like(log_gb)]).T
    coeffs, _, _, _ = np.linalg.lstsq(A, log_go, rcond=None)
    return coeffs[0], coeffs[1]


def model_ml(g_bar_obs, g_obs_obs, n_data):
    ml_disk = numpyro.sample(
        "ml_disk", dist.LogNormal(jnp.log(jnp.array(0.5)), jnp.array(0.5))
    )
    ml_bul = numpyro.sample(
        "ml_bul", dist.LogNormal(jnp.log(jnp.array(1.0)), jnp.array(0.5))
    )
    alpha = numpyro.sample("alpha", dist.Normal(jnp.array(0.66), jnp.array(0.1)))
    intercept = numpyro.sample("intercept", dist.Normal(jnp.array(-3.1), jnp.array(0.2)))
    sigma = numpyro.sample("sigma", dist.HalfNormal(jnp.array(0.2)))

    Vgas = g_bar_obs[:, 0]
    Vdisk = g_bar_obs[:, 1]
    Vbul = g_bar_obs[:, 2]
    R = g_bar_obs[:, 3]

    Vbar = jnp.sqrt(Vgas ** 2 + ml_disk * Vdisk ** 2 + ml_bul * Vbul ** 2)
    g_bar_new = (Vbar * 1000.0) ** 2 / (R * 3.08567758128e19)

    log_g_bar = jnp.log10(jnp.maximum(g_bar_new, 1e-15))
    log_g_obs = jnp.log10(jnp.maximum(g_obs_obs, 1e-15))

    mu = alpha * log_g_bar + intercept
    numpyro.sample("obs", dist.Normal(mu, sigma), obs=log_g_obs)


def run_bayesian_ml():
    if not HAS_NUMPYRO:
        print("NumPyro not installed. Install with: pip install numpyro")
        return

    print("=" * 60)
    print("Per-Galaxy Bayesian M/L Optimization")
    print("=" * 60)

    df = parse_mass_models(str(DATA_PATH))
    df = compute_derived_quantities(df, ml_disk=1.0, ml_bul=1.0)

    results = {}
    galaxy_ids = df["ID"].unique()
    total = len(galaxy_ids)
    print(f"\nTotal galaxies: {total}")

    n_galaxies_run = 0
    n_galaxies_skipped = 0

    for idx, gal_id in enumerate(galaxy_ids):
        gal_data = df[df["ID"] == gal_id].copy()
        n_points = len(gal_data)

        if n_points < 10:
            print(f"  [{idx+1}/{total}] {gal_id}: skipped ({n_points} pts)")
            n_galaxies_skipped += 1
            continue

        mask = (
            (gal_data["Vgas"].notna())
            & (gal_data["Vdisk"].notna())
            & (gal_data["Vbul"].notna())
            & (gal_data["R"].notna())
            & (gal_data["g_obs"].notna())
            & (gal_data["g_obs"] > 0)
        )
        gal_data = gal_data[mask]
        if len(gal_data) < 10:
            print(f"  [{idx+1}/{total}] {gal_id}: skipped after filtering ({len(gal_data)} pts)")
            n_galaxies_skipped += 1
            continue

        Vgas = gal_data["Vgas"].values.astype(np.float64)
        Vdisk = gal_data["Vdisk"].values.astype(np.float64)
        Vbul = gal_data["Vbul"].values.astype(np.float64)
        R = gal_data["R"].values.astype(np.float64)
        g_obs = gal_data["g_obs"].values.astype(np.float64)

        g_bar_obs = np.column_stack([Vgas, Vdisk, Vbul, R])

        kernel = NUTS(model_ml)
        mcmc = MCMC(
            kernel,
            num_warmup=100 if _QUICK else 500,
            num_samples=200 if _QUICK else 1000,
            num_chains=1,
            progress_bar=False,
        )
        try:
            mcmc.run(
                jax.random.PRNGKey(42 + idx),
                g_bar_obs=jnp.array(g_bar_obs),
                g_obs_obs=jnp.array(g_obs),
                n_data=len(gal_data),
            )
        except Exception as e:
            print(f"  [{idx+1}/{total}] {gal_id}: MCMC failed - {e}")
            n_galaxies_skipped += 1
            continue

        samples = mcmc.get_samples()
        ml_disk_samples = np.array(samples["ml_disk"])
        ml_bul_samples = np.array(samples["ml_bul"])
        alpha_samples = np.array(samples["alpha"])
        sigma_samples = np.array(samples["sigma"])

        ml_disk_mean = float(np.mean(ml_disk_samples))
        ml_disk_std = float(np.std(ml_disk_samples))
        ml_bul_mean = float(np.mean(ml_bul_samples))
        ml_bul_std = float(np.std(ml_bul_samples))

        gal_results = {
            "n_points": int(len(gal_data)),
            "ml_disk": {
                "mean": ml_disk_mean,
                "std": ml_disk_std,
                "q16": float(np.percentile(ml_disk_samples, 16)),
                "q84": float(np.percentile(ml_disk_samples, 84)),
            },
            "ml_bul": {
                "mean": ml_bul_mean,
                "std": ml_bul_std,
                "q16": float(np.percentile(ml_bul_samples, 16)),
                "q84": float(np.percentile(ml_bul_samples, 84)),
            },
            "alpha": {
                "mean": float(np.mean(alpha_samples)),
                "std": float(np.std(alpha_samples)),
            },
            "sigma": {
                "mean": float(np.mean(sigma_samples)),
                "std": float(np.std(sigma_samples)),
            },
        }
        results[gal_id] = gal_results
        n_galaxies_run += 1

        print(
            f"  [{idx+1}/{total}] {gal_id}: "
            f"Y_d={ml_disk_mean:.3f}+-{ml_disk_std:.3f}, "
            f"Y_b={ml_bul_mean:.3f}+-{ml_bul_std:.3f}, "
            f"alpha={gal_results['alpha']['mean']:.3f}+-{gal_results['alpha']['std']:.3f}"
        )

    summary = {
        "n_galaxies_total": int(total),
        "n_galaxies_run": n_galaxies_run,
        "n_galaxies_skipped": n_galaxies_skipped,
    }

    if n_galaxies_run > 0:
        ml_disk_means = [results[g]["ml_disk"]["mean"] for g in results]
        ml_disk_stds = [results[g]["ml_disk"]["std"] for g in results]
        ml_bul_means = [results[g]["ml_bul"]["mean"] for g in results]
        ml_bul_stds = [results[g]["ml_bul"]["std"] for g in results]

        summary["ml_disk_global"] = {
            "mean": float(np.mean(ml_disk_means)),
            "std": float(np.std(ml_disk_means)),
            "mean_uncertainty": float(np.mean(ml_disk_stds)),
        }
        summary["ml_bul_global"] = {
            "mean": float(np.mean(ml_bul_means)),
            "std": float(np.std(ml_bul_means)),
            "mean_uncertainty": float(np.mean(ml_bul_stds)),
        }

    output = {"summary": summary, "galaxies": results}

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "bayesian_ml_results.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to {out_path}")
    print(f"Galaxies processed: {n_galaxies_run}, skipped: {n_galaxies_skipped}")

    print("\nGlobal summary:")
    if "ml_disk_global" in summary:
        print(f"  M/L_disk: {summary['ml_disk_global']['mean']:.3f} +- {summary['ml_disk_global']['std']:.3f}")
        print(f"  M/L_bul:  {summary['ml_bul_global']['mean']:.3f} +- {summary['ml_bul_global']['std']:.3f}")
        print(f"  Mean uncertainty on M/L_disk: {summary['ml_disk_global']['mean_uncertainty']:.3f}")
        print(f"  Mean uncertainty on M/L_bul:  {summary['ml_bul_global']['mean_uncertainty']:.3f}")

    print("=" * 60)


if __name__ == "__main__":
    run_bayesian_ml()
