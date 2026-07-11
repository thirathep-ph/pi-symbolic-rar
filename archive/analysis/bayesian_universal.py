"""
Bayesian Analysis of the Universal Function (SPARC RAR)
======================================================
Universal function:
    Pi1 = A * Pi2^(-alpha) * (1 + Pi2^beta)^gamma
where:
    Pi1 = V_DM / V_baryon
    Pi2 = g_bar / a0

This script:
  1. Loads SPARC data via src.data.load_sparc
  2. Computes Pi1, Pi2; bins by Pi2 (30 log-spaced bins)
  3. Runs MCMC (emcee if available, else manual Metropolis-Hastings)
     to sample the posterior of (A, alpha, beta, gamma)
  4. Uses a Gaussian likelihood with data uncertainty = std(Pi1) per bin
  5. Uniform priors:
       A    in [0.1, 5]
       alpha in [-1, 1]
       beta  in [0, 10]
       gamma in [-3, 3]
  6. Reports posterior mean, std, 95% credible intervals
  7. Computes BIC-based model comparison:
       - Power law  (2 params): Pi1 = A * Pi2^alpha
       - Generalized (4 params): Pi1 = A * Pi2^(-alpha) * (1 + Pi2^beta)^gamma
  8. Saves results to output/bayesian_universal_results.json
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------
# Path setup – make sure `src.*` is importable
# ------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent  # d:/pysr_sparc
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.load_sparc import parse_mass_models, compute_derived_quantities  # noqa: E402

# ------------------------------------------------------------------
# Constants
# ------------------------------------------------------------------
A0 = 1.2e-10  # MOND acceleration scale, m/s^2

# Priors (uniform)
PRIOR_A = (0.1, 5.0)
PRIOR_ALPHA = (-1.0, 1.0)
PRIOR_BETA = (0.0, 10.0)
PRIOR_GAMMA = (-3.0, 3.0)

# MCMC settings
N_BINS = 30
N_STEPS = 50_000
BURNIN = 10_000
N_WALKERS = 32  # used only if emcee is available

# ------------------------------------------------------------------
# Try to import emcee
# ------------------------------------------------------------------
try:
    import emcee  # type: ignore

    HAS_EMCEE = True
except ImportError:
    HAS_EMCEE = False


# ==================================================================
# 1. Data loading & binning
# ==================================================================

def load_and_bin(
    n_bins: int = N_BINS,
    ml_disk: float = 0.47,
    ml_bul: float = 1.04,
) -> dict:
    """Load SPARC data, compute Pi1/Pi2, bin by Pi2.

    Returns a dict with:
        Pi2_c, Pi1_m, Pi1_s, counts, n_raw
    """
    data_path = PROJECT_ROOT / "data" / "sparc" / "MassModels_Lelli2016c.mrt"
    print(f"  Loading: {data_path}")
    df = parse_mass_models(str(data_path))
    df_ml = compute_derived_quantities(df, ml_disk=ml_disk, ml_bul=ml_bul)

    # Keep valid DM points
    mask = df_ml["Vdm"].notna() & (df_ml["Vdm"] > 0)
    dm = df_ml[mask]

    Vdm = dm["Vdm"].values
    Vb = dm["Vbar"].values
    g_bar = dm["g_bar"].values

    Pi1 = Vdm / (Vb + 1e-30)
    Pi2 = g_bar / A0

    valid = (
        np.isfinite(Pi1)
        & np.isfinite(Pi2)
        & (Pi1 > 0)
        & (Pi2 > 0)
        & (Pi1 < 50)
    )
    Pi1 = Pi1[valid]
    Pi2 = Pi2[valid]

    # Log-spaced bins
    lo = max(Pi2.min(), 1e-4)
    hi = Pi2.max()
    edges = np.logspace(np.log10(lo), np.log10(hi), n_bins + 1)

    centres, means, stds, counts = [], [], [], []
    for i in range(n_bins):
        m = (Pi2 >= edges[i]) & (Pi2 < edges[i + 1])
        if m.sum() < 3:
            continue
        centres.append(np.sqrt(edges[i] * edges[i + 1]))
        means.append(np.mean(Pi1[m]))
        stds.append(max(np.std(Pi1[m]), 1e-6))  # floor to avoid zero
        counts.append(int(m.sum()))

    print(f"  Raw points: {len(Pi1)}   Bins used: {len(centres)}")

    return {
        "Pi2_c": np.array(centres),
        "Pi1_m": np.array(means),
        "Pi1_s": np.array(stds),
        "counts": np.array(counts),
        "n_raw": int(len(Pi1)),
    }


# ==================================================================
# 2. Model functions
# ==================================================================

def model_generalized(Pi2, A, alpha, beta, gamma):
    """Pi1 = A * Pi2^(-alpha) * (1 + Pi2^beta)^gamma"""
    return A * Pi2 ** (-alpha) * (1.0 + Pi2 ** beta) ** gamma


def model_power_law(Pi2, A, alpha):
    """Pi1 = A * Pi2^alpha"""
    return A * Pi2 ** alpha


# ==================================================================
# 3. Log-posterior helpers
# ==================================================================

def _log_prior_generalized(theta):
    A, alpha, beta, gamma = theta
    if not (PRIOR_A[0] <= A <= PRIOR_A[1]):
        return -np.inf
    if not (PRIOR_ALPHA[0] <= alpha <= PRIOR_ALPHA[1]):
        return -np.inf
    if not (PRIOR_BETA[0] <= beta <= PRIOR_BETA[1]):
        return -np.inf
    if not (PRIOR_GAMMA[0] <= gamma <= PRIOR_GAMMA[1]):
        return -np.inf
    return 0.0


def _log_prior_power_law(theta):
    A, alpha = theta
    if not (PRIOR_A[0] <= A <= PRIOR_A[1]):
        return -np.inf
    if not (PRIOR_ALPHA[0] <= alpha <= PRIOR_ALPHA[1]):
        return -np.inf
    return 0.0


def _log_likelihood(y_obs, y_pred, sigma):
    return -0.5 * np.sum(
        (y_obs - y_pred) ** 2 / sigma ** 2 + np.log(2 * np.pi * sigma ** 2)
    )


def log_posterior_generalized(theta, Pi2_c, Pi1_m, Pi1_s):
    lp = _log_prior_generalized(theta)
    if not np.isfinite(lp):
        return -np.inf
    A, alpha, beta, gamma = theta
    y_pred = model_generalized(Pi2_c, A, alpha, beta, gamma)
    if not np.all(np.isfinite(y_pred)):
        return -np.inf
    return lp + _log_likelihood(Pi1_m, y_pred, Pi1_s)


def log_posterior_power_law(theta, Pi2_c, Pi1_m, Pi1_s):
    lp = _log_prior_power_law(theta)
    if not np.isfinite(lp):
        return -np.inf
    A, alpha = theta
    y_pred = model_power_law(Pi2_c, A, alpha)
    if not np.all(np.isfinite(y_pred)):
        return -np.inf
    return lp + _log_likelihood(Pi1_m, y_pred, Pi1_s)


# ==================================================================
# 4. MCMC samplers
# ==================================================================

def run_emcee(log_posterior, x0, n_walkers, n_steps, burnin, extra_args):
    """Run emcee sampler."""
    ndim = len(x0)
    # Spread walkers slightly around x0
    rng = np.random.default_rng(42)
    pos = np.array(x0)[None, :] + rng.normal(0, 1e-3, size=(n_walkers, ndim))

    sampler = emcee.EnsembleSampler(n_walkers, ndim, log_posterior, args=extra_args)
    print(f"  Running emcee: {n_walkers} walkers, {n_steps} steps ...")
    sampler.run_mcmc(pos, n_steps, progress=True)

    chain = sampler.get_chain(flat=True, discard=burnin)
    return chain


def run_metropolis(log_posterior, x0, n_steps, burnin, step_sizes, extra_args):
    """Manual Metropolis-Hastings."""
    x0 = np.asarray(x0, dtype=float)
    ndim = len(x0)
    step_sizes = np.asarray(step_sizes, dtype=float)
    rng = np.random.default_rng(123)

    chain = np.zeros((n_steps, ndim))
    current = x0.copy()
    current_lp = log_posterior(current, *extra_args)
    accepted = 0

    print(f"  Running Metropolis-Hastings: {n_steps} steps ...")
    for i in range(n_steps):
        proposal = current + rng.normal(0, 1, ndim) * step_sizes
        proposal_lp = log_posterior(proposal, *extra_args)
        if np.log(rng.random()) < proposal_lp - current_lp:
            current = proposal
            current_lp = proposal_lp
            accepted += 1
        chain[i] = current
        if (i + 1) % 10000 == 0:
            print(f"    step {i+1}/{n_steps}  accept={accepted/(i+1):.3f}")

    return chain[burnin:]


# ==================================================================
# 5. Posterior summary helper
# ==================================================================

def summarize(chain, names):
    mean = np.mean(chain, axis=0)
    std = np.std(chain, axis=0)
    ci_95 = np.percentile(chain, [2.5, 97.5], axis=0)
    return {
        "names": list(names),
        "mean": mean.tolist(),
        "std": std.tolist(),
        "ci_95_lower": ci_95[0].tolist(),
        "ci_95_upper": ci_95[1].tolist(),
    }


# ==================================================================
# 6. BIC helper
# ==================================================================

def compute_bic(log_like_max, n_params, n_data):
    """BIC = -2 * logL_max + k * ln(n)"""
    return -2.0 * log_like_max + n_params * np.log(n_data)


# ==================================================================
# 7. Main
# ==================================================================

def main():
    print("=" * 65)
    print("  Bayesian Analysis of the Universal Function (SPARC)")
    print("=" * 65)

    # ------------------------------------------------------------------
    # Load & bin
    # ------------------------------------------------------------------
    print("\n[1/5] Loading and binning SPARC data ...")
    binned = load_and_bin()
    Pi2_c = binned["Pi2_c"]
    Pi1_m = binned["Pi1_m"]
    Pi1_s = binned["Pi1_s"]
    n_bins = len(Pi2_c)

    # ------------------------------------------------------------------
    # Fit generalized model (4 params)
    # ------------------------------------------------------------------
    print("\n[2/5] Fitting GENERALIZED model (4 params) ...")
    extra_args_gen = (Pi2_c, Pi1_m, Pi1_s)
    if HAS_EMCEE:
        print("  Using emcee (detected).")
        chain_gen = run_emcee(
            log_posterior_generalized,
            [1.0, 0.25, 1.0, -0.5],
            N_WALKERS,
            N_STEPS,
            BURNIN,
            extra_args_gen,
        )
    else:
        print("  emcee not found - using Metropolis-Hastings.")
        chain_gen = run_metropolis(
            log_posterior_generalized,
            [1.0, 0.25, 1.0, -0.5],
            N_STEPS,
            BURNIN,
            [0.05, 0.05, 0.3, 0.15],
            extra_args_gen,
        )

    post_gen = summarize(chain_gen, ["A", "alpha", "beta", "gamma"])
    print("\n  Generalized posterior summary:")
    for i, name in enumerate(post_gen["names"]):
        print(
            f"    {name:6s} = {post_gen['mean'][i]:+.4f} "
            f"+/- {post_gen['std'][i]:.4f}   "
            f"95% CI: [{post_gen['ci_95_lower'][i]:+.4f}, "
            f"{post_gen['ci_95_upper'][i]:+.4f}]"
        )

    # ------------------------------------------------------------------
    # Fit power-law model (2 params)
    # ------------------------------------------------------------------
    print("\n[3/5] Fitting POWER-LAW model (2 params) ...")
    extra_args_pl = (Pi2_c, Pi1_m, Pi1_s)
    if HAS_EMCEE:
        chain_pl = run_emcee(
            log_posterior_power_law,
            [1.0, 0.5],
            N_WALKERS,
            N_STEPS,
            BURNIN,
            extra_args_pl,
        )
    else:
        chain_pl = run_metropolis(
            log_posterior_power_law,
            [1.0, 0.5],
            N_STEPS,
            BURNIN,
            [0.05, 0.05],
            extra_args_pl,
        )

    post_pl = summarize(chain_pl, ["A", "alpha"])
    print("\n  Power-law posterior summary:")
    for i, name in enumerate(post_pl["names"]):
        print(
            f"    {name:6s} = {post_pl['mean'][i]:+.4f} "
            f"+/- {post_pl['std'][i]:.4f}   "
            f"95% CI: [{post_pl['ci_95_lower'][i]:+.4f}, "
            f"{post_pl['ci_95_upper'][i]:+.4f}]"
        )

    # ------------------------------------------------------------------
    # BIC model comparison
    # ------------------------------------------------------------------
    print("\n[4/5] Bayesian model comparison (BIC) ...")

    # Evaluate log-likelihood at posterior mean for each model
    A_g, al_g, be_g, ga_g = post_gen["mean"]
    y_pred_gen = model_generalized(Pi2_c, A_g, al_g, be_g, ga_g)
    logL_gen = _log_likelihood(Pi1_m, y_pred_gen, Pi1_s)

    A_pl, al_pl = post_pl["mean"]
    y_pred_pl = model_power_law(Pi2_c, A_pl, al_pl)
    logL_pl = _log_likelihood(Pi1_m, y_pred_pl, Pi1_s)

    bic_gen = compute_bic(logL_gen, 4, n_bins)
    bic_pl = compute_bic(logL_pl, 2, n_bins)

    # Bayes factor (approx): ln(BF_12) ~ -0.5 * (BIC_1 - BIC_2)
    delta_bic = bic_gen - bic_pl  # positive => power-law better
    ln_bf = -0.5 * delta_bic
    bf = np.exp(ln_bf)

    if bic_gen < bic_pl:
        best = "generalized"
    else:
        best = "power_law"

    # Interpret evidence (Kass & Raftery 1995)
    abs_dbic = abs(delta_bic)
    if abs_dbic < 2:
        interpret = "Not worth more than a bare mention"
    elif abs_dbic < 6:
        interpret = "Positive evidence"
    elif abs_dbic < 10:
        interpret = "Strong evidence"
    else:
        interpret = "Very strong evidence"

    print(f"  BIC (generalized) = {bic_gen:.2f}")
    print(f"  BIC (power-law)   = {bic_pl:.2f}")
    print(f"  Delta BIC (gen - pl) = {delta_bic:+.2f}")
    print(f"  ln(BF) = {ln_bf:+.2f}   BF = {bf:.4e}")
    print(f"  Best model: {best}")
    print(f"  Evidence: {interpret}")

    # ------------------------------------------------------------------
    # Save results
    # ------------------------------------------------------------------
    print("\n[5/5] Saving results ...")
    output_path = PROJECT_ROOT / "output" / "bayesian_universal_results.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    results = {
        "metadata": {
            "a0": A0,
            "n_raw_points": binned["n_raw"],
            "n_bins": n_bins,
            "n_steps_mcmc": N_STEPS,
            "burnin": BURNIN,
            "sampler": "emcee" if HAS_EMCEE else "metropolis_hastings",
            "priors": {
                "A": list(PRIOR_A),
                "alpha": list(PRIOR_ALPHA),
                "beta": list(PRIOR_BETA),
                "gamma": list(PRIOR_GAMMA),
            },
        },
        "binned_data": {
            "Pi2_center": Pi2_c.tolist(),
            "Pi1_mean": Pi1_m.tolist(),
            "Pi1_std": Pi1_s.tolist(),
            "counts": binned["counts"].tolist(),
        },
        "generalized": {
            "n_params": 4,
            "posterior": post_gen,
            "log_likelihood_at_mean": float(logL_gen),
            "bic": float(bic_gen),
        },
        "power_law": {
            "n_params": 2,
            "posterior": post_pl,
            "log_likelihood_at_mean": float(logL_pl),
            "bic": float(bic_pl),
        },
        "model_comparison": {
            "bic_generalized": float(bic_gen),
            "bic_power_law": float(bic_pl),
            "delta_bic_gen_minus_pl": float(delta_bic),
            "ln_bayes_factor": float(ln_bf),
            "bayes_factor": float(bf),
            "best_model": best,
            "evidence_strength": interpret,
        },
    }

    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, default=str)

    print(f"  Saved to: {output_path}")
    print("=" * 65)
    print("  Done.")
    print("=" * 65)


if __name__ == "__main__":
    main()
