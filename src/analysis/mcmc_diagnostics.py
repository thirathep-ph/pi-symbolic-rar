"""
MCMC Convergence Diagnostics for Bayesian Universal Function
============================================================
Computes Gelman-Rubin R-hat and ESS for the Bayesian MCMC chain.

Samplers (auto-selected by priority):
  1. emcee (CPU, ensemble sampler) – best for this low-dimensional problem
  2. Manual Metropolis-Hastings (fallback)

Saves diagnostics to output/mcmc_diagnostics.json
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.load_sparc import parse_mass_models, compute_derived_quantities

# Try emcee
try:
    import emcee
    HAS_EMCEE = True
except ImportError:
    HAS_EMCEE = False

# Constants
A0 = 1.2e-10
PRIOR_A = (0.1, 5.0)
PRIOR_ALPHA = (-1.0, 1.0)
PRIOR_BETA = (0.0, 10.0)
PRIOR_GAMMA = (-3.0, 3.0)
N_BINS = 25
N_STEPS = 20000
BURNIN = 5000
N_WALKERS = 32
R_HAT_THRESHOLD = 1.05
ESS_THRESHOLD = 1000


def load_and_bin(n_bins=N_BINS):
    """Load SPARC data and bin by Pi2."""
    data_path = PROJECT_ROOT / "data" / "sparc" / "MassModels_Lelli2016c.mrt"
    print(f"  Loading: {data_path}")
    df = parse_mass_models(str(data_path))
    df_ml = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)
    mask = df_ml["Vdm"].notna() & (df_ml["Vdm"] > 0)
    dm = df_ml[mask]
    Vdm = dm["Vdm"].values
    Vb = dm["Vbar"].values
    g_bar = dm["g_bar"].values
    Pi1 = Vdm / (Vb + 1e-30)
    Pi2 = g_bar / A0
    valid = np.isfinite(Pi1) & np.isfinite(Pi2) & (Pi1 > 0) & (Pi2 > 0) & (Pi1 < 50)
    Pi1, Pi2 = Pi1[valid], Pi2[valid]
    lo, hi = max(Pi2.min(), 1e-4), Pi2.max()
    edges = np.logspace(np.log10(lo), np.log10(hi), n_bins + 1)
    centres, means, stds, counts = [], [], [], []
    for i in range(n_bins):
        m = (Pi2 >= edges[i]) & (Pi2 < edges[i + 1])
        if m.sum() < 3:
            continue
        centres.append(np.sqrt(edges[i] * edges[i + 1]))
        means.append(np.mean(Pi1[m]))
        stds.append(max(np.std(Pi1[m]), 1e-6))
        counts.append(int(m.sum()))
    print(f"  Raw points: {len(Pi1)}   Bins used: {len(centres)}")
    return {
        "Pi2_c": np.array(centres),
        "Pi1_m": np.array(means),
        "Pi1_s": np.array(stds),
        "counts": np.array(counts),
        "n_raw": int(len(Pi1)),
    }


def model_generalized(Pi2, A, alpha, beta, gamma):
    """Pi1 = A * Pi2^(-alpha) * (1 + Pi2^beta)^gamma"""
    return A * Pi2 ** (-alpha) * (1.0 + Pi2 ** beta) ** gamma


def log_prior(theta):
    """Uniform priors."""
    A, alpha, beta, gamma = theta
    if not (PRIOR_A[0] <= A <= PRIOR_A[1]): return -np.inf
    if not (PRIOR_ALPHA[0] <= alpha <= PRIOR_ALPHA[1]): return -np.inf
    if not (PRIOR_BETA[0] <= beta <= PRIOR_BETA[1]): return -np.inf
    if not (PRIOR_GAMMA[0] <= gamma <= PRIOR_GAMMA[1]): return -np.inf
    return 0.0


def log_likelihood(y_obs, y_pred, sigma):
    """Gaussian log-likelihood."""
    return -0.5 * np.sum((y_obs - y_pred) ** 2 / sigma ** 2 + np.log(2 * np.pi * sigma ** 2))


def log_posterior(theta, Pi2_c, Pi1_m, Pi1_s):
    """Log-posterior = log-prior + log-likelihood."""
    lp = log_prior(theta)
    if not np.isfinite(lp): return -np.inf
    A, alpha, beta, gamma = theta
    y_pred = model_generalized(Pi2_c, A, alpha, beta, gamma)
    if not np.all(np.isfinite(y_pred)): return -np.inf
    return lp + log_likelihood(Pi1_m, y_pred, Pi1_s)


# ==================================================================
# Samplers
# ==================================================================

def run_emcee(log_post, x0, n_walkers, n_steps, burnin, extra_args):
    """Ensemble sampler – excellent mixing for low-dimensional problems."""
    ndim = len(x0)
    rng = np.random.default_rng(42)
    pos = np.array(x0)[None, :] + rng.normal(0, 1e-3, size=(n_walkers, ndim))
    sampler = emcee.EnsembleSampler(n_walkers, ndim, log_post, args=extra_args)
    print(f"  emcee: {n_walkers} walkers x {n_steps} steps")
    sampler.run_mcmc(pos, n_steps, progress=True)
    flat = sampler.get_chain(flat=True, discard=burnin)
    acc = sampler.acceptance_fraction.mean()
    print(f"  Mean acceptance fraction: {acc:.3f}")
    return flat


def run_mh(log_post, x0, n_steps, burnin, step_sizes, extra_args):
    """Manual Metropolis-Hastings (fallback)."""
    x0 = np.asarray(x0, dtype=float)
    ndim = len(x0)
    step_sizes = np.asarray(step_sizes, dtype=float)
    rng = np.random.default_rng(123)
    chain = np.zeros((n_steps, ndim))
    current = x0.copy()
    current_lp = log_post(current, *extra_args)
    accepted = 0
    print(f"  MH: {n_steps} steps")
    for i in range(n_steps):
        proposal = current + rng.normal(0, 1, ndim) * step_sizes
        proposal_lp = log_post(proposal, *extra_args)
        if np.log(rng.random()) < proposal_lp - current_lp:
            current = proposal; current_lp = proposal_lp; accepted += 1
        chain[i] = current
        if (i + 1) % 10000 == 0:
            print(f"    step {i+1}/{n_steps}  accept={accepted/(i+1):.3f}")
    return chain[burnin:]


# ==================================================================
# Diagnostics
# ==================================================================

def gelman_rubin(chain):
    """
    Gelman-Rubin R-hat statistic.
    Splits chain into 2 halves and compares between-chain vs within-chain variance.
    R-hat < 1.05 indicates convergence.
    """
    n_total, ndim = chain.shape
    n_half = n_total // 2
    chains = [chain[:n_half], chain[n_half:2*n_half]]
    m, n = len(chains), n_half
    means = np.array([c.mean(axis=0) for c in chains])
    vars_ = np.array([c.var(axis=0, ddof=1) for c in chains])
    W = vars_.mean(axis=0)
    B = n * means.var(axis=0, ddof=1)
    var_hat = (n - 1) / n * W + B / n
    return np.sqrt(var_hat / W)


def effective_sample_size(chain):
    """
    Effective Sample Size via Geyer's initial positive sequence estimator.
    ESS > 1000 indicates reliable estimates.
    """
    n, ndim = chain.shape
    ess = np.zeros(ndim)
    for j in range(ndim):
        x = chain[:, j] - chain[:, j].mean()
        var = x.var(ddof=0)
        if var == 0:
            ess[j] = n
            continue
        acf = np.correlate(x, x, mode="full")[n-1:] / (var * n)
        tau = 1.0
        k = 1
        while k < n - 1:
            gamma = acf[k] + acf[k+1] if k+1 < n else acf[k]
            if gamma < 0:
                break
            tau += 2 * gamma
            k += 2
        ess[j] = n / tau
    return ess


def print_report(names, rhat, ess):
    """Print convergence report."""
    print("\n" + "=" * 65)
    print("  MCMC Convergence Diagnostics")
    print("=" * 65)
    print(f"  {'Param':<10s} {'R-hat':>10s} {'ESS':>10s} {'Status':>12s}")
    print("-" * 45)
    all_ok = True
    for i, name in enumerate(names):
        ok = rhat[i] < R_HAT_THRESHOLD and ess[i] > ESS_THRESHOLD
        if not ok:
            all_ok = False
        status = "OK" if ok else "WARNING"
        print(f"  {name:<10s} {rhat[i]:10.4f} {ess[i]:10.0f} {status:>12s}")
    print("-" * 45)
    if all_ok:
        print("  All parameters PASSED convergence checks.")
    else:
        print("  WARNING: Some parameters did NOT pass convergence checks.")
    print(f"  Thresholds: R-hat < {R_HAT_THRESHOLD}, ESS > {ESS_THRESHOLD}")
    print("=" * 65)


# ==================================================================
# Main
# ==================================================================

def main():
    print("=" * 65)
    print("  MCMC Convergence Diagnostics (Bayesian Universal Function)")
    print("=" * 65)

    # Load metadata from existing results
    results_path = PROJECT_ROOT / "output" / "bayesian_universal_results.json"
    if results_path.exists():
        with open(results_path) as f:
            saved = json.load(f)
        meta = saved.get("metadata", {})
        print(f"\n  Existing results: n_steps={meta.get('n_steps_mcmc')}, "
              f"burnin={meta.get('burnin')}, sampler={meta.get('sampler')}")

    # Load & bin data
    print("\n[1/4] Loading and binning SPARC data ...")
    binned = load_and_bin()
    Pi2_c, Pi1_m, Pi1_s = binned["Pi2_c"], binned["Pi1_m"], binned["Pi1_s"]
    extra_args = (Pi2_c, Pi1_m, Pi1_s)

    # Run MCMC
    print("\n[2/4] Running MCMC sampler ...")
    if HAS_EMCEE:
        print("  Using emcee (ensemble sampler)")
        chain = run_emcee(log_posterior, [1.0, 0.25, 1.0, -0.5],
                          N_WALKERS, N_STEPS, BURNIN, extra_args)
        sampler_name = "emcee"
    else:
        print("  Using Metropolis-Hastings (fallback)")
        chain = run_mh(log_posterior, [1.0, 0.25, 1.0, -0.5],
                       N_STEPS, BURNIN, [0.05, 0.05, 0.3, 0.15], extra_args)
        sampler_name = "metropolis_hastings"

    print(f"  Post-burnin chain shape: {chain.shape}")

    # Compute diagnostics
    print("\n[3/4] Computing convergence diagnostics ...")
    param_names = ["A", "alpha", "beta", "gamma"]
    rhat = gelman_rubin(chain)
    ess = effective_sample_size(chain)
    print_report(param_names, rhat, ess)

    # Save diagnostics
    print("\n[4/4] Saving diagnostics ...")
    diag_path = PROJECT_ROOT / "output" / "mcmc_diagnostics.json"
    diag_path.parent.mkdir(parents=True, exist_ok=True)

    diagnostics = {
        "metadata": {
            "n_steps_mcmc": N_STEPS,
            "burnin": BURNIN,
            "post_burnin_samples": int(chain.shape[0]),
            "n_parameters": int(chain.shape[1]),
            "sampler": sampler_name,
            "n_walkers": N_WALKERS if HAS_EMCEE else 1,
            "rhat_threshold": R_HAT_THRESHOLD,
            "ess_threshold": ESS_THRESHOLD,
        },
        "parameters": {
            name: {
                "rhat": float(rhat[i]),
                "ess": float(ess[i]),
                "rhat_passed": bool(rhat[i] < R_HAT_THRESHOLD),
                "ess_passed": bool(ess[i] > ESS_THRESHOLD),
                "posterior_mean": float(chain[:, i].mean()),
                "posterior_std": float(chain[:, i].std()),
            }
            for i, name in enumerate(param_names)
        },
        "overall_convergence": {
            "all_rhat_passed": bool(np.all(rhat < R_HAT_THRESHOLD)),
            "all_ess_passed": bool(np.all(ess > ESS_THRESHOLD)),
            "min_rhat": float(rhat.min()),
            "max_rhat": float(rhat.max()),
            "min_ess": float(ess.min()),
            "max_ess": float(ess.max()),
        },
    }

    with open(diag_path, "w") as f:
        json.dump(diagnostics, f, indent=2, default=str)
    print(f"  Saved to: {diag_path}")
    print("=" * 65)
    print("  Done.")
    print("=" * 65)


if __name__ == "__main__":
    main()
