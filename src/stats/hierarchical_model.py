"""Hierarchical Bayesian model for cross-survey Pi1-Pi2 scaling."""

import numpy as np
import pandas as pd
import json
import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS
from pathlib import Path

OUTPUT_DIR = Path("output")
A0 = 1.2e-10
N_WARMUP = 1000
N_SAMPLES = 2000
N_CHAINS = 4
numpyro.set_host_device_count(N_CHAINS)

def load_data():
    df = pd.read_csv(OUTPUT_DIR / "cross_survey_pi.csv")
    df = df.dropna(subset=["Pi1", "Pi2"])
    df = df[(df["Pi1"] > 0) & (df["Pi2"] > 0) & np.isfinite(df["Pi1"]) & np.isfinite(df["Pi2"])]

    surveys = df["survey"].unique()
    survey_to_idx = {s: i for i, s in enumerate(surveys)}

    Pi1 = jnp.array(df["Pi1"].values)
    Pi2 = jnp.array(df["Pi2"].values)
    survey_idx = jnp.array(df["survey"].map(survey_to_idx).values, dtype=jnp.int32)
    N = len(df)
    S = len(surveys)

    print(f"Data: {N} points, {S} surveys ({surveys})")
    return Pi1, Pi2, survey_idx, N, S, surveys

def model(Pi1, Pi2, survey_idx, N, S):
    alpha = numpyro.sample("alpha", dist.Normal(-0.3, 0.1))

    with numpyro.plate("survey", S):
        log_A = numpyro.sample("log_A", dist.Normal(np.log(0.7), 0.3))
        log_sigma = numpyro.sample("log_sigma", dist.Normal(np.log(0.3), 0.3))

    mu = log_A[survey_idx] + alpha * jnp.log(Pi2)
    sigma = jnp.exp(log_sigma[survey_idx])

    with numpyro.plate("data", N):
        numpyro.sample("obs", dist.LogNormal(mu, sigma), obs=Pi1)

def run_mcmc():
    Pi1, Pi2, survey_idx, N, S, surveys = load_data()
    kernel = NUTS(model, target_accept_prob=0.9)
    mcmc = MCMC(kernel, num_warmup=N_WARMUP, num_samples=N_SAMPLES, num_chains=N_CHAINS)
    mcmc.run(jax.random.PRNGKey(42), Pi1=Pi1, Pi2=Pi2, survey_idx=survey_idx, N=N, S=S)
    return mcmc, surveys, survey_idx

def summarize(mcmc, surveys):
    samples = mcmc.get_samples()
    results = {
        "n_data_points": len(mcmc._args[0]) if mcmc._args else 0,
        "surveys": list(surveys),
        "alpha": {
            "mean": float(jnp.mean(samples["alpha"])),
            "std": float(jnp.std(samples["alpha"])),
            "q16": float(jnp.percentile(samples["alpha"], 16)),
            "q84": float(jnp.percentile(samples["alpha"], 84)),
        },
    }
    for i, s in enumerate(surveys):
        results[f"A_{s}"] = {
            "mean": float(jnp.mean(jnp.exp(samples["log_A"][:, i]))),
            "std": float(jnp.std(jnp.exp(samples["log_A"][:, i]))),
            "q16": float(jnp.percentile(jnp.exp(samples["log_A"][:, i]), 16)),
            "q84": float(jnp.percentile(jnp.exp(samples["log_A"][:, i]), 84)),
        }
        results[f"sigma_{s}"] = {
            "mean": float(jnp.mean(jnp.exp(samples["log_sigma"][:, i]))),
            "q16": float(jnp.percentile(jnp.exp(samples["log_sigma"][:, i]), 16)),
            "q84": float(jnp.percentile(jnp.exp(samples["log_sigma"][:, i]), 84)),
        }
    return results

if __name__ == "__main__":
    print("=" * 60)
    print("Hierarchical Bayesian Model: SPARC + MaNGA")
    print("=" * 60)
    mcmc, surveys, _ = run_mcmc()
    results = summarize(mcmc, surveys)
    print("\nResults:")
    print(json.dumps(results, indent=2))
    with open(OUTPUT_DIR / "hierarchical_model_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {OUTPUT_DIR / 'hierarchical_model_results.json'}")
