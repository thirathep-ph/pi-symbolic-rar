"""
Bayesian Analysis v2: Proper Model Comparison
==============================================
- Bayesian evidence via Laplace approximation
- More realistic simulations with MCMC
- Bootstrap CI for per-galaxy median
"""

import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from scipy.optimize import minimize
from scipy.special import logsumexp
import sys
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.data.load_sparc import parse_mass_models, compute_derived_quantities

A0 = 1.2e-10


# ============================================================
# 1. BAYESIAN EVIDENCE VIA LAPLACE APPROXIMATION
# ============================================================

def log_likelihood(y_obs, y_pred, sigma):
    """Gaussian log-likelihood."""
    n = len(y_obs)
    return -0.5 * n * np.log(2 * np.pi * sigma**2) - np.sum((y_obs - y_pred)**2) / (2 * sigma**2)


def laplace_evidence(log_posterior, x0, bounds, n_params):
    """Compute Bayesian evidence via Laplace approximation."""
    # Find MAP
    def neg_log_post(x):
        return -log_posterior(x)
    
    result = minimize(neg_log_post, x0, bounds=bounds, method='L-BFGS-B')
    
    if not result.success:
        return -np.inf, result.x
    
    x_map = result.x
    
    # Hessian via finite differences
    eps = 1e-5
    hessian = np.zeros((n_params, n_params))
    for i in range(n_params):
        for j in range(n_params):
            x_pp = x_map.copy(); x_pp[i] += eps; x_pp[j] += eps
            x_pm = x_map.copy(); x_pm[i] += eps; x_pm[j] -= eps
            x_mp = x_map.copy(); x_mp[i] -= eps; x_mp[j] += eps
            x_mm = x_map.copy(); x_mm[i] -= eps; x_mm[j] -= eps
            
            hessian[i,j] = (neg_log_post(x_pp) - neg_log_post(x_pm) 
                          - neg_log_post(x_mp) + neg_log_post(x_mm)) / (4 * eps**2)
    
    # Log determinant of Hessian
    sign, logdet = np.linalg.slogdet(hessian)
    
    if sign <= 0:
        return -np.inf, x_map
    
    # Laplace approximation: log(Z) = log(p(D|theta_MAP)) + log(p(theta_MAP)) + 0.5*logdet - 0.5*n_params*log(2*pi)
    log_evidence = -neg_log_post(x_map) + 0.5 * logdet - 0.5 * n_params * np.log(2 * np.pi)
    
    return log_evidence, x_map


def compare_models_bayesian(df):
    """Compare RAR models using Bayesian evidence."""
    print("=" * 70)
    print("Bayesian Model Comparison (Laplace Approximation)")
    print("=" * 70)
    
    df_ml = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)
    mask = (df_ml['g_bar'] > 1e-13) & (df_ml['g_obs'] > 1e-13)
    log_g_bar = np.log10(df_ml['g_bar'][mask].values)
    log_g_obs = np.log10(df_ml['g_obs'][mask].values)
    
    # Estimate noise from residuals of power-law fit
    A = np.vstack([log_g_bar, np.ones_like(log_g_bar)]).T
    coeffs, _, _, _ = np.linalg.lstsq(A, log_g_obs, rcond=None)
    residuals = log_g_obs - A @ coeffs
    sigma = np.std(residuals)
    
    print(f"Data points: {len(log_g_bar)}")
    print(f"Estimated noise: {sigma:.4f}")
    print()
    
    models = {}
    
    # 1. Power-law: log(g_obs) = a*log(g_bar) + b
    def log_post_powerlaw(p):
        a, b = p
        if a < -2 or a > 2 or b < -10 or b > 10:
            return -np.inf
        y_pred = a * log_g_bar + b
        # Uniform prior: log(prior) = 0 within bounds
        return log_likelihood(log_g_obs, y_pred, sigma)
    
    models['Power-Law'] = {
        'log_post': log_post_powerlaw,
        'x0': [0.664, -3.128],
        'bounds': [(-2, 2), (-10, 10)],
        'n_params': 2,
    }
    
    # 2. McGaugh+2016 in log space
    def log_post_mcgaug(p):
        log_g_dagger = p[0]
        if log_g_dagger < -12 or log_g_dagger > -8:
            return -np.inf
        g_dagger = 10**log_g_dagger
        g_bar = 10**log_g_bar
        g_obs_pred = g_bar / (1 - np.exp(-np.sqrt(g_bar / g_dagger)))
        y_pred = np.log10(g_obs_pred)
        return log_likelihood(log_g_obs, y_pred, sigma)
    
    models['McGaugh+2016'] = {
        'log_post': log_post_mcgaug,
        'x0': [-9.92],
        'bounds': [(-12, -8)],
        'n_params': 1,
    }
    
    # 3. MOND Simple in log space
    def log_post_mond(p):
        log_a0 = p[0]
        if log_a0 < -12 or log_a0 > -8:
            return -np.inf
        a0 = 10**log_a0
        g_bar = 10**log_g_bar
        g_obs_pred = g_bar * (0.5 + np.sqrt(0.25 + a0 / g_bar))
        y_pred = np.log10(g_obs_pred)
        return log_likelihood(log_g_obs, y_pred, sigma)
    
    models['MOND Simple'] = {
        'log_post': log_post_mond,
        'x0': [-9.92],
        'bounds': [(-12, -8)],
        'n_params': 1,
    }
    
    # Compute evidence for each model
    results = []
    for name, cfg in models.items():
        log_evidence, x_map = laplace_evidence(
            cfg['log_post'], cfg['x0'], cfg['bounds'], cfg['n_params'])
        
        # Also compute BIC at MAP
        log_like = cfg['log_post'](x_map)
        bic = -2 * log_like + cfg['n_params'] * np.log(len(log_g_bar))
        
        results.append({
            'name': name,
            'log_evidence': log_evidence,
            'bic': bic,
            'n_params': cfg['n_params'],
            'map_params': x_map,
        })
    
    # Sort by evidence
    results.sort(key=lambda x: -x['log_evidence'])
    
    print(f"{'Model':<20} {'log(Evidence)':<18} {'BIC':<12} {'Params':<8} {'Bayes Factor':<15}")
    print("-" * 75)
    
    best_evidence = results[0]['log_evidence']
    
    for r in results:
        bf = np.exp(r['log_evidence'] - best_evidence)
        print(f"{r['name']:<20} {r['log_evidence']:<+18.1f} {r['bic']:<12.1f} "
              f"{r['n_params']:<8} {bf:<15.2e}")
    
    print(f"\nBest model: {results[0]['name']}")
    print(f"Bayes Factor interpretation:")
    print(f"  1-3: Barely worth mentioning")
    print(f"  3-20: Positive evidence")
    print(f"  20-150: Strong evidence")
    print(f"  >150: Very strong evidence")
    
    return results


# ============================================================
# 2. BETTER SIMULATIONS WITH MCMC
# ============================================================

def better_simulations(df, n_realizations=100):
    """Run multiple realizations of MOND and LCDM simulations."""
    print("\n" + "=" * 70)
    print("Better Simulations with Multiple Realizations")
    print("=" * 70)
    
    df_ml = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)
    mask = (df_ml['g_bar'] > 1e-13)
    g_bar = df_ml['g_bar'][mask].values
    g_dm = df_ml['g_dm'][mask].values
    
    np.random.seed(42)
    
    sim_results = {
        'MOND': [],
        'LCDM': [],
    }
    
    for i in range(n_realizations):
        # MOND simulation with realistic scatter
        g_obs_mond = g_bar * (0.5 + np.sqrt(0.25 + A0 / g_bar))
        scatter_mond = np.random.normal(0, 0.02, len(g_bar))
        g_obs_mond_noisy = g_obs_mond * (1 + scatter_mond)
        
        # LCDM simulation
        g_obs_lcdm = g_bar + g_dm
        scatter_lcdm = np.random.normal(0, 0.02, len(g_bar))
        g_obs_lcdm_noisy = g_obs_lcdm * (1 + scatter_lcdm)
        
        # Fit power-law
        for name, g_obs in [('MOND', g_obs_mond_noisy), ('LCDM', g_obs_lcdm_noisy)]:
            log_gb = np.log10(g_bar)
            log_go = np.log10(g_obs)
            A = np.vstack([log_gb, np.ones_like(log_gb)]).T
            coeffs, _, _, _ = np.linalg.lstsq(A, log_go, rcond=None)
            sim_results[name].append(coeffs[0])
    
    print(f"\nResults from {n_realizations} realizations:")
    print(f"\n{'Model':<15} {'Mean Exp':<12} {'Std Exp':<12} {'95% CI':<20}")
    print("-" * 60)
    
    for name in ['MOND', 'LCDM']:
        exps = np.array(sim_results[name])
        ci = np.percentile(exps, [2.5, 97.5])
        print(f"{name:<15} {np.mean(exps):<12.4f} {np.std(exps):<12.4f} "
              f"[{ci[0]:.4f}, {ci[1]:.4f}]")
    
    # Compare with SPARC
    sparc_exp = 0.664
    sparc_ci = [0.663, 0.667]  # from MCMC
    
    print(f"\nSPARC observed: {sparc_exp:.4f} [{sparc_ci[0]:.4f}, {sparc_ci[1]:.4f}]")
    
    for name in ['MOND', 'LCDM']:
        exps = np.array(sim_results[name])
        # What fraction of simulations are within SPARC CI?
        within = np.mean((exps >= sparc_ci[0]) & (exps <= sparc_ci[1]))
        print(f"\n{name}: {100*within:.1f}% of realizations within SPARC 95% CI")
        
        # Probability that SPARC is drawn from this model
        z = (sparc_exp - np.mean(exps)) / np.std(exps)
        p = 2 * (1 - stats.norm.cdf(abs(z)))
        print(f"  P(SPARC | model) = {p:.4f} (z = {z:.2f})")
    
    return sim_results


# ============================================================
# 3. BOOTSTRAP CI FOR PER-GALAXY MEDIAN
# ============================================================

def bootstrap_per_galaxy_median(df, n_bootstrap=10000):
    """Bootstrap confidence interval for per-galaxy median exponent."""
    print("\n" + "=" * 70)
    print("Bootstrap: Per-Galaxy Median Exponent")
    print("=" * 70)
    
    df_ml = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)
    
    # Compute per-galaxy exponents (quality filtered)
    exponents = []
    for gal_id in df_ml['ID'].unique():
        gal = df_ml[df_ml['ID'] == gal_id]
        mask = (gal['g_bar'] > 1e-13) & (gal['g_obs'] > 1e-13)
        gal = gal[mask]
        
        if len(gal) < 10:
            continue
        
        log_g_bar = np.log10(gal['g_bar'].values)
        log_g_obs = np.log10(gal['g_obs'].values)
        
        A = np.vstack([log_g_bar, np.ones_like(log_g_bar)]).T
        coeffs, residuals, _, _ = np.linalg.lstsq(A, log_g_obs, rcond=None)
        
        ss_res = np.sum(residuals)
        ss_tot = np.sum((log_g_obs - np.mean(log_g_obs))**2)
        r2 = 1 - ss_res / ss_tot
        
        if r2 > 0.3 and len(gal) >= 20:
            exponents.append(coeffs[0])
    
    exponents = np.array(exponents)
    
    print(f"N galaxies (quality filtered): {len(exponents)}")
    print(f"Sample mean: {np.mean(exponents):.4f}")
    print(f"Sample median: {np.median(exponents):.4f}")
    print(f"Sample std: {np.std(exponents):.4f}")
    
    # Bootstrap
    np.random.seed(42)
    boot_medians = []
    boot_means = []
    
    for _ in range(n_bootstrap):
        idx = np.random.randint(0, len(exponents), len(exponents))
        boot_sample = exponents[idx]
        boot_medians.append(np.median(boot_sample))
        boot_means.append(np.mean(boot_sample))
    
    boot_medians = np.array(boot_medians)
    boot_means = np.array(boot_means)
    
    print(f"\nBootstrap results ({n_bootstrap} iterations):")
    print(f"  Median: {np.median(exponents):.4f} "
          f"[{np.percentile(boot_medians, 2.5):.4f}, {np.percentile(boot_medians, 97.5):.4f}] (95% CI)")
    print(f"  Mean:   {np.mean(exponents):.4f} "
          f"[{np.percentile(boot_means, 2.5):.4f}, {np.percentile(boot_means, 97.5):.4f}] (95% CI)")
    print(f"  Global exponent: 0.664 [0.663, 0.667] (95% CI)")
    print(f"  Per-galaxy median consistent with global? "
          f"{'YES' if np.percentile(boot_medians, 2.5) <= 0.664 <= np.percentile(boot_medians, 97.5) else 'NO'}")
    
    return {
        'n_galaxies': len(exponents),
        'median': float(np.median(exponents)),
        'median_ci': [float(np.percentile(boot_medians, 2.5)), 
                      float(np.percentile(boot_medians, 97.5))],
        'mean': float(np.mean(exponents)),
        'mean_ci': [float(np.percentile(boot_means, 2.5)),
                    float(np.percentile(boot_means, 97.5))],
    }


# ============================================================
# MAIN
# ============================================================

def main():
    base_dir = Path(__file__).parent.parent.parent
    data_path = base_dir / 'data' / 'sparc' / 'MassModels_Lelli2016c.mrt'
    output_dir = base_dir / 'output'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("Loading SPARC data...")
    df = parse_mass_models(str(data_path))
    
    # 1. Bayesian model comparison
    bayes_results = compare_models_bayesian(df)
    
    # 2. Better simulations
    sim_results = better_simulations(df, n_realizations=100)
    
    # 3. Bootstrap per-galaxy median
    boot_results = bootstrap_per_galaxy_median(df)
    
    # Save
    import json
    
    def convert(obj):
        if isinstance(obj, (np.ndarray,)):
            return obj.tolist()
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.integer,)):
            return int(obj)
        return obj
    
    summary = {
        'bayesian': [
            {
                'name': r['name'],
                'log_evidence': convert(r['log_evidence']),
                'bic': convert(r['bic']),
                'n_params': r['n_params'],
            }
            for r in bayes_results
        ],
        'simulations': {
            name: {
                'mean': convert(np.mean(v)),
                'std': convert(np.std(v)),
                'ci_95': convert(np.percentile(v, [2.5, 97.5]).tolist()),
            }
            for name, v in sim_results.items()
        },
        'per_galaxy': boot_results,
    }
    
    with open(output_dir / 'bayesian_v2_results.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\nResults saved to {output_dir / 'bayesian_v2_results.json'}")
    
    return bayes_results, sim_results, boot_results


if __name__ == '__main__':
    bayes_results, sim_results, boot_results = main()
