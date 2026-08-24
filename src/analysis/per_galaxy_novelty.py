"""
Per-Galaxy RAR Novelty Analysis
================================
1. Galaxy clustering by RAR exponent
2. Correlation with galaxy type
3. Radial variation of exponent
4. Statistical significance tests
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy import stats
from scipy.cluster.vq import kmeans2
import sys
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.data.load_sparc import parse_mass_models, compute_derived_quantities

A0 = 1.2e-10


def compute_per_galaxy_exponents(df, min_points=15, min_r2=0.3):
    """Compute RAR exponent for each galaxy with quality filter."""
    df_ml = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)
    
    results = []
    for gal_id in df_ml['ID'].unique():
        gal = df_ml[df_ml['ID'] == gal_id]
        mask = (gal['g_bar'] > 1e-13) & (gal['g_obs'] > 1e-13)
        gal = gal[mask]
        
        if len(gal) < min_points:
            continue
        
        log_g_bar = np.log10(gal['g_bar'].values)
        log_g_obs = np.log10(gal['g_obs'].values)
        
        A = np.vstack([log_g_bar, np.ones_like(log_g_bar)]).T
        coeffs, residuals, _, _ = np.linalg.lstsq(A, log_g_obs, rcond=None)
        
        slope = coeffs[0]
        ss_res = np.sum(residuals)
        ss_tot = np.sum((log_g_obs - np.mean(log_g_obs))**2)
        r2 = 1 - ss_res / ss_tot
        
        # Galaxy properties
        vflat = gal['Vobs'].max()
        sb_disk = gal['SBdisk'].iloc[0]
        gas_frac = np.mean(gal['Vgas']**2) / np.mean(gal['Vobs']**2 + 1e-10)
        vdisk_max = gal['Vdisk'].max()
        r_max = gal['R'].max()
        has_bulge = gal['Vbul'].max() > 1
        
        results.append({
            'ID': gal_id,
            'exponent': slope,
            'r2': r2,
            'n_points': len(gal),
            'vflat': vflat,
            'sb_disk': sb_disk,
            'gas_fraction': gas_frac,
            'vdisk_max': vdisk_max,
            'r_max': r_max,
            'has_bulge': has_bulge,
        })
    
    results_df = pd.DataFrame(results)
    good = results_df[(results_df['r2'] > min_r2) & (results_df['n_points'] >= min_points)]
    
    return results_df, good


def cluster_galaxies_by_exponent(good):
    """Cluster galaxies by RAR exponent."""
    print("=" * 70)
    print("1. Galaxy Clustering by RAR Exponent")
    print("=" * 70)
    
    exponents = good['exponent'].values.reshape(-1, 1)
    
    # K-means clustering with 3 clusters
    centroids, labels = kmeans2(exponents, 3, minit='points', iter=100)
    centroids = centroids.flatten()
    
    # Sort clusters by exponent
    cluster_order = np.argsort(centroids)
    centroids = centroids[cluster_order]
    
    # Remap labels
    label_map = {old: new for new, old in enumerate(cluster_order)}
    labels = np.array([label_map[l] for l in labels])
    
    good = good.copy()
    good['cluster'] = labels
    
    cluster_names = {0: 'Low (MOND-like)', 1: 'Medium (transition)', 2: 'High (Newton-like)'}
    
    print(f"\n{'Cluster':<25} {'N galaxies':<12} {'Mean exp':<12} {'Std exp':<12}")
    print("-" * 60)
    
    for i in range(3):
        cluster_data = good[good['cluster'] == i]
        name = cluster_names.get(i, f'Cluster {i}')
        print(f"{name:<25} {len(cluster_data):<12} {cluster_data['exponent'].mean():<12.3f} "
              f"{cluster_data['exponent'].std():<12.3f}")
    
    # ANOVA
    groups = [good[good['cluster'] == i]['exponent'].values for i in range(3)]
    f_stat, p_val = stats.f_oneway(*groups)
    print(f"\nANOVA: F = {f_stat:.2f}, p = {p_val:.4f}")
    
    return good


def analyze_cluster_properties(good, output_dir):
    """Analyze properties of each cluster."""
    print("\n" + "=" * 70)
    print("2. Cluster Properties")
    print("=" * 70)
    
    properties = ['vflat', 'sb_disk', 'gas_fraction', 'vdisk_max', 'r_max']
    prop_names = ['Vflat (km/s)', 'SB_disk (L/pc^2)', 'Gas Fraction', 'Vdisk_max (km/s)', 'R_max (kpc)']
    
    print(f"\n{'Property':<20} {'Low (MOND-like)':<18} {'Medium':<18} {'High (Newton)':<18} {'ANOVA p':<10}")
    print("-" * 85)
    
    for prop, pname in zip(properties, prop_names):
        groups = [good[good['cluster'] == i][prop].values for i in range(3)]
        means = [np.mean(g) for g in groups]
        stds = [np.std(g) for g in groups]
        f_stat, p_val = stats.f_oneway(*groups)
        
        print(f"{pname:<20} {means[0]:<8.2f} +/- {stds[0]:<6.2f} "
              f"{means[1]:<8.2f} +/- {stds[1]:<6.2f} "
              f"{means[2]:<8.2f} +/- {stds[2]:<6.2f} {p_val:<10.4f}")
    
    # Plot
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    colors = ['blue', 'green', 'red']
    cluster_names = ['Low (MOND-like)', 'Medium', 'High (Newton-like)']
    
    for i, (prop, pname) in enumerate(zip(properties, prop_names)):
        ax = axes[i//3, i%3]
        for c in range(3):
            data = good[good['cluster'] == c][prop]
            ax.hist(data, bins=15, alpha=0.4, color=colors[c], 
                   label=f"{cluster_names[c]} (n={len(data)})")
        ax.set_xlabel(pname)
        ax.set_ylabel('N galaxies')
        ax.set_title(f'{pname} by Cluster')
        ax.legend(fontsize=7)
    
    # Exponent distribution by cluster
    ax = axes[1, 2]
    for c in range(3):
        data = good[good['cluster'] == c]['exponent']
        ax.hist(data, bins=15, alpha=0.4, color=colors[c],
               label=f"{cluster_names[c]} (mean={data.mean():.2f})")
    ax.axvline(x=0.5, color='orange', linestyle=':', label='MOND')
    ax.axvline(x=0.664, color='black', linestyle='--', label='Global')
    ax.axvline(x=1.0, color='purple', linestyle=':', label='Newton')
    ax.set_xlabel('RAR Exponent')
    ax.set_ylabel('N galaxies')
    ax.set_title('Exponent Distribution by Cluster')
    ax.legend(fontsize=7)
    
    plt.tight_layout()
    fig_path = Path(output_dir) / 'figures' / 'fig11_per_galaxy_clusters.png'
    plt.savefig(fig_path, dpi=150)
    print(f"\nSaved: {fig_path}")
    plt.close()


def radial_variation(df, output_dir):
    """Test if RAR exponent varies with radius."""
    print("\n" + "=" * 70)
    print("3. Radial Variation of RAR Exponent")
    print("=" * 70)
    
    df_ml = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)
    
    inner_exponents = []
    outer_exponents = []
    
    for gal_id in df_ml['ID'].unique():
        gal = df_ml[df_ml['ID'] == gal_id].sort_values('R')
        mask = (gal['g_bar'] > 1e-13) & (gal['g_obs'] > 1e-13)
        gal = gal[mask]
        
        if len(gal) < 10:
            continue
        
        # Split at median radius
        mid = len(gal) // 2
        inner = gal.iloc[:mid]
        outer = gal.iloc[mid:]
        
        for region, data in [('inner', inner), ('outer', outer)]:
            if len(data) < 3:
                continue
            log_g_bar = np.log10(data['g_bar'].values)
            log_g_obs = np.log10(data['g_obs'].values)
            
            A = np.vstack([log_g_bar, np.ones_like(log_g_bar)]).T
            coeffs, _, _, _ = np.linalg.lstsq(A, log_g_obs, rcond=None)
            
            if region == 'inner':
                inner_exponents.append(coeffs[0])
            else:
                outer_exponents.append(coeffs[0])
    
    inner_exponents = np.array(inner_exponents)
    outer_exponents = np.array(outer_exponents)
    
    print(f"Inner regions: mean exp = {np.mean(inner_exponents):.3f} +/- {np.std(inner_exponents):.3f}")
    print(f"Outer regions: mean exp = {np.mean(outer_exponents):.3f} +/- {np.std(outer_exponents):.3f}")
    
    t_stat, p_val = stats.ttest_rel(inner_exponents, outer_exponents)
    print(f"Paired t-test: t = {t_stat:.3f}, p = {p_val:.4f}")
    
    if p_val < 0.05:
        print("--> SIGNIFICANT: RAR exponent changes with radius!")
    else:
        print("--> NOT significant: RAR exponent is constant with radius")
    
    # Plot
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(inner_exponents, outer_exponents, alpha=0.5, s=20)
    min_val = min(min(inner_exponents), min(outer_exponents))
    max_val = max(max(inner_exponents), max(outer_exponents))
    ax.plot([min_val, max_val], [min_val, max_val], 'k--', lw=1, label='y=x')
    ax.set_xlabel('Inner RAR Exponent')
    ax.set_ylabel('Outer RAR Exponent')
    ax.set_title(f'Radial Variation (p = {p_val:.4f})')
    ax.legend()
    
    plt.tight_layout()
    fig_path = Path(output_dir) / 'figures' / 'fig12_radial_variation.png'
    plt.savefig(fig_path, dpi=150)
    print(f"Saved: {fig_path}")
    plt.close()
    
    return inner_exponents, outer_exponents, p_val


def bootstrap_cluster_robustness(good, n_bootstrap=1000):
    """Bootstrap to test if clusters are robust."""
    print("\n" + "=" * 70)
    print("4. Bootstrap Cluster Robustness")
    print("=" * 70)
    
    exponents = good['exponent'].values
    n = len(exponents)
    
    np.random.seed(42)
    cluster_means = []
    
    for _ in range(n_bootstrap):
        idx = np.random.randint(0, n, n)
        boot_exp = exponents[idx]
        
        # K-means
        centroids, labels = kmeans2(boot_exp.reshape(-1, 1), 3, minit='points', iter=50)
        centroids = np.sort(centroids.flatten())
        cluster_means.append(centroids)
    
    cluster_means = np.array(cluster_means)
    
    print(f"\nBootstrap cluster centroids ({n_bootstrap} iterations):")
    for i in range(3):
        mean_c = np.mean(cluster_means[:, i])
        std_c = np.std(cluster_means[:, i])
        ci = np.percentile(cluster_means[:, i], [2.5, 97.5])
        print(f"  Cluster {i+1}: {mean_c:.3f} +/- {std_c:.3f} 95% CI [{ci[0]:.3f}, {ci[1]:.3f}]")
    
    return cluster_means


def main():
    base_dir = Path(__file__).parent.parent.parent
    data_path = base_dir / 'data' / 'sparc' / 'MassModels_Lelli2016c.mrt'
    output_dir = base_dir / 'output'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("Loading SPARC data...")
    df = parse_mass_models(str(data_path))
    
    # 1. Compute per-galaxy exponents
    all_gal, good = compute_per_galaxy_exponents(df)
    print(f"\nQuality-filtered galaxies: {len(good)}/{len(all_gal)}")
    print(f"Global exponent: 0.664")
    print(f"Per-galaxy mean: {good['exponent'].mean():.3f}")
    print(f"Per-galaxy std:  {good['exponent'].std():.3f}")
    print(f"Per-galaxy range: [{good['exponent'].min():.3f}, {good['exponent'].max():.3f}]")
    
    # Test: is per-galaxy std significantly larger than expected from measurement error?
    # If yes -> RAR is NOT universal
    # If no -> RAR IS universal
    
    # 2. Cluster
    good = cluster_galaxies_by_exponent(good)
    
    # 3. Analyze cluster properties
    analyze_cluster_properties(good, output_dir)
    
    # 4. Radial variation
    inner_exp, outer_exp, p_radial = radial_variation(df, output_dir)
    
    # 5. Bootstrap robustness
    cluster_means = bootstrap_cluster_robustness(good)
    
    # Save
    import json
    
    def convert(obj):
        if isinstance(obj, (np.ndarray,)):
            return obj.tolist()
        if isinstance(obj, (np.floating,)):
            return float(obj)
        return obj
    
    summary = {
        'per_galaxy': {
            'n_galaxies': len(good),
            'mean_exponent': convert(good['exponent'].mean()),
            'std_exponent': convert(good['exponent'].std()),
            'min_exponent': convert(good['exponent'].min()),
            'max_exponent': convert(good['exponent'].max()),
        },
        'clusters': {
            f'cluster_{i}': {
                'n': int(len(good[good['cluster'] == i])),
                'mean_exp': convert(good[good['cluster'] == i]['exponent'].mean()),
            }
            for i in range(3)
        },
        'radial_variation': {
            'inner_mean': convert(np.mean(inner_exp)),
            'outer_mean': convert(np.mean(outer_exp)),
            'p_value': convert(p_radial),
        },
        'conclusion': (
            'RAR exponent varies between galaxies' 
            if good['exponent'].std() > 0.1 
            else 'RAR exponent is approximately universal'
        ),
    }
    
    with open(output_dir / 'per_galaxy_novelty_results.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\nResults saved to {output_dir / 'per_galaxy_novelty_results.json'}")
    
    return good


if __name__ == '__main__':
    good = main()
