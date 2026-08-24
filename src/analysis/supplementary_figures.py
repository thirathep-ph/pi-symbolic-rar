"""
Generate supplementary figures for Phase A: per-galaxy R^2, mass-stratified, Bayesian M/L.
"""

import json
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

sns.set_style("whitegrid")
sns.set_context("paper", font_scale=1.3)
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 300

BASE = Path(__file__).parent.parent.parent
OUTPUT = BASE / 'output'
FIGURES = OUTPUT / 'figures'


def fig_pergalaxy_r2():
    """Generate Figure S1: per-galaxy R² distribution.

    Loads per-galaxy R² results from the universal function test and
    produces a two-panel figure: (a) a histogram of R² values with
    cluster mean lines overlaid, and (b) a scatter of R² versus the
    number of data points per galaxy, colour-coded by cluster assignment.

    Returns
    -------
    None
        Saves the figure to FIGURES / 'fig_s1_pergalaxy_r2.png'.
    """
    # Load per-galaxy R² results from the universal test output
    with open(OUTPUT / 'per_galaxy_universal_test.json') as f:
        data = json.load(f)

    # Extract R² values and galaxy identifiers
    r2_vals = [g['r2'] for g in data['per_galaxy_results']]
    ids = [g['ID'] for g in data['per_galaxy_results']]

    # Cluster statistics for colour-coded mean lines
    clusters = data['cluster_stats']
    colors = {'MOND-like': '#2196F3', 'Transition': '#4CAF50', 'Newton-like': '#FF5722'}

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # Panel (a): histogram of per-galaxy R² values
    ax = axes[0]
    n_bins = 20
    ax.hist(r2_vals, bins=n_bins, color='gray', alpha=0.6, edgecolor='black', linewidth=0.5)
    # Overlay vertical lines for each cluster's mean R²
    for cl_name, cl_data in clusters.items():
        mean_r2 = cl_data['mean_r2']
        ax.axvline(mean_r2, color=colors[cl_name], linestyle='--', lw=2,
                   label=f"{cl_name} (μ={mean_r2:.2f}, n={cl_data['n_galaxies']})")
    ax.axvline(0, color='black', linestyle=':', lw=1)
    ax.axvline(0.5, color='gray', linestyle=':', lw=1)
    ax.set_xlabel(r'Per-galaxy $R^2$')
    ax.set_ylabel('Number of galaxies')
    ax.set_title('(a) Distribution of per-galaxy $R^2$ values')
    ax.legend(fontsize=9)

    # Panel (b): R² vs number of data points, colour-coded by cluster
    ax = axes[1]
    for g in data['per_galaxy_results']:
        cl = 'Newton-like'
        if g['r2'] > 0.3:
            cl = 'Transition'
        if g['r2'] > 0.5:
            cl = 'MOND-like'
        ax.scatter(g['n_points'], g['r2'], c=colors.get(cl, 'gray'), alpha=0.6, s=20, edgecolors='none')

    ax.axhline(0.5, color='gray', ls=':', lw=1)
    ax.axhline(0, color='gray', ls=':', lw=1)
    ax.set_xlabel('Number of data points per galaxy')
    ax.set_ylabel(r'Per-galaxy $R^2$')
    ax.set_title('(b) $R^2$ vs. data points per galaxy')

    # Add legend entries for each cluster
    for cl_name, cl_data in clusters.items():
        ax.plot([], [], 'o', c=colors[cl_name], label=f"{cl_name} (n={cl_data['n_galaxies']})")
    ax.legend(fontsize=9)

    plt.tight_layout()
    path = FIGURES / 'fig_s1_pergalaxy_r2.png'
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    print(f"Saved: {path}")
    plt.close()


def fig_mass_stratified():
    """Generate Figure S2: mass-stratified vs morphology-stratified slopes.

    Compares the power-law exponent α from the observed morphology-stratified
    data (early / intermediate / late T-type) with the baryonification model's
    mass-stratified prediction (low / medium / high M200).  A horizontal line
    marks the global (all-data) α.

    Returns
    -------
    None
        Saves the figure to FIGURES / 'fig_s2_mass_stratified.png'.
    """
    # Load observed morphology-stratified and model mass-stratified results
    with open(OUTPUT / 'morphology_pi_analysis.json') as f:
        morph_data = json.load(f)
    with open(OUTPUT / 'baryonification_mass_stratified.json') as f:
        bary_data = json.load(f)

    morph = morph_data['morphology_stratified']
    fig, ax = plt.subplots(figsize=(8, 5))

    # Observed morphology-stratified: α with error bars per T-type bin
    morph_labels = ['Early-type\n(T≤2)', 'Intermediate\n(3≤T≤6)', 'Late-type\n(T≥7)']
    morph_keys = ['early', 'intermediate', 'late']
    morph_alphas = [morph[k]['alpha'] for k in morph_keys]
    morph_err = [morph[k]['alpha_stderr'] for k in morph_keys]
    morph_colors = ['#1976D2', '#388E3C', '#F57C00']
    x_morph = [0, 1, 2]

    for i, (x, a, e) in enumerate(zip(x_morph, morph_alphas, morph_err)):
        ax.errorbar(x - 0.2, a, yerr=e, fmt='o', color=morph_colors[i], markersize=10,
                    capsize=4, label=f"Observed: {morph_labels[i]}")

    # Baryonification mass-stratified: α (model provides no error bars)
    bary_keys = ['low', 'medium', 'high']
    bary_labels = [r'Low $M_{200}$ (<10$^{11.2}$M$_\odot$)',
                   r'Med $M_{200}$ (10$^{11.2}$–10$^{12.2}$M$_\odot$)',
                   r'High $M_{200}$ (>10$^{12.2}$M$_\odot$)']
    bary_alphas = [bary_data[k]['alpha'] for k in bary_keys]
    bary_colors = ['#1565C0', '#2E7D32', '#E65100']
    bary_r2 = [bary_data[k]['r2'] for k in bary_keys]

    for i, (x, a, r2) in enumerate(zip(x_morph, bary_alphas, bary_r2)):
        ax.plot(x + 0.2, a, 's', color=bary_colors[i], markersize=10,
                label=f"Model: {bary_labels[i]}")

    # Reference line for the global (all-data) power-law exponent
    ax.axhline(morph_data['global_fit']['alpha'], color='gray', ls='--', lw=1,
               label=f"Global α = {morph_data['global_fit']['alpha']:.3f}")

    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(['Low mass\n/ Late-type', 'Medium mass\n/ Intermediate', 'High mass\n/ Early-type'],
                       fontsize=9)
    ax.set_ylabel(r'Power-law exponent $\alpha$')
    ax.set_title('Observed morphology-stratified vs. baryonification model mass-stratified slopes')
    ax.legend(fontsize=7.5, loc='lower left', ncol=2)
    ax.set_xlim(-0.6, 2.6)

    plt.tight_layout()
    path = FIGURES / 'fig_s2_mass_stratified.png'
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    print(f"Saved: {path}")
    plt.close()


def fig_bayesian_ml():
    """Generate Figure S3: Bayesian M/L posterior means.

    Plots histograms of the posterior mean mass-to-light ratios (Υ) for
    the disk and bulge components across all SPARC galaxies, with the
    global mean and prior values overlaid.

    Returns
    -------
    None
        Saves the figure to FIGURES / 'fig_s3_bayesian_ml.png'.
    """
    # Load Bayesian M/L posterior results
    with open(OUTPUT / 'bayesian_ml_results.json') as f:
        data = json.load(f)

    # Collect disk and bulge M/L posterior means across all galaxies
    ml_disk_vals = []
    ml_bul_vals = []
    for gal_name, gal_data in data['galaxies'].items():
        ml_disk_vals.append(gal_data['ml_disk']['mean'])
        ml_bul_vals.append(gal_data['ml_bul']['mean'])

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Panel (a): disk M/L posterior means with global mean and prior
    ax = axes[0]
    ax.hist(ml_disk_vals, bins=30, color='#2196F3', alpha=0.7, edgecolor='black', linewidth=0.5)
    ax.axvline(data['summary']['ml_disk_global']['mean'], color='red', ls='--', lw=2,
               label=f"Mean = {data['summary']['ml_disk_global']['mean']:.3f}")
    ax.axvline(0.5, color='gray', ls=':', lw=1, label=r'Prior $\mu$ = 0.5')
    ax.set_xlabel(r'$\Upsilon_{\rm disk}$')
    ax.set_ylabel('Number of galaxies')
    ax.set_title('(a) Disk M/L posterior means (124 galaxies)')
    ax.legend(fontsize=9)

    # Panel (b): bulge M/L posterior means with global mean and prior
    ax = axes[1]
    ax.hist(ml_bul_vals, bins=30, color='#FF5722', alpha=0.7, edgecolor='black', linewidth=0.5)
    ax.axvline(data['summary']['ml_bul_global']['mean'], color='red', ls='--', lw=2,
               label=f"Mean = {data['summary']['ml_bul_global']['mean']:.3f}")
    ax.axvline(1.0, color='gray', ls=':', lw=1, label=r'Prior $\mu$ = 1.0')
    ax.set_xlabel(r'$\Upsilon_{\rm bul}$')
    ax.set_ylabel('Number of galaxies')
    ax.set_title('(b) Bulge M/L posterior means (124 galaxies)')
    ax.legend(fontsize=9)

    plt.tight_layout()
    path = FIGURES / 'fig_s3_bayesian_ml.png'
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    print(f"Saved: {path}")
    plt.close()


if __name__ == '__main__':
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig_pergalaxy_r2()
    fig_mass_stratified()
    fig_bayesian_ml()
    print("All supplementary figures done.")
