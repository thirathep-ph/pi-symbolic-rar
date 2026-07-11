# Results Summary: PySR + SPARC Galaxy Rotation Curves

> **Last updated:** 2026-06-27
> **Data:** SPARC — 175 disk galaxies, 3391 data points (Lelli+2016)
> **Target:** SciPost Astronomy Core + MNRAS Letters

---

## 1. Key Findings

### 1.1 Buckingham Pi Universal Function (NOVELTY: ⭐⭐⭐⭐⭐)

From dimensional analysis (Buckingham Pi theorem), the DM-baryon relation must have the form: Π₁ = φ(Π₂) where Π₁ = V_DM / V_baryon and Π₂ = g_bar / a₀ (a₀ = 1.2×10⁻¹⁰ m/s²)

Best-fit power law: Π₁ = 0.777 × Π₂^(-0.30) (R² = 0.988)
Best-fit generalized form: Π₁ = 0.811 × Π₂^(-0.288) × (1 + Π₂^2.74)^(-0.037) (R² = 0.989)

Comparison with theories:
- Power law: R²=0.988
- Generalized: R²=0.989
- Full MOND: R²=0.983
- MOND deep: R²=0.969
- Log form: R²=0.922

Physical interpretation: Exponent -0.30 is intermediate between Newton (0) and deep-MOND (-0.25). SPARC galaxies are in the transition regime.

### 1.2 Per-Galaxy Universal Function Test (NOVELTY: ⭐⭐⭐⭐)

- MOND-like (42 gal): Mean R²=0.586, 69% have R²>0.5
- Transition (46 gal): Mean R²=0.540, 70% have R²>0.5
- Newton-like (10 gal): Mean R²=-0.536, 20% have R²>0.5
- Overall (98 gal): Mean R²=0.450, 64% have R²>0.5

Key insight: Universal function works for MOND-like and Transition galaxies but breaks down for Newton-like systems.

### 1.3 Per-Galaxy RAR Clusters (NOVELTY: ⭐⭐⭐⭐)

- Low: 24 gal, 0.47 ± 0.13 (MOND-like)
- Medium: 46 gal, 0.77 ± 0.13 (Transition)
- High: 4 gal, 1.79 ± 0.40 (Newton-like)
- ANOVA: p < 0.001

### 1.4 Dimensional-Constrained PySR (NOVELTY: ⭐⭐⭐⭐)

Using PySR with X_units and y_units:
- Penalty 1e5: R²=0.58, 0.46*Vdisk + Vgas + 30550
- Penalty 1e3: R²=0.72, Vdisk*(0.289 + 3.83e-6/sqrt(g_bar))
- Penalty 1e1: R²=0.76, 0.365*Vbul + (Vdisk+Vgas)*(-0.204*log(g_bar) - 4.16)

Key insight: MOND-like structures (1/√g_bar, log(g_bar)) emerge naturally with dimensional constraints.

### 1.5 DM Velocity Equation from PySR (NOVELTY: ⭐⭐⭐)

log₁₀(V_DM) = √((log₁₀(V_disk) + 0.78) × (log₁₀(V_obs) - V_disk/V_obs - (V_bul/V_obs)²))
R² = 0.832, correlation with Newtonian = 0.967

### 1.6 DM Halo Profiles (Confirm known: ⭐⭐)

- Burkert: 58.7%
- SIDM: 15.6%
- Einasto: 13.2%
- NFW: 12.6%
- Cored total: 74.3%

### 1.7 Physical Null Results (NOVELTY: ⭐⭐⭐)

RAR exponent does NOT correlate with DM fraction (p=0.41), surface density (p=0.62), B/D ratio (p=0.76), stellar mass (p=0.25).

---

## 2. Output Files

Results JSON:
- output/universal_function_fits.json
- output/buckingham_results.json
- output/per_galaxy_universal_test.json
- output/dimensional_pysr_v2_results.json
- output/per_galaxy_novelty_results.json
- output/robustness_dm_results.json
- output/gravity_derivation_results.json
- output/interpret_dm_results.json

Figures:
- output/figures/fig1_universal_function.png
- output/figures/fig2_mond_comparison.png
- output/figures/fig3_per_galaxy.png
- output/figures/fig4_rar_dimensionless.png

Models:
- output/pysr_models/dimensional_dm_p1e+01.pkl
- output/pysr_models/dimensional_dm_p1e+03.pkl
- output/pysr_models/dimensional_dm_p1e+05.pkl

---

## 3. Paper Plan

Paper 1: Method + Universal Function
Title: "A Universal Scaling Relation between Dark Matter and Baryonic Kinematics from Dimensional Analysis and Symbolic Regression"
Target: SciPost Astronomy Core

Paper 2: Per-Galaxy Clusters
Title: "Per-Galaxy RAR Exponents Reveal Three Kinematic Populations in SPARC Disk Galaxies"
Target: MNRAS Letters

---

## 4. Key Numbers

- RAR exponent: 0.664 ± 0.001
- RAR R²: 0.875
- Universal function exponent: -0.288
- Universal function R²: 0.989
- MOND R² (same data): 0.983
- DM equation R²: 0.832
- Burkert %: 58.7%
- NFW %: 12.6%
- Per-galaxy clusters: 3 (0.47, 0.77, 1.79)
