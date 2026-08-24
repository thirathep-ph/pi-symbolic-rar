# [SUPERSEDED 2026-08-24] Paper Outline: Symbolic Regression of SPARC Rotation Curves

> **STALE** -- fossil outline from early PySR-discovery draft; current paper is Pi-theorem version (paper.tex). Kept for history only.

## Target: SciPost Core (Astrophysics)

---

## Title

**Symbolic Regression of the Radial Acceleration Relation and Dark Matter Halo Profiles from SPARC Rotation Curves**

---

## Authors

T. Thirathep, [co-authors]

---

## Abstract (200 words)

The Radial Acceleration Relation (RAR) and dark matter halo profiles encode fundamental information about galaxy dynamics and the nature of dark matter. We apply symbolic regression (PySR) to the SPARC database of 175 disk galaxies to discover interpretable mathematical expressions directly from rotation curve data. For the RAR, PySR identifies a power-law relation g_obs ∝ g_bar^(2/3) with R² = 0.872, outperforming the McGaugh+2016 exponential form (R² = 0.772). We optimize the stellar mass-to-light ratios by minimizing RAR scatter, finding Υ_disk = 0.47 and Υ_bul = 1.04, which reduces unphysical negative dark matter points from 31% to 11%. For dark matter halo profiles, PySR discovers V_DM ∝ (R · V_disk)^0.355, indicating that DM content scales with both radius and stellar disk mass. Comparing with analytic profiles, the Burkert profile fits 72% of galaxies better than NFW (28%), consistent with cored DM distributions. Our results demonstrate that data-driven symbolic regression can recover and extend known physical relations while providing new insights into galaxy formation and dark matter phenomenology.

---

## 1. Introduction

### Content:
- The dark matter problem: rotation curves of galaxies
- SPARC database (Lelli+2016): 175 galaxies, high-quality rotation curves
- Radial Acceleration Relation (McGaugh+2016)
- Dark matter halo profiles: NFW (Navarro+1996), Burkert (1995), Einasto (1965)
- Symbolic regression as a data-driven discovery tool
- PySR (Cranmer 2023): open-source symbolic regression
- This work: apply PySR to SPARC for RAR and DM profile discovery

### Key references:
- Lelli, McGaugh, Schombert (2016) - SPARC
- McGaugh, Lelli, Schombert (2016) - RAR
- Navarro, Frenk, White (1996) - NFW
- Burkert (1995) - Burkert profile
- Cranmer (2023) - PySR

---

## 2. Data

### Content:
- SPARC: 175 disk galaxies with Spitzer 3.6μm photometry
- Rotation curves from HI and Hα observations
- Mass models: Vgas, Vdisk, Vbul at M/L = 1
- Data quality: 3391 data points, all used (no filtering)
- Quality flags for transparency

### Table 1: Data summary
| Quantity | Range | Mean | Median |
|----------|-------|------|--------|
| R (kpc) | 0.08 - 108.3 | 7.2 | 4.1 |
| Vobs (km/s) | 1.4 - 383 | 96.3 | 85.7 |
| g_obs (m/s²) | 8e-13 - 1.9e-8 | 2.1e-9 | 8.5e-10 |
| g_bar (m/s²) | 8.9e-13 - 1.1e-8 | 1.3e-9 | 5.2e-10 |

---

## 3. Methods

### 3.1 Symbolic Regression with PySR
- PySR configuration: binary ops (+, -, *, /, ^), unary ops (exp, log, sqrt, abs)
- Constraints: exponent must be constant, prevent nested exp/log
- Complexity weighting: / (2), ^ (2), exp (3), log (3), sqrt (2)
- 500 iterations, 15 populations, L2 loss
- Train/test split by galaxy (80/20) to prevent data leakage

### 3.2 Radial Acceleration Relation
- Compute g_obs = Vobs²/R, g_bar = Vbar²/R
- PySR in log space: log10(g_obs) = f(log10(g_bar))
- Compare with McGaugh+2016: g_obs = g_bar / (1 - exp(-√(g_bar/g†)))

### 3.3 Mass-to-Light Ratio Optimization
- Grid search over Υ_disk ∈ [0.2, 1.0], Υ_bul ∈ [0.2, 1.0]
- Objective: minimize RAR scatter with fixed slope (0.666)
- Scipy optimization for refinement

### 3.4 DM Halo Profile Discovery
- Compute Vdm² = Vobs² - Vbar² with optimal M/L
- PySR features: log10(R), log10(Vgas), log10(Vdisk), log10(Vbul), SB, D
- Target: log10(Vdm)
- Compare with NFW and Burkert profiles fitted per galaxy

---

## 4. Results

### 4.1 Radial Acceleration Relation

**PySR best equation:**
```
log10(g_obs) = 0.666 × log10(g_bar) - 3.252
→ g_obs = 5.60 × 10⁻⁴ × g_bar^(2/3)
```

**Table 2: RAR comparison**
| Metric | PySR (this work) | McGaugh+2016 |
|--------|:---:|:---:|
| R² | 0.872 | 0.772 |
| RMSE | 0.199 | 0.266 |
| MAE | 0.145 | 0.210 |

**Key finding:** Power-law RAR fits better than exponential form. The exponent 2/3 ≈ 0.666 is suggestive of a fundamental scaling relation.

### 4.2 Mass-to-Light Ratios

**Optimal values:**
- Υ_disk = 0.47 ± 0.05 (consistent with stellar population models)
- Υ_bul = 1.04 ± 0.10

**Impact:**
- Negative DM points: 31.1% → 11.0% (68% reduction)
- RAR scatter: unchanged (relation is robust)

### 4.3 DM Halo Profile

**PySR best equation:**
```
log10(Vdm) = 0.355 × (log10(R) + log10(Vdisk) + 2.72)
→ Vdm ∝ (R × Vdisk)^0.355
```

**Table 3: Profile comparison (167 galaxies)**
| Profile | Mean RMS | Median RMS | Better fit |
|---------|:---:|:---:|:---:|
| NFW | 8.5 km/s | 6.2 km/s | 46 (28%) |
| Burkert | 7.3 km/s | 4.4 km/s | 121 (72%) |

**Key finding:** Burkert (cored) profile fits significantly better than NFW (cuspy), consistent with observations of low surface brightness galaxies.

---

## 5. Discussion

### 5.1 Physical Interpretation of RAR
- Power-law form g_obs ∝ g_bar^(2/3) vs McGaugh's exponential
- Connection to MOND: deep MOND regime predicts g_obs ∝ √(g_bar · a0)
- Our exponent 0.666 vs MOND's 0.5 — significant difference
- Possible explanations: transition regime, M/L uncertainties, or new physics

### 5.2 M/L Ratios and Stellar Populations
- Υ_disk = 0.47 consistent with Bell+2003 at 3.6μm
- Υ_bul = 1.04 consistent with older stellar populations in bulges
- RAR-based optimization provides independent M/L estimate

### 5.3 DM Halo Profiles and Galaxy Formation
- Burkert > NFW for 72% of galaxies: supports cored DM profiles
- Implications for DM particle physics: SIDM, fuzzy DM, etc.
- PySR-discovered form: Vdm ∝ (R · Vdisk)^0.355
- Suggests DM content is tightly coupled to baryonic disk

### 5.4 Comparison with Previous Work
- Li+2018: similar RAR analysis with different fitting functions
- Katz+2017: M/L optimization from RAR
- Read+2016: core/cusp problem in dwarf galaxies

### 5.5 Limitations
- M/L optimization assumes universal RAR
- PySR may not find globally optimal equation
- Systematic uncertainties in distance and inclination

---

## 6. Conclusion

### Key findings:
1. PySR discovers power-law RAR: g_obs ∝ g_bar^(2/3) (R² = 0.872)
2. Optimal M/L: Υ_disk = 0.47, Υ_bul = 1.04
3. DM profile: Vdm ∝ (R · Vdisk)^0.355
4. Burkert profile fits 72% of galaxies better than NFW

### Outlook:
- Apply to cosmological simulations (Illustris, EAGLE)
- Extend to individual galaxy fits
- Connect with particle DM models
- Open-source code and data for reproducibility

---

## Figures

1. **fig1_rar_discovery.png** — RAR scatter plot + residuals
2. **fig2_ml_optimization.png** — M/L grid search
3. **fig3_dm_profile.png** — DM profile analysis
4. **fig4_summary.png** — Summary of results

---

## Code and Data Availability

All code is available at: https://github.com/...
SPARC data: http://astroweb.cwru.edu/SPARC/
PySR: https://github.com/MilesCranmer/PySR
