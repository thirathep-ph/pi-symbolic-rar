# Roadmap v2: Cross-Survey Universal Function + Enhanced Methodology

> **Goal:** Transform the paper from "SPARC-only universal function" to **"A Cross-Survey Universal DM-Baryon Scaling Relation from Physically-Constrained Symbolic Regression"**
> **Timeline:** ~3–4 months (Phases 1–5)
> **Target:** SciPost Astronomy Core (Q1)

---

## Summary of Enhancements

| Component | Before | After | Novelty |
|-----------|--------|-------|---------|
| M/L optimization | Global grid search (Υ=0.47/1.04) | Per-galaxy Bayesian MCMC | ⭐⭐⭐⭐ |
| PySR symbolic regression | Standard PySR | Physically-constrained (dimensional prior in loss) | ⭐⭐⭐⭐⭐ |
| Universal function | SPARC only (175 gal) | SPARC + MaNGA + SAMI cross-survey | ⭐⭐⭐⭐⭐ |
| Statistical model | Separate fits | Hierarchical Bayesian (common α, survey-specific A) | ⭐⭐⭐⭐ |
| Validation | Internal (CV, bootstrap) | Cross-survey prediction (train SPARC → predict MaNGA) | ⭐⭐⭐⭐⭐ |
| Specialized tools | PySR | PySR + Buckingham Pi + NumPyro/JAX + Marvin | ⭐⭐⭐⭐ |

---

## Phase 1: Per-Galaxy Bayesian M/L Optimization

**Duration:** 2–3 weeks
**Goal:** Replace global Υ=0.47/1.04 with per-galaxy Bayesian MCMC posteriors

### Tasks

1. Choose Bayesian framework: **NumPyro** (JAX-based, differentiable HMC)
2. Define model per galaxy:
   - Likelihood: observed V_obs vs model V_model(Υ_disk, Υ_bul) from SPARC data
   - Priors: Υ_disk ~ LogNormal(0.5, 0.3), Υ_bul ~ LogNormal(1.0, 0.5)
   - Sampler: NUTS (No-U-Turn Sampler), 4 chains, 1000 warmup + 2000 samples
3. Implement `src/analysis/bayesian_ml.py`
4. Run on 175 SPARC galaxies (parallel)
5. Validation: check posteriors overlap with physical expectations
6. Output: per-galaxy Υ posteriors → recompute V_DM, g_bar, Π₁, Π₂ for each

### Key files
- `src/analysis/bayesian_ml.py` — new script
- `data/bayesian_ml_results.json` — per-galaxy posteriors

### Dependency
- NumPyro + JAX (`pip install numpyro jax jaxlib`)
- SPARC data (already parsed by `data/load_sparc.py`)

---

## Phase 2: Physically-Constrained PySR

**Duration:** 2–3 weeks
**Goal:** Integrate Buckingham Pi dimensional constraints INTO the PySR search

### Tasks

1. Modify PySR search (or wrap it):
   - Standard PySR searches: `V_DM = f(R, V_gas, V_disk, V_bul, g_bar, ...)`
   - Constrained PySR: force equation to be expressible as Π₁ = f(Π₂)
   - Approach: pass Π₁ as target, Π₂ as feature — but this changes the problem
   - Better: search in raw variables, add dimensional consistency penalty to loss
     - `loss = MSE + λ × Π₁_violation` where Π₁_violation measures deviation from Buckingham Pi form
     - Or: transform variables to Π₁, Π₂ BEFORE PySR — trivial but philosophically different
   - Actually simplest: just run PySR on (Π₁, Π₂) directly — this IS the physically-constrained version since variables already encode dimensional constraints

2. Run PySR on dimensionless variables (Π₁ vs Π₂) with custom operators:
   - Operators: +, -, *, /, ^, exp, log, sqrt (standard)
   - No need for constants with dimensions (since Π₁, Π₂ are dimensionless)

3. Compare unconstrained vs constrained versions:
   - Unconstrained: PySR on raw (V_DM vs R, V_gas, V_disk, ...)
   - Constrained: PySR on (Π₁ vs Π₂)
   - Show constrained gives simpler, more interpretable equations

4. Output: best dimensionless equation, comparison table

### Key files
- `src/analysis/dimensional_pysr.py` — enhanced from placeholder
- `output/pysr_dimensionless_model.pkl`

### Dependency
- PySR (already installed)

---

## Phase 3: MaNGA + SAMI Data Pipeline

**Duration:** 3–4 weeks
**Goal:** Get rotation curve data from MaNGA and SAMI, compute Π₁, Π₂

### Strategy
Skip raw IFU pipeline. Use **existing rotation velocity catalogs**:

- **MaNGA DynPop** (Aquino-Ortíz+2020): rotation velocity V_rot, velocity dispersion σ, effective radius R_e for ~4000 galaxies with reliable kinematics
- **SAMI Galaxy Survey**: rotation velocity V_rot, stellar velocity dispersion, R_e for ~3000 galaxies

### Tasks

1. Download MaNGA DynPop catalog:
   - URL: SDSS DR17 value-added catalogs
   - Fields needed: plateifu, redshift, V_rot, e_V_rot, R_e, M_star, b/a
   - Save to `data/manga/manga_dynpop.csv`

2. Download SAMI catalog:
   - URL: SAMI Galaxy Survey DR3
   - Fields needed: ID, V_rot, e_V_rot, R_e, M_star, b/a
   - Save to `data/sami/sami_catalog.csv`

3. Compute Π₁, Π₂ for each:
   - Π₂ = V_rot² / R_e / a₀ (a₀ = 1.2e-10 m/s²)
   - Π₁ = V_DM / V_bar — BUT MaNGA has no HI/gas decomposition
   - Approximation: for gas-poor galaxies (red, high M_star), V_bar ≈ V_rot × (1 - f_DM)
   - Better: use stellar mass + R_e to estimate baryonic contribution
   - Conservative: only use stellar-dominated galaxies where gas fraction < 20%

4. Write pipeline: `src/data/manga_pipeline.py`, `src/data/sami_pipeline.py`

5. Output: processed catalogs with Π₁, Π₂ columns

### Key files
- `data/manga/manga_dynpop.csv`
- `data/sami/sami_catalog.csv`
- `src/data/manga_pipeline.py`
- `src/data/sami_pipeline.py`
- `src/data/download_manga.py` — fix broken URLs
- `src/data/load_manga.py` — rewrite from stub
- `src/data/track1_manga.py` — rewrite from stub

### Dependency
- `astroquery` for SDSS/SAMI data access
- `requests` for URL downloads

---

## Phase 4: Hierarchical Bayesian Cross-Survey Model

**Duration:** 3–4 weeks
**Goal:** Jointly fit Π₁ = A_survey × Π₂^(α) across SPARC, MaNGA, SAMI

### Model

```
Level 1: Π₁ᵢ ~ LogNormal(μᵢ, σ_survey)
Level 2: μᵢ = log(A_survey) + α × log(Π₂ᵢ)
Level 3: α ~ Normal(μ_α, σ_α)  [common shape]
          log(A_survey) ~ Normal(μ_A, σ_A)  [survey-specific normalization]
          σ_survey ~ HalfNormal(0.5)  [survey-specific scatter]
```

### Tasks

1. Implement hierarchical model in NumPyro
2. Run MCMC (NUTS, 4 chains, 1000+2000)
3. Posterior checks:
   - R_hat < 1.01 for all parameters
   - Effective sample size > 500
4. Model comparison:
   - Model 1: common α + A (full pooling)
   - Model 2: common α, survey-specific A (partial pooling) ← preferred
   - Model 3: all survey-specific (no pooling)
   - Compare via WAIC/LOO
5. Cross-survey prediction:
   - Fit on SPARC, predict MaNGA Π₁
   - Compare predicted vs observed
   - R² prediction metric
6. Output: posterior distributions, prediction results

### Key files
- `src/stats/hierarchical_model.py`
- `output/hierarchical_model_results.json`
- `output/cross_survey_prediction_results.json`

### Dependency
- NumPyro + JAX (shared with Phase 1)

---

## Phase 5: Paper Rewrite + Figures

**Duration:** 2–3 weeks
**Goal:** Rewrite paper with cross-survey story, new figures

### New narrative

**Title:** "A Cross-Survey Universal Dark Matter-Baryon Scaling Relation from Physically-Constrained Symbolic Regression"

**Story:**
1. Dimensional analysis → Π₁ = φ(Π₂) is the only allowed form
2. Physically-constrained symbolic regression confirms Π₁ = A × Π₂^α
3. Cross-survey validation: SPARC + MaNGA + SAMI all consistent
4. Hierarchical Bayesian model: α common across surveys, A varies (M/L systematics)
5. Prediction-based validation: SPARC predicts MaNGA
6. Per-galaxy diversity is real (σ = 0.33) — independent of survey
7. DM profiles: cored (Burkert 59%) consistent with sub-linear coupling γ = 0.40

### New figures
1. **Universal function per survey** (3 panels: SPARC, MaNGA, SAMI)
2. **Hierarchical model posteriors** (α, A_survey, σ_survey)
3. **Cross-survey prediction** (SPARC → MaNGA parity plot)
4. **Per-galaxy exponents across surveys** (distribution comparison)

### Section additions
- **Methods 2.3:** Hierarchical Bayesian model description
- **Results 3.4:** Cross-survey validation
- **Results 3.5:** Prediction-based validation
- **Discussion:** Compare survey systematics

### Key files
- `paper/paper_v2.tex`
- `output/figures/` (new figure set)

---

## Appendix: Tools Stack

| Tool | Purpose | When |
|------|---------|------|
| **PySR** | Symbolic regression on Π₁ vs Π₂ | Phase 2 |
| **NumPyro + JAX** | Bayesian MCMC (per-galaxy + hierarchical) | Phase 1, 4 |
| **Marvin** (optional) | MaNGA data access via SDSS API | Phase 3 |
| **Galpy** (optional) | Dynamical models for mass decomposition | Phase 3 |
| **Astropy** | Units, cosmology, coordinate transforms | All phases |
| **Matplotlib + NumPy + SciPy + Pandas** | Standard data analysis | All phases |
