# Implementation Plan: Symbolic Regression of SPARC Rotation Curves

## Target Journal: SciPost Core (Astrophysics)

---

## Overview

This project uses **PySR** (symbolic regression) to discover mathematical relationships from the **SPARC** (Spitzer Photometry & Accurate Rotation Curves) database of 175 disk galaxies. The project has two main parts:

1. **Radial Acceleration Relation (RAR):** Discover the relationship between observed acceleration `g_obs` and baryonic acceleration `g_bar`
2. **Dark Matter Halo Profile:** Discover the functional form of dark matter contribution `Vdm` as a function of radius

---

## Phase 0: Environment Setup

### Tasks:
- [ ] Install required packages: `pysr`, `pandas`, `matplotlib`, `seaborn`, `scipy`
- [ ] Verify PySR installation works
- [ ] Create project directory structure:
  ```
  d:/pysr_sparc/
  ├── sparc/                    # Raw data (already exists)
  ├── notebooks/                # Jupyter notebooks for exploration
  ├── src/                      # Python scripts
  │   ├── data_loader.py        # SPARC data parsing
  │   ├── rar_pysr.py           # PySR for RAR
  │   ├── ml_optimizer.py       # M/L optimization
  │   ├── dm_profile_pysr.py    # PySR for DM halo
  │   └── visualization.py      # Plotting utilities
  ├── output/                   # Generated figures and results
  │   ├── figures/
  │   └── pysr_models/
  └── plans/                    # Planning documents
  ```

### Mode: Code
### Dependencies to install:
```bash
pip install pysr pandas matplotlib seaborn scipy jupyter
```

---

## Phase 1: Data Preparation

### Tasks:
- [ ] Parse `sparc/MassModels_Lelli2016c.mrt` into pandas DataFrame
  - Columns: ID, D, R, Vobs, e_Vobs, Vgas, Vdisk, Vbul, SBdisk, SBbul
  - Handle fixed-width format (bytes 1-11, 13-18, 20-25, etc.)
- [ ] Compute derived quantities:
  - `Vbar = sqrt(Vgas^2 + Vdisk^2 + Vbul^2)` — baryonic velocity
  - `g_obs = Vobs^2 / R` — observed acceleration (convert to m/s^2)
  - `g_bar = Vbar^2 / R` — baryonic acceleration (convert to m/s^2)
  - `Vdm = sqrt(Vobs^2 - Vbar^2)` — dark matter velocity (where Vobs > Vbar)
- [ ] Data quality filtering:
  - Remove rows where Vobs^2 < Vbar^2 (unphysical)
  - Remove rows with negative Vgas^2 (some have negative values)
  - Flag high uncertainty points (e_Vobs / Vobs > threshold)
- [ ] Create per-galaxy summary statistics:
  - Vflat (flat rotation velocity)
  - R_opt (optical radius)
  - Morphological type indicators

### Mode: Code
### Key file: `src/data_loader.py`

---

## Phase 2: RAR Discovery with PySR

### Tasks:
- [ ] Prepare training data:
  - Feature: `g_bar` (and possibly `log10(g_bar)`)
  - Target: `g_obs`
  - Split: 80% train / 20% test (by galaxy, not by row — avoid data leakage)
- [ ] Configure PySR for RAR:
  ```python
  from pysr import PySRRegressor
  
  model = PySRRegressor(
      niterations=100,
      binary_operators=["+", "-", "*", "/", "^"],
      unary_operators=["exp", "log", "sqrt", "abs"],
      complexity_of_operators={"/": 2, "^": 2, "exp": 3, "log": 3, "sqrt": 2},
      maxsize=20,
      populations=15,
      model_selection="best",
      loss="L2",
      verbosity=1,
      parsimony=0.001,
  )
  ```
- [ ] Run PySR and collect best equations
- [ ] Evaluate results:
  - Compare with McGaugh+2016 RAR: `g_obs = g_bar / (1 - exp(-sqrt(g_bar / g_dagger)))`
  - Compute R^2, RMSE, AIC/BIC for each candidate
  - Check residuals vs galaxy properties
- [ ] Select best symbolic equation
- [ ] Save PySR model and equation

### Mode: Code
### Key file: `src/rar_pysr.py`
### Expected output: Symbolic equation for RAR + comparison plots

---

## Phase 3: Mass-to-Light Ratio Optimization

### Tasks:
- [ ] Define optimization objective:
  - Minimize scatter in RAR relation by adjusting M/L_disk and M/L_bul
  - Scatter metric: RMS of `log10(g_obs) - log10(g_bar_predicted)` where g_bar_predicted comes from best RAR equation
- [ ] Grid search over M/L_disk ∈ [0.2, 1.0], M/L_bul ∈ [0.2, 1.0]
  - Step size: 0.05
  - For each (M/L_disk, M/L_bul), recompute Vbar and g_bar
- [ ] Find optimal M/L values
- [ ] Recompute Vdm with optimal M/L
- [ ] Validate: check if optimal M/L values are physically reasonable

### Mode: Code
### Key file: `src/ml_optimizer.py`
### Expected output: Optimal M/L values + refined Vdm

---

## Phase 4: DM Halo Profile Discovery with PySR

### Tasks:
- [ ] Prepare training data:
  - Features: `R`, `Vgas`, `Vdisk`, `Vbul`, `SBdisk`, `SBbul`, `D`
  - Target: `Vdm` (from Phase 3 with optimal M/L)
  - Normalize features
- [ ] Configure PySR for DM profile:
  ```python
  model = PySRRegressor(
      niterations=100,
      binary_operators=["+", "-", "*", "/", "^"],
      unary_operators=["exp", "log", "sqrt"],
      complexity_of_operators={"/": 2, "^": 2, "exp": 3, "log": 3, "sqrt": 2},
      maxsize=25,
      populations=15,
      model_selection="best",
      loss="L2",
      verbosity=1,
  )
  ```
- [ ] Run PySR (may need more iterations than RAR due to complexity)
- [ ] Evaluate results:
  - Compare with NFW, Burkert, Einasto profiles
  - Fit known profiles to same data for comparison
  - Compute R^2, RMSE for each
- [ ] Select best symbolic equation for DM halo
- [ ] Analyze per-galaxy fits vs global fit

### Mode: Code
### Key file: `src/dm_profile_pysr.py`
### Expected output: Symbolic equation for DM halo profile + comparison with known profiles

---

## Phase 5: Visualization and Analysis

### Tasks:
- [ ] Create figures for paper:
  - **Figure 1:** `g_obs` vs `g_bar` scatter plot with PySR fit (RAR)
  - **Figure 2:** Residuals of PySR RAR vs McGaugh+2016 RAR
  - **Figure 3:** RAR scatter as function of M/L — finding optimal values
  - **Figure 4:** `Vdm` vs `R` for representative galaxies with PySR fit
  - **Figure 5:** Comparison: PySR DM profile vs NFW vs Burkert vs Einasto
  - **Figure 6:** Parameter distributions across galaxy sample
  - **Figure 7:** PySR equation complexity vs accuracy trade-off
- [ ] Statistical analysis:
  - Bootstrap uncertainties on PySR coefficients
  - Galaxy-to-galaxy scatter analysis
  - Correlation analysis between residuals and galaxy properties
- [ ] Export high-resolution figures (PDF, PNG)

### Mode: Code
### Key file: `src/visualization.py`

---

## Phase 6: Paper Writing

### Tasks:
- [ ] Write paper sections:
  - **Abstract** (200 words)
  - **1. Introduction** — Dark matter problem, RAR, symbolic regression
  - **2. Data** — SPARC database description
  - **3. Methods** — PySR, data processing, M/L optimization
  - **4. Results** — RAR discovery, M/L optimization, DM halo profile
  - **5. Discussion** — Physical interpretation, comparison with literature
  - **6. Conclusion** — Summary and outlook
  - **References**
- [ ] Create supplementary material:
  - Jupyter notebook with full reproducible analysis
  - PySR model files
  - Data files
- [ ] Format for SciPost Core
- [ ] Internal review and proofreading

### Mode: Architect (planning) + Code (writing)

---

## Timeline Estimate (Sessions)

| Phase | Sessions | Dependencies |
|-------|----------|--------------|
| Phase 0: Setup | 1 | None |
| Phase 1: Data Prep | 1 | Phase 0 |
| Phase 2: RAR PySR | 2 | Phase 1 |
| Phase 3: M/L Opt | 1 | Phase 2 |
| Phase 4: DM PySR | 2-3 | Phase 3 |
| Phase 5: Viz | 1-2 | Phase 2, 4 |
| Phase 6: Paper | 2-3 | All above |
| **Total** | **~10-13** | |

---

## Key Risks and Mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| PySR doesn't find good RAR equation | Low — RAR is well-known | Start with simple operators, increase complexity gradually |
| M/L optimization doesn't converge | Medium | Use physically motivated bounds, try multiple optimization methods |
| DM halo profile too complex for PySR | Medium | Use per-galaxy fits first, then meta-analysis |
| PySR runtime too long | Low | Use smaller populations, fewer iterations for initial runs |
| Paper scope too large | Low | Can split into two papers if needed |

---

## Data Flow Diagram

```mermaid
flowchart TD
    A[SPARC .mrt file] --> B[data_loader.py]
    B --> C[pandas DataFrame]
    C --> D[Compute g_obs, g_bar, Vbar]
    D --> E[rar_pysr.py]
    E --> F[PySR RAR equation]
    F --> G[ml_optimizer.py]
    G --> H[Optimal M/L values]
    H --> I[Refined Vdm]
    I --> J[dm_profile_pysr.py]
    J --> K[PySR DM profile equation]
    F --> L[visualization.py]
    K --> L
    L --> M[Paper figures]
    M --> N[SciPost Core submission]
```
