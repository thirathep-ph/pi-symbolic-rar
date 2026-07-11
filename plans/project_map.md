# Project Mindmap & Workflow: PySR + SPARC Galaxy Rotation Curves

> **Last updated:** 2026-06-23  
> **Target Journal:** SciPost Astronomy Core (Q1)  
> **Data:** SPARC — 175 disk galaxies, 3391 data points (Lelli+2016)

---

## 1. Project Overview

### What is this project?

This project uses **PySR (symbolic regression)** — a machine learning technique that discovers interpretable mathematical equations from data — to study the **dark matter problem** in galaxy rotation curves. Instead of assuming a functional form (like NFW or MOND), we let the data speak.

### Main Research Questions

| # | Question | Status |
|---|----------|--------|
| Q1 | What is the functional form of the **Radial Acceleration Relation (RAR)**? | Answered |
| Q2 | Does the RAR vary **per galaxy**? Can galaxies be classified by their RAR exponent? | Answered |
| Q3 | What physical parameters explain RAR exponent variation? | Largely null result |
| Q4 | What is the best-fitting **dark matter halo profile** for SPARC galaxies? | Answered |
| Q5 | Can PySR discover a **direct formula** for DM velocity from baryonic features? | Answered |
| Q6 | Is the RAR exponent consistent with **Newtonian gravity**? | Partially (83% pass) |
| Q7 | What is the connection between RAR and the **Tully-Fisher relation**? | Explored |
| Q8 | Can we derive a **cosmological equation** unifying RAR + DM profiles? | Not yet run |

---

## 2. Mindmap — How Everything Connects

### 2.1 High-Level Mindmap (ASCII)

```
                            ┌─────────────────────────────────┐
                            │      SPARC RAW DATA (.mrt)       │
                            │   175 galaxies, 3391 rows        │
                            └───────────────┬─────────────────┘
                                            │
                            ┌───────────────▼─────────────────┐
                            │     src/data/load_sparc.py       │
                            │  Parse → DataFrame → Derived qts │
                            │  (g_obs, g_bar, Vdm, Vbar)       │
                            └───────────────┬─────────────────┘
                                            │
            ┌───────────────┬───────────────┼───────────────┬───────────────┐
            │               │               │               │               │
   ┌────────▼──────┐ ┌──────▼──────┐ ┌──────▼──────┐ ┌──────▼──────┐ ┌──────▼──────┐
   │  RAR ANALYSIS │ │ M/L OPTIM   │ │ DM PROFILES │ │ PER-GALAXY  │ │ ADVANCED    │
   └───────┬───────┘ └──────┬──────┘ └──────┬──────┘ └──────┬──────┘ └──────┬──────┘
           │                │               │               │               │
   ┌───────▼───────┐       │        ┌──────▼──────┐ ┌──────▼──────┐ ┌──────▼──────┐
   │ rar_pysr.py   │       │        │dm_profile_  │ │per_galaxy_  │ │gravity_     │
   │ → 0.664 power │       │        │pysr.py      │ │novelty.py   │ │derivation.py│
   │   law (R²=.875)│       │        │→ Burkert 59%│ │→ 3 clusters │ │→ 83% pass   │
   └───────┬───────┘       │        └──────┬──────┘ └──────┬──────┘ └─────────────┘
           │               │               │               │
   ┌───────▼───────┐       │        ┌──────▼──────┐ ┌──────▼──────┐
   │ rar_pysr_     │       │        │dm_profile_  │ │physical_    │
   │ comparison.py │       │        │discovery.py │ │analysis.py  │
   │ → log vs norm │       │        │→ Vdm=f(...)  │ │→ NULL result│
   └───────────────┘       │        │  (R²=.964)   │ └─────────────┘
                           │        └──────────────┘
                    ┌──────▼──────┐        │
                    │ml_optimizer │        │
                    │→ Υ_d=0.47   │────────┘
                    │  Υ_b=1.04   │
                    └─────────────┘
                           │
            ┌──────────────┼──────────────┐
            │              │              │
   ┌────────▼──────┐ ┌────▼─────┐ ┌──────▼──────┐
   │ BAYESIAN      │ │ROBUSTNESS│ │ STATISTICAL │
   │ bayesian_     │ │robustness│ │ statistical_│
   │ analysis.py   │ │_checks.py│ │ analysis.py │
   │ bayesian_v2.py│ │          │ │ → BIC/AIC   │
   │ → MCMC chains │ │ → CV     │ └─────────────┘
   └───────────────┘ └──────────┘
            │
   ┌────────▼──────────────────────────────────────────────┐
   │              INTERPRETATION LAYER                      │
   │  interpret_dm.py → geometric mean interpretation      │
   │  insight_analysis.py → residuals, MOND nu(x)          │
   │  radial_dm_analysis.py → radial RAR + RAR vs DM        │
   │  rar_tf_analysis.py → RAR→TF connection               │
   └────────────────────────┬──────────────────────────────┘
                            │
               ┌────────────▼────────────┐
               │   UNRUN ADVANCED ANALYSIS│
               │  cosmological_equation   │
               │  final_pysr (22 features)│
               │  dimensional_pysr        │
               │  galactic_natural_units  │
               │  track2_theory           │
               │  track3_eagle            │
               └─────────────────────────┘
                            │
               ┌────────────▼────────────┐
               │   MANGA/SAMI EXTENSION   │
               │  download_manga.py       │
               │  load_manga.py           │
               │  track1_manga.py         │
               └─────────────────────────┘
                            │
               ┌────────────▼────────────┐
               │   PAPER (paper.tex)      │
               │   FIGURES (18 .png)      │
               └─────────────────────────┘
```

### 2.2 Dependency Graph (Mermaid)

```mermaid
flowchart TD
    subgraph DATA["Data Layer"]
        A["SPARC .mrt files"] --> B["load_sparc.py"]
        B --> C["DataFrame + derived quantities"]
    end

    subgraph RAR["RAR Analysis Track"]
        C --> D["rar_pysr.py<br/>log10(g_obs) = 0.664·log10(g_bar) - 3.128"]
        C --> E["rar_pysr_comparison.py<br/>Log vs normalized"]
        D --> F["ml_optimizer.py<br/>Υ_disk=0.47, Υ_bul=1.04"]
        D --> G["rar_tf_analysis.py<br/>RAR→TF connection"]
    end

    subgraph DM["DM Profile Track"]
        C --> H["dm_profile_pysr.py<br/>Burkert 59%, SIDM 16%, NFW 13%"]
        F --> I["dm_profile_discovery.py<br/>Vdm = f(Vobs, Vdisk, Vbul)<br/>R²=0.964"]
        I --> J["dm_profile_deep.py<br/>Einasto + SIDM deep analysis"]
    end

    subgraph PG["Per-Galaxy Track"]
        C --> K["per_galaxy_novelty.py<br/>3 clusters: 0.47, 0.77, 1.79"]
        K --> L["physical_analysis.py<br/>Null results"]
        K --> M["per_galaxy_analysis.py<br/>Per-galaxy + simulations"]
    end

    subgraph STAT["Statistical Validation"]
        D --> N["bayesian_analysis.py<br/>bayesian_v2.py<br/>MCMC fitting"]
        D --> O["robustness_checks.py<br/>Cross-validation"]
        D --> P["statistical_analysis.py<br/>BIC/AIC comparison"]
        H --> N
        K --> O
    end

    subgraph INTERP["Interpretation Layer"]
        D --> Q["gravity_derivation.py<br/>PySR vs Newton (83%, corr=0.967)"]
        I --> R["interpret_dm.py<br/>Geometric mean interpretation"]
        K --> S["insight_analysis.py<br/>Residuals, MOND nu(x)"]
        D --> T["radial_dm_analysis.py<br/>Radial RAR + RAR vs DM"]
    end

    subgraph UNRUN["Unrun Advanced Analysis"]
        U["cosmological_equation.py<br/>9 features + constants"]
        V["final_pysr.py<br/>22 dimensionless features"]
        W["dimensional_pysr.py<br/>Dimensional analysis"]
        X["galactic_natural_units.py<br/>Natural unit system"]
        Y["track2_theory.py<br/>RAR exponent theory"]
        Z["track3_eagle.py<br/>EAGLE simulation comparison"]
    end

    subgraph EXT["Future Data"]
        AA["download_manga.py<br/>load_manga.py<br/>track1_manga.py"]
    end

    subgraph OUTPUT["Output"]
        D --> FIG["visualization.py<br/>18 publication figures"]
        H --> FIG
        K --> FIG
        FIG --> PAPER["paper.tex<br/>SciPost Core"]
    end

    style DATA fill:#e1f5fe
    style RAR fill:#f3e5f5
    style DM fill:#e8f5e9
    style PG fill:#fff3e0
    style STAT fill:#fce4ec
    style INTERP fill:#e8eaf6
    style UNRUN fill:#f5f5f5
    style EXT fill:#fff9c4
    style OUTPUT fill:#e0f2f1
```

---

## 3. Workflow Diagram — Data Pipeline

```mermaid
flowchart LR
    subgraph RAW["Raw Data"]
        SPARC["SPARC_Lelli2016c.mrt<br/>175 galaxies, 3391 rows"]
        MASS["MassModels_Lelli2016c.mrt<br/>Mass decomposition"]
    end

    subgraph PREP["Data Preparation"]
        LOAD["load_sparc.py<br/>Parse fixed-width format"]
        DERIVE["Compute derived quantities<br/>Vbar = √(Vgas²+Vdisk²+Vbul²)<br/>g_obs = Vobs²/R<br/>g_bar = Vbar²/R<br/>Vdm = √(Vobs²-Vbar²)"]
        FILTER["Quality filtering<br/>Remove unphysical rows<br/>Flag high-uncertainty"]
    end

    subgraph FEAT["Feature Engineering"]
        LOG["Log-space features<br/>log10(g_bar), log10(R)<br/>log10(Vgas), log10(Vdisk)"]
        NORM["Normalized features<br/>Vobs/Vdisk, R/Ropt"]
        PHYS["Physical constants<br/>G, c, a0 (MOND)"]
    end

    subgraph MOD["PySR Models"]
        RAR_MOD["rar_pysr.py<br/>PySRRegressor<br/>niter=500, 15 pops<br/>→ Power law equation"]
        DM_MOD["dm_profile_discovery.py<br/>PySRRegressor<br/>Multi-feature → Vdm formula"]
        OPT_MOD["ml_optimizer.py<br/>Grid search + scipy<br/>→ Optimal M/L ratios"]
    end

    subgraph VAL["Validation"]
        BAYES["bayesian_analysis.py<br/>MCMC posterior sampling"]
        ROBUST["robustness_checks.py<br/>k-fold CV, bootstrap"]
        STAT["statistical_analysis.py<br/>BIC/AIC model comparison"]
    end

    subgraph RES["Results"]
        RAR_RES["RAR: g_obs ∝ g_bar^0.664<br/>R² = 0.875"]
        ML_RES["M/L: Υ_disk=0.47<br/>Υ_bul=1.04"]
        DM_RES["DM: Vdm = f(Vobs,Vdisk,Vbul)<br/>R² = 0.964"]
        PROF_RES["Profiles: Burkert 59%<br/>Cored > Cuspy"]
        PG_RES["3 galaxy clusters<br/>Exponents: 0.47, 0.77, 1.79"]
    end

    subgraph OUT["Output"]
        FIG["visualization.py<br/>18 publication figures"]
        PAPER["paper.tex<br/>SciPost Core submission"]
    end

    SPARC --> LOAD
    MASS --> LOAD
    LOAD --> DERIVE
    DERIVE --> FILTER
    FILTER --> LOG
    FILTER --> NORM
    FILTER --> PHYS
    LOG --> RAR_MOD
    LOG --> DM_MOD
    NORM --> DM_MOD
    PHYS --> DM_MOD
    RAR_MOD --> OPT_MOD
    OPT_MOD --> DM_MOD
    RAR_MOD --> BAYES
    RAR_MOD --> ROBUST
    RAR_MOD --> STAT
    DM_MOD --> BAYES
    DM_MOD --> ROBUST
    RAR_MOD --> RAR_RES
    OPT_MOD --> ML_RES
    DM_MOD --> DM_RES
    DM_MOD --> PROF_RES
    RAR_MOD --> PG_RES
    RAR_RES --> FIG
    ML_RES --> FIG
    DM_RES --> FIG
    PROF_RES --> FIG
    PG_RES --> FIG
    FIG --> PAPER
```

---

## 4. Status Table — All Scripts

### 4.1 Analysis Scripts

| Script | Status | Key Output | Notes |
|--------|:------:|------------|-------|
| `src/analysis/rar_pysr.py` | **RUN** | `log10(g_obs) = 0.664*log10(g_bar) - 3.128` (R²=0.875) | Core RAR discovery; power-law form |
| `src/analysis/dm_profile_pysr.py` | **RUN** | Burkert 59%, SIDM 16%, Einasto 13%, NFW 13% | DM profile comparison |
| `src/analysis/dm_profile_discovery.py` | **RUN** | `Vdm = f(Vobs, Vdisk, Vbul)` (R²=0.964) | PySR DM velocity formula |
| `src/analysis/ml_optimizer.py` | **RUN** | Υ_disk=0.47, Υ_bul=1.04 | M/L optimization via scatter minimization |
| `src/analysis/per_galaxy_novelty.py` | **RUN** | 3 clusters: MOND-like (0.47), Transition (0.77), Newton-like (1.79) | K-means clustering on per-galaxy exponents |
| `src/analysis/physical_analysis.py` | **RUN** | Null results: DM fraction, surface density, B/D, TF residual all NS | Exhaustive physical parameter testing |
| `src/analysis/radial_dm_analysis.py` | **RUN** | Radial RAR + RAR vs DM profile analysis | No radial variation found |
| `src/analysis/insight_analysis.py` | **RUN` | Residual structure, regime analysis, MOND nu(x) | Deep RAR residual analysis |
| `src/analysis/gravity_derivation.py` | **RUN** | PySR vs Newtonian: 83% pass, corr=0.967 | Gravity consistency test |
| `src/analysis/interpret_dm.py` | **RUN** | Geometric mean of disk mass proxy and DM fraction | Physical interpretation of PySR formula |
| `src/analysis/robustness_dm.py` | **RUN** | M/L sensitivity, subsampling, CV results | Robustness tests for DM analysis |
| `src/analysis/re_run_all_multi_physical.py` | **RUN** | Multi-feature + physical constants re-run | Comprehensive re-analysis |
| `src/analysis/rar_pysr_comparison.py` | **WRITTEN** | — | Log space vs normalized comparison |
| `src/analysis/rar_tf_analysis.py` | **RUN** | RAR→TF connection analysis | MOND predicts TF slope best |
| `src/analysis/dm_profile_deep.py` | **WRITTEN** | — | Deep profile analysis (Einasto + SIDM) |
| `src/analysis/per_galaxy_analysis.py` | **WRITTEN** | — | Per-galaxy + simulations |
| `src/analysis/cosmological_equation.py` | **WRITTEN** | — | Multi-feature PySR with 9 features |
| `src/analysis/multi_feature_all.py` | **WRITTEN** | — | Re-run all with cosmological equation |
| `src/analysis/multi_feature_comparison.py` | **WRITTEN** | — | Single vs multi-feature comparison |
| `src/analysis/per_galaxy_multi.py` | **WRITTEN** | — | Per-galaxy with multi-feature |
| `src/analysis/final_pysr.py` | **WRITTEN** | — | Final PySR with 22 dimensionless features |
| `src/analysis/dimensional_pysr.py` | **WRITTEN** | — | Dimensional analysis PySR |
| `src/analysis/galactic_natural_units.py` | **WRITTEN** | — | Galactic natural unit system |
| `src/analysis/track2_theory.py` | **WRITTEN** | — | Theoretical model for RAR exponent variation |
| `src/analysis/track3_eagle.py` | **WRITTEN** | — | EAGLE simulation comparison |
| `src/analysis/visualization.py` | **WRITTEN** | — | Publication figures (18 panels) |

### 4.2 Statistics Scripts

| Script | Status | Key Output | Notes |
|--------|:------:|------------|-------|
| `src/stats/bayesian_analysis.py` | **RUN** | MCMC chains, posterior distributions | Initial Bayesian RAR fitting |
| `src/stats/bayesian_v2.py` | **RUN` | Bayesian evidence, improved simulations | Refined MCMC with better priors |
| `src/stats/robustness_checks.py` | **RUN** | Cross-validation results | k-fold CV, sensitivity analysis |
| `src/stats/statistical_analysis.py` | **RUN** | BIC/AIC comparison | Model selection statistics |

### 4.3 Data Scripts

| Script | Status | Key Output | Notes |
|--------|:------:|------------|-------|
| `src/data/load_sparc.py` | **RUN** | Parsed DataFrame | Core data loader |
| `src/data/download_manga.py` | **WRITTEN** | — | MANGA data downloader |
| `src/data/load_manga.py` | **WRITTEN** | — | MANGA data parser |
| `src/data/track1_manga.py` | **WRITTEN** | — | MANGA RAR analysis |

---

## 5. Results Map — Key Findings

| Finding | Evidence | Script(s) | Novelty |
|---------|----------|-----------|:-------:|
| **RAR power-law form** | `log10(g_obs) = 0.664*log10(g_bar) - 3.128`, R²=0.875 | `rar_pysr.py` | ⭐⭐ (confirms McGaugh+2016) |
| **Exponent ≈ 2/3** | 0.664 ± 0.001, MCMC 95% CI [0.663, 0.667] | `rar_pysr.py`, `bayesian_analysis.py` | ⭐⭐ |
| **MOND exponent ruled out** | p < 0.0001 vs MOND (0.5) | `bayesian_v2.py` | ⭐⭐ |
| **Newtonian exponent ruled out** | p < 0.0001 vs Newton (1.0) | `bayesian_v2.py` | ⭐⭐ |
| **Per-galaxy exponent variation** | Mean=0.729, Std=0.326, Range=[0.200, 2.321] | `per_galaxy_novelty.py` | ⭐⭐⭐⭐ |
| **3 galaxy clusters** | MOND-like (0.47), Transition (0.77), Newton-like (1.79), ANOVA p<0.0001 | `per_galaxy_novelty.py` | ⭐⭐⭐⭐ |
| **Physical null result** | DM fraction, surface density, B/D, TF residual all not significant | `physical_analysis.py` | ⭐⭐⭐ |
| **NFW concentration borderline** | r=0.224, p=0.055 with exponent | `physical_analysis.py` | ⭐⭐⭐ |
| **Cored DM profiles dominate** | Burkert 59%, Cored total 87% | `dm_profile_pysr.py` | ⭐⭐ |
| **PySR DM velocity formula** | `Vdm = f(Vobs, Vdisk, Vbul)`, R²=0.964 | `dm_profile_discovery.py` | ⭐⭐⭐⭐ |
| **Geometric mean interpretation** | Vdm ∝ √(M_disk_proxy × f_DM) | `interpret_dm.py` | ⭐⭐⭐ |
| **Gravity consistency** | 83% of galaxies pass Newtonian consistency, corr=0.967 | `gravity_derivation.py` | ⭐⭐⭐ |
| **No radial RAR variation** | Radial analysis shows no significant variation | `radial_dm_analysis.py` | ⭐⭐⭐ |
| **RAR→TF connection** | MOND predicts TF slope (4.0) best vs observed (3.5) | `rar_tf_analysis.py` | ⭐⭐⭐ |
| **MOND a0 from SPARC** | 1.20 × 10⁻¹⁰ m/s² (matches Milgrom) | `insight_analysis.py` | ⭐ |
| **Optimal M/L ratios** | Υ_disk=0.47, Υ_bul=1.04 | `ml_optimizer.py` | ⭐⭐ |
| **Negative DM reduction** | 31% → 11% with optimal M/L | `ml_optimizer.py` | ⭐⭐ |
| **Residual structure** | Structured residuals suggest missing physics | `insight_analysis.py` | ⭐⭐⭐ |

---

## 6. What's Missing

### 6.1 Analytical Gaps

| Gap | Impact | Priority |
|-----|--------|:--------:|
| **No explanation for per-galaxy exponent variation** | Core paper weakness | HIGH |
| **No high-z data** | Cannot test RAR evolution | MEDIUM |
| **No cosmological simulation comparison** | Cannot validate against ΛCDM | MEDIUM |
| **No multi-feature PySR with physical constants** | May find deeper relations | HIGH |
| **No dimensionless feature analysis** | Could reveal fundamental scaling | MEDIUM |
| **No theoretical model for exponent ≈ 2/3** | Missing physical interpretation | HIGH |
| **No per-galaxy DM profile analysis** | Galaxy-level DM diversity unexplored | MEDIUM |
| **No inclination/distance systematic analysis** | Potential biases untested | LOW |

### 6.2 Data Gaps

| Gap | Source | Status |
|-----|--------|:------:|
| **MANGA IFU data** | SDSS/MANGA | Scripts written, not run |
| **SAMI IFU data** | SAMI survey | Planned |
| **High-z rotation curves** | Various surveys | Not acquired |
| **EAGLE simulation data** | EAGLE collaboration | Script written, not run |
| **SPARC raw HI data** | Original sources | Not needed (use derived) |

### 6.3 Validation Gaps

| Gap | Description | Priority |
|-----|-------------|:--------:|
| **PySR globally optimal?** | Different runs may find different equations | MEDIUM |
| **Train/test robustness** | Need held-out galaxy validation | MEDIUM |
| **Coefficient uncertainty** | Bootstrap on PySR coefficients | LOW |
| **Alternative ML methods** | Compare with neural networks, GPR | LOW |

---

## 7. Future Options — Decision Tree

```mermaid
flowchart TD
    A["Current State:<br/>RAR + DM profiles done<br/>Per-galaxy clusters found<br/>Physical null result"] --> B{Which direction?}

    B --> C["DEEPEN: Explain the clusters"]
    B --> D["EXTEND: New data + methods"]
    B --> E["THEORIZE: Physical interpretation"]
    B --> F["PUBLISH: Write the paper now"]

    C --> C1["Run: cosmological_equation.py<br/>9 features + constants<br/>May find what drives clusters"]
    C --> C2["Run: final_pysr.py<br/>22 dimensionless features<br/>Most comprehensive search"]
    C --> C3["Run: track2_theory.py<br/>Theoretical model for exponent"]
    C1 --> C4["If successful → new paper<br/>If not → null result is finding"]

    D --> D1["Run: track3_eagle.py<br/>Compare with EAGLE simulations<br/>Requires simulation access"]
    D --> D2["Run: track1_manga.py<br/>~10k galaxies from MANGA<br/>Huge statistical power"]
    D --> D3["Run: dm_profile_deep.py<br/>Einasto + SIDM detailed fits"]
    D1 --> D4["Simulation validation<br/>Strong paper addition"]
    D2 --> D5["Large sample RAR<br/>Definitive exponent measurement"]

    E --> E1["Run: dimensional_pysr.py<br/>Buckingham Pi theorem approach"]
    E --> E2["Run: galactic_natural_units.py<br/>Natural unit system derivation"]
    E --> E3["Run: per_galaxy_multi.py<br/>Multi-feature per-galaxy"]
    E1 --> E4["If natural units emerge<br/>→ Fundamental physics insight"]

    F --> F1["Current paper is publishable<br/>Novelty: ⭐⭐⭐"]
    F --> F2["Strengthen with unrun scripts<br/>Target: ⭐⭐⭐⭐"]
    F --> F3["Split into 2 papers<br/>RAR + DM profiles<br/>Per-galaxy + interpretation"]
```

### 7.1 Option Details

| Option | What | Requires | Time | Impact |
|--------|------|----------|:----:|:------:|
| **A: Run `cosmological_equation.py`** | Multi-feature PySR with 9 features + G, c, a0 | CPU (PySR run) | 1 day | HIGH — may find cluster explanation |
| **B: Run `final_pysr.py`** | 22 dimensionless features + physical constants | CPU (PySR run) | 2-3 days | HIGH — most comprehensive search |
| **C: Run `track2_theory.py`** | Theoretical model for RAR exponent variation | Physics insight | 1 week | HIGH — if successful |
| **D: Run `track3_eagle.py`** | Compare with EAGLE cosmological simulations | EAGLE data access | 2 days | MEDIUM — strong validation |
| **E: Run `track1_manga.py`** | MANGA IFU data RAR analysis | MANGA data download | 1 week | HIGH — 10k galaxies |
| **F: Run `dm_profile_deep.py`** | Deep Einasto + SIDM profile analysis | CPU | 1 day | MEDIUM — profile details |
| **G: Run `dimensional_pysr.py`** | Buckingham Pi theorem + PySR | CPU | 1 day | MEDIUM — dimensional insight |
| **H: Run `per_galaxy_multi.py`** | Per-galaxy with multi-feature PySR | CPU | 2 days | MEDIUM — per-galaxy diversity |
| **I: Write paper now** | Current results are publishable | Writing time | 1-2 weeks | MEDIUM — get results out |
| **J: Add systematic tests** | Inclination, distance, resolution biases | Analysis time | 2-3 days | LOW — robustness |

### 7.2 Recommended Priority Order

1. **Run `cosmological_equation.py`** — highest ROI, may explain clusters
2. **Run `track2_theory.py`** — physical interpretation of exponent
3. **Run `dm_profile_deep.py`** — completes DM profile story
4. **Write paper draft** — while waiting for long runs
5. **Run `track3_eagle.py`** — simulation comparison for discussion
6. **Run `track1_manga.py`** — future extension paper

---

## 8. Output Files Inventory

### 8.1 Results (JSON)

| File | Content | Source Script |
|------|---------|---------------|
| `output/rar_pysr_model.pkl` | PySR RAR model | `rar_pysr.py` |
| `output/pysr_dm_profile_model.pkl` | PySR DM profile model | `dm_profile_pysr.py` |
| `output/ml_optimization_results.json` | Υ_disk, Υ_bul values | `ml_optimizer.py` |
| `output/statistical_analysis_results.json` | BIC/AIC comparison | `statistical_analysis.py` |
| `output/per_galaxy_novelty_results.json` | 3 cluster assignments | `per_galaxy_novelty.py` |
| `output/physical_analysis_results.json` | Null result statistics | `physical_analysis.py` |
| `output/radial_dm_analysis_results.json` | Radial RAR results | `radial_dm_analysis.py` |
| `output/bayesian_analysis_results.json` | MCMC posteriors | `bayesian_analysis.py` |
| `output/bayesian_v2_results.json` | Bayesian evidence | `bayesian_v2.py` |
| `output/robustness_dm_results.json` | Robustness test results | `robustness_dm.py` |
| `output/interpret_dm_results.json` | Geometric mean interpretation | `interpret_dm.py` |
| `output/gravity_derivation_results.json` | Gravity consistency test | `gravity_derivation.py` |
| `output/rar_tf_analysis_results.json` | RAR→TF connection | `rar_tf_analysis.py` |
| `output/deep_profile_analysis.csv` | Deep profile fits | `dm_profile_deep.py` |
| `output/per_galaxy_rar.csv` | Per-galaxy RAR exponents | `per_galaxy_novelty.py` |
| `output/gravity_derivation_galaxies.csv` | Galaxy-level gravity test | `gravity_derivation.py` |

### 8.2 Figures (18 panels)

| Figure | Content | Script |
|--------|---------|--------|
| fig1_rar_discovery | RAR scatter + PySR fit | `visualization.py` |
| fig2_ml_optimization | M/L grid search | `visualization.py` |
| fig3_dm_profile | DM profile comparison | `visualization.py` |
| fig4_summary | Summary of results | `visualization.py` |
| fig5_per_galaxy | Per-galaxy analysis | `visualization.py` |
| fig6_simulation_comparison | Simulation comparison | `visualization.py` |
| fig7_mcmc_chains | MCMC posterior chains | `visualization.py` |
| fig8_deep_profile_analysis | Deep profile analysis | `visualization.py` |
| fig9_robustness | Robustness checks | `visualization.py` |
| fig10_rar_tf_pergalaxy | RAR + TF + per-galaxy | `visualization.py` |
| fig11_per_galaxy_clusters | Galaxy clusters | `visualization.py` |
| fig12_radial_variation | Radial variation | `visualization.py` |
| fig13_dm_fraction | DM fraction analysis | `visualization.py` |
| fig14_surface_density | Surface density analysis | `visualization.py` |
| fig15_bd_ratio | B/D ratio analysis | `visualization.py` |
| fig16_tf_residual | TF residual analysis | `visualization.py` |
| fig17_radial_rar | Radial RAR | `visualization.py` |
| fig18_rar_vs_dm | RAR vs DM profile | `visualization.py` |

---

## 9. Paper Status

| Section | Status | Notes |
|---------|:------:|-------|
| Abstract | Written | 200 words, needs update with final numbers |
| Introduction | Written | Complete |
| Data | Written | SPARC description |
| Methods | Written | PySR, M/L, DM profile |
| Results | Written | RAR, M/L, DM profile |
| Discussion | Written | Physical interpretation, limitations |
| Conclusion | Written | Summary + outlook |
| References | 20 refs | Sufficient for submission |
| Figures | 18 panels | Generated by `visualization.py` |

**Paper is ~90% complete.** Needs:
1. Update with any new results from unrun scripts
2. Tighten discussion around null result
3. Add per-galaxy cluster analysis (novelty highlight)

---

## 10. Quick Reference — Key Numbers

| Quantity | Value | Source |
|----------|-------|--------|
| RAR exponent | 0.664 ± 0.001 | `rar_pysr.py` |
| RAR R² | 0.875 | `rar_pysr.py` |
| Υ_disk | 0.47 | `ml_optimizer.py` |
| Υ_bul | 1.04 | `ml_optimizer.py` |
| DM profile: Burkert | 58.7% | `dm_profile_pysr.py` |
| DM profile: SIDM | 15.6% | `dm_profile_pysr.py` |
| DM profile: Einasto | 13.2% | `dm_profile_pysr.py` |
| DM profile: NFW | 12.6% | `dm_profile_pysr.py` |
| DM velocity R² | 0.964 | `dm_profile_discovery.py` |
| Galaxy clusters | 3 (0.47, 0.77, 1.79) | `per_galaxy_novelty.py` |
| Gravity consistency | 83%, corr=0.967 | `gravity_derivation.py` |
| MOND a0 | 1.20 × 10⁻¹⁰ m/s² | `insight_analysis.py` |
| Quality-filtered galaxies | 74 | `per_galaxy_novelty.py` |
| Total galaxies | 175 | SPARC |
| Total data points | 3391 | SPARC |
