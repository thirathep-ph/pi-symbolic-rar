# Π-space RAR: a reproducibility artifact

The radial acceleration relation (RAR) of SPARC galaxies, expressed in the two
dimensionless groups that the data support, with a **quantified systematic error
budget** for its slope.

This is a small, self-contained artifact. It is **not** a paper and makes no
novelty claim.

## Prior art, stated up front

- **Desmond, Bartlett & Ferreira 2023** (MNRAS 521, 1817;
  [arXiv:2301.04368](https://arxiv.org/abs/2301.04368)) applied exhaustive
  symbolic regression to the SPARC RAR and concluded that the data cannot fix its
  functional form. They **fix** the mass-to-light ratios (Υ_disk = 0.5,
  Υ_bulge = 0.7) and fold their uncertainties into δV_bar, while noting that the
  uncertainty in g_bar "is dominated by the mass-to-light ratio".
- **Ibata et al. 2026** ([arXiv:2608.21051](https://arxiv.org/abs/2608.21051),
  NestyNet III) independently reports dimensional-analysis pruning for symbolic
  regression and a non-unique RAR form from SPARC, with held-out-galaxy
  generalisation.

This repository was public before the latter was posted and makes **no priority
claim**. Its only contribution is the size of the identifiability gap, which the
prior work flags but does not propagate.

## Result

Fit in log space on 3020 rings from 175 SPARC galaxies at Υ_disk = 0.47,
Υ_bulge = 1.04:

```
Π1 = 0.746 Π2^(-0.298)      r²_log = 0.571      scatter = 0.17 dex
```

with

```
α = -0.298 ± 0.015 (statistical, galaxy-level bootstrap, 5000 draws)
```

| Source of uncertainty | Shift in α | × statistical |
|---|---|---|
| selection cut (V_obs > 1.0 → 1.5 V_bar) | 0.116 | 8.0 |
| mass-to-light grid (5×5) | 0.088 | 6.0 |
| estimator weighting (unweighted → Π2-weighted) | 0.081 | 5.6 |
| estimator level (rings → galaxy centroid) | 0.030 | 2.1 |
| binning convention (arithmetic → geometric mean) | 0.023 | 1.6 |
| **statistical (galaxy-level bootstrap)** | **0.015** | **1.0** |

![error budget](figures/fig2_error_budget.png)

**Every systematic is larger than the statistical error**, the largest by 8×.
The quoted precision of a RAR slope from SPARC is therefore limited by analysis
choices, not by the number of rings.

![pi space](figures/fig1_pi_space.png)

Within thirds of the Π2 range the slope is −0.237 to −0.357 with r² ≤ 0.36, so
the single power law describes the relation *across* four decades, not within any
one decade.

## What this does NOT claim

- **Dimensional analysis does not constrain the RAR.** Reducing six variables
  with two dimensions gives four groups, but Π3 ≡ 1 and Π4 = √(1+Π1²) are
  identities, leaving Π1 = φ(Π2) — which is the definition of the RAR. Π-space is
  used here as a coordinate choice (it makes α independent of a0; verified to
  2×10⁻¹⁶), not as a derivation.
- **No priority claim** on the non-uniqueness of the RAR form; see Desmond et al.
  2023 and Ibata et al. 2026 above.
- **No journal quartile claim.** This is not submitted anywhere.
- **The 10.9% of rings with V_obs < V_bar are not a random subset.** Their
  log|ΔV²| slope is 0.98 against 0.37 for the retained rings, so the cut is
  physical but not harmless — hence the cut sweep above.

## Traceability

Every number in this README comes from `results/*.json`. Nothing is transcribed
from an earlier manuscript.

| Number | File | Key |
|---|---|---|
| A = 0.7462, α = −0.29775, r² = 0.57061 | `results/fit.json` | `unbinned` |
| α = −0.29806 ± 0.01458 | `results/fit.json` | `bootstrap_galaxy_level.alpha` |
| α = −0.29842 ± 0.01258, test r² = 0.540 | `results/fit.json` | `cv_galaxy_level.summary` |
| M/L band [−0.4026, −0.2271] | `results/fit.json` | `ml_systematic` |
| cut sweep, weighting, tertiles, estimator levels | `results/systematics.json` | `selection_cut`, `weighting`, `tertile_slopes`, `estimator_level` |
| a0 invariance | `results/systematics.json` | `a0_invariance` |

## Reproduce

Requires Python 3.12+ and the two SPARC files in `data/sparc/`.

```bash
pip install numpy pandas matplotlib
python -m src.fit          # -> results/fit.json
python -m src.systematics  # -> results/systematics.json
python -m src.make_figures # -> figures/*.png
```

About two minutes on a laptop.

## Layout

```
data/sparc/     SPARC mass models and catalogue (Lelli, McGaugh & Schombert 2016)
src/data/       parsing, V_bar, g_bar, Π groups
src/fit.py      log-space OLS, galaxy-level bootstrap and CV, M/L grid
src/systematics.py  cut / weighting / estimator / binning sweeps
src/make_figures.py the two figures above
results/        JSON artifacts (committed)
figures/        PNG figures (committed)
archive/        the previous manuscript and its 49 analysis scripts, kept for
                reference only. Its headline numbers are not reproducible and are
                not used here.
```

## Data

SPARC (Lelli, McGaugh & Schombert 2016, AJ 152, 157). 3391 rings in 175 galaxies;
3020 retain V_DM > 0. Υ_disk = 0.47, Υ_bulge = 1.04, a0 = 1.2×10⁻¹⁰ m s⁻².

## Licence

MIT. See `LICENSE`.
