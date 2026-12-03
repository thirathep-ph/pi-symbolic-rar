# Π-space RAR: a reproducibility artifact

The radial acceleration relation (RAR) of SPARC galaxies, expressed in the two
dimensionless groups the data support, with a **quantified systematic error
budget** for its slope.

This is a small, self-contained artifact. It is **not** a paper and makes no
novelty claim.

---

## What I did

1. Parsed the two public SPARC tables (Lelli, McGaugh & Schombert 2016): 3391
   rings in 175 galaxies.
2. Built the two dimensionless groups `Π1 = V_DM/V_bar` and `Π2 = g_bar/a0`
   with `a0 = 1.2e-10 m s^-2`, keeping the 3020 rings with `V_DM > 0`.
3. Fit `Π1 = A Π2^α` by ordinary least squares in log space.
4. Measured how far `α` moves when the analysis choices change: selection cut,
   mass-to-light ratio, estimator weighting, estimator level, and binning
   convention.
5. Reported the size of each shift next to the statistical error from a
   galaxy-level bootstrap and a galaxy-level 5-fold cross-validation.

Three scripts, about two minutes:

```
python -m src.fit          # -> results/fit.json
python -m src.systematics  # -> results/systematics.json
python -m src.make_figures # -> figures/*.png
```

---

## Result

```
Π1 = 0.746 Π2^(-0.298)      r²_log = 0.571      scatter = 0.17 dex
```

```
α = -0.298 ± 0.015  (statistical, galaxy-level bootstrap, 5000 draws)
```

| Source of uncertainty | Shift in α | × statistical |
|---|---|---|
| selection cut (`V_obs` > 1.0 → 1.5 `V_bar`) | 0.116 | **8.0** |
| estimator weighting (unweighted → `Π2`-weighted) | 0.081 | 5.6 |
| mass-to-light grid (5×5) | 0.046 | 3.1 |
| estimator level (rings → galaxy centroid) | 0.030 | 2.1 |
| binning convention (arithmetic → geometric mean) | 0.023 | 1.6 |
| **statistical (galaxy-level bootstrap)** | **0.015** | **1.0** |

**Every systematic is larger than the statistical error**, the largest by 8×.
The quoted precision of a RAR slope from SPARC is therefore limited by analysis
choices, not by the number of rings.

![error budget](figures/fig2_error_budget.png)

![cut sweep](figures/fig3_cut_sweep.png)

Within thirds of the `Π2` range the slope runs from −0.237 to −0.357 with
r² ≤ 0.36, so the single power law describes the relation *across* four decades,
not within any one decade.

![pi space](figures/fig1_pi_space.png)

---

## How I tested my own result

Not a disclaimer list — these are the checks I ran, and what each one returned.

- **Does dimensional analysis constrain the RAR?** No. Six variables with two
  dimensions give four groups, but `Π3 ≡ 1` and `Π4 = √(1+Π1²)` are identities,
  leaving `Π1 = φ(Π2)` — which is the definition of the RAR. Π-space is used
  here as a coordinate choice (it makes α independent of `a0`; verified to
  2×10⁻¹⁶), not as a derivation.
- **Is this already in the literature?** Yes, the physical conclusion is.
  Desmond, Bartlett & Ferreira (2023) applied exhaustive symbolic regression to
  the SPARC RAR and concluded the data cannot fix its functional form. They fix
  the mass-to-light ratios and fold their uncertainties into `δV_bar`, noting
  that the uncertainty in `g_bar` "is dominated by the mass-to-light ratio".
  Ibata et al. (2026) independently report a non-unique RAR form from SPARC with
  dimensional-analysis pruning. **This repository claims no priority.** Its only
  contribution is the size of that identifiability gap, which the prior work
  flags but does not propagate.
- **Is the excluded 10.9% a random subset?** No. Rings with `V_obs < V_bar` have
  a `log|ΔV²|`-vs-`log g_bar` slope of 0.98, against 0.37 for the retained
  rings. The cut is physical but not harmless, hence the full sweep above.
- **Is a single power law even the right shape?** Not within a decade. Across
  four decades it is; see the tertile slopes above.
- **Can the fit be reproduced?** Yes — deleting `results/` and `figures/` and
  re-running the three commands returns byte-identical JSON and PNGs.

---

## What this does NOT claim

- **No priority claim** on the non-uniqueness of the RAR form (see Desmond et
  al. 2023 and Ibata et al. 2026 above).
- **No journal quartile claim.** This is not submitted anywhere.
- **No claim that the RAR slope is now known to ±0.046.** The table above is a
  set of one-at-a-time shifts, not a joint posterior; adding them would overstate
  the uncertainty in the same way that quoting only the statistical error
  understates it.

---

## Traceability

Every number in this README comes from `results/*.json`. Nothing is transcribed
from an earlier manuscript.

| Number | File | Key |
|---|---|---|
| `A = 0.7462`, `α = −0.29775`, `r² = 0.57061`, 0.17 dex | `results/fit.json` | `unbinned` |
| `α = −0.29806 ± 0.01458` | `results/fit.json` | `bootstrap_galaxy_level.alpha` |
| `α = −0.29842 ± 0.01258`, test `r² = 0.540` | `results/fit.json` | `cv_galaxy_level.summary` |
| M/L band `[−0.3497, −0.2586]` | `results/fit.json` | `ml_systematic` |
| cut sweep, weighting, tertiles, estimator levels, binning | `results/systematics.json` | matching keys |
| `a0` invariance | `results/systematics.json` | `a0_invariance` |

---

## Layout

```
data/sparc/         SPARC mass models and catalogue
src/data/           parsing, V_bar, g_bar, Π groups
src/fit.py          log-space OLS, galaxy-level bootstrap and CV, M/L grid
src/systematics.py  cut / weighting / estimator / binning sweeps
src/make_figures.py the three figures above
results/            JSON artifacts (committed)
figures/            PNG figures (committed)
archive/            the retired manuscript and its 49 scripts; see
                    archive/README.md — none of its numbers are used here
```

---

## Data and references

SPARC: Lelli, McGaugh & Schombert 2016, *AJ* 152, 157,
[doi:10.3847/0004-6256/152/6/157](https://doi.org/10.3847/0004-6256/152/6/157).
3391 rings in 175 galaxies; 3020 retain `V_DM > 0`.
`Υ_disk = 0.47`, `Υ_bulge = 1.04`, `a0 = 1.2×10⁻¹⁰ m s⁻²`.

Related work:

- McGaugh, Lelli & Schombert 2016, *PRL* 117, 201101,
  [doi:10.1103/PhysRevLett.117.201101](https://doi.org/10.1103/PhysRevLett.117.201101)
  — the RAR.
- Desmond, Bartlett & Ferreira 2023, *MNRAS* 521, 1817,
  [doi:10.1093/mnras/stad597](https://doi.org/10.1093/mnras/stad597) —
  exhaustive symbolic regression on the same relation; fixes M/L.
- Milgrom 1983, *ApJ* 270, 365,
  [doi:10.1086/161130](https://doi.org/10.1086/161130) — MOND, the origin of
  `a0`.
- Ibata, Tenachi, Diakogiannis, Ibata & Shankar 2026,
  [arXiv:2608.21051](https://arxiv.org/abs/2608.21051) — dimensional-analysis
  pruning for symbolic regression, non-unique RAR from SPARC.
- Yasin & Desmond 2026, *RNAAS* 10, 296,
  [doi:10.3847/2515-5172/aeb601](https://doi.org/10.3847/2515-5172/aeb601) —
  the vector RAR from pulsar timing; an example of a short null-result note.

Machine-readable citations for the author record live in `CITATION.cff`.

---

## Licence

MIT. See `LICENSE`.