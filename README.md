# SymRot — Symbolic Regression of Rotation Curves

Data-driven discovery of galaxy dynamics using symbolic regression (PySR).

## Overview

This project applies symbolic regression (PySR) to rotation curve data from multiple galaxy surveys to discover interpretable mathematical relations between baryonic matter and dark matter.

## Datasets

- **SPARC**: 175 disk galaxies (Lelli+2016)
- **MANGA**: ~10,000 galaxies (Bundy+2015) — *coming soon*
- **SAMI**: ~3,000 galaxies (Croom+2012) — *coming soon*

## Key Findings

1. **RAR ≈ power-law**: `g_obs ∝ g_bar^0.664` (exponent ≈ 2/3)
2. **Regime dependence**: exponent varies from 0.60 (DM-dominated) to 0.78 (baryon-dominated)
3. **Per-galaxy variation**: 3 clusters with exponents 0.47, 0.77, 1.79
4. **DM profiles**: cored profiles (Burkert 59%) preferred over cuspy (NFW 13%)

## Project Structure

```
symrot/
├── src/           # Python scripts
├── paper/         # LaTeX paper
├── output/        # Figures and results
├── sparc/         # SPARC data
└── data/          # External datasets (MANGA, SAMI)
```

## Requirements

- Python 3.10+
- PySR, NumPy, SciPy, Pandas, Matplotlib, Astropy

## Citation

If you use this code, please cite:

```
@software{thirathep_symrot_2026,
  author = {Thirathep, N. Phiankham},
  title = {SymRot: Symbolic Regression of Rotation Curves},
  year = {2026},
  url = {https://github.com/thirathep-ph/SymRot}
}
```

## License

MIT
