# Pi-Symbolic-RAR

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)
[![Paper](https://img.shields.io/badge/paper-PDF-blue)](paper/paper.pdf)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Lint](https://github.com/thirathep-ph/pi-symbolic-rar/actions/workflows/lint.yml/badge.svg)](https://github.com/thirathep-ph/pi-symbolic-rar/actions/workflows/lint.yml)
[![Paper](https://github.com/thirathep-ph/pi-symbolic-rar/actions/workflows/paper.yml/badge.svg)](https://github.com/thirathep-ph/pi-symbolic-rar/actions/workflows/paper.yml)

Symbolic regression of the dark matter-baryon scaling relation in SPARC galaxies using dimensional analysis (Buckingham Pi theorem) and symbolic regression (PySR).

**Journal:** *SciPost Astronomy Core* (Q1) — [manuscript](paper/paper.pdf)

## Key Results

| Result | Value |
|--------|-------|
| Universal function | $\Pi_1 = 0.746 \times \Pi_2^{-0.298}$ (binned $R^2 = 0.982$) |
| DM-baryon coupling | $g_{\rm DM} \propto g_{\rm bar}^{0.405 \pm 0.013}$ (sub-linear) |
| Unbinned scatter | $\sigma_{\log\Pi_1} = 0.17$ dex |
| Bootstrap | $\alpha = -0.298 \pm 0.006$, 5000 realizations |
| Cross-validation | $\alpha = -0.297 \pm 0.007$, test $R^2 = 0.55 \pm 0.06$ |
| PySR validation | $\Delta R^2 \approx 0$ — Pi theorem complete |
| DM prediction | Global $R^2 = 0.76$ — DM halo from $V_{\rm bar}$ alone |

## Project Structure

```
pi-symbolic-rar/
├── src/
│   ├── analysis/        # 47 analysis scripts
│   ├── data/            # SPARC/MaNGA data loaders
│   └── stats/           # Statistical validation
├── notebooks/           # Step-by-step reproduction notebook
├── paper/               # Manuscript: paper.tex + references.bib, figures/, compiles to paper.pdf
├── paper/supp/          # Supplementary material (supplementary.tex → supplementary.pdf)
├── slides/              # Conference slides (Beamer, presentation.tex → presentation.pdf)
├── data/sparc/          # SPARC rotation curve data (Lelli+2016)
├── reproduce_all.py     # Full reproducible pipeline
├── requirements.txt     # Python dependencies
└── .github/workflows/   # CI: LaTeX compile, lint, reproduce
```

## Reproduce

Quick start: open [`notebooks/01_paper_reproduction.ipynb`](notebooks/01_paper_reproduction.ipynb)
for a step-by-step reproduction of every number in the paper (SPARC load,
Pi groups, power-law fit, bootstraps, systematics, simulations).

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run full pipeline (~2 hours)
python reproduce_all.py
```

Dependencies: Python 3.10+, NumPy, SciPy, Pandas, Matplotlib. PySR optional (requires Julia).

## Branches

- `main` — Public-facing: source code, paper, data
- `dev` — Development: full outputs, figures, models, planning docs

## Citation

```bibtex
@software{thirathep_pi_symbolic_rar_2026,
  author = {Thirathep, N. Phiankham},
  title = {Pi-Symbolic-RAR: Symbolic Regression of the Radial Acceleration Relation},
  year = {2026},
  url = {https://github.com/thirathep-ph/pi-symbolic-rar}
}
```

## License

MIT
