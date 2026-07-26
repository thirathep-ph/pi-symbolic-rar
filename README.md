# Pi-Symbolic-RAR — Symbolic Regression of the Radial Acceleration Relation

Data-driven discovery of the dark matter-baryon scaling relation in SPARC galaxies using dimensional analysis (Buckingham Pi theorem) and symbolic regression (PySR).

## Paper

**"A Universal Scaling Relation between Dark Matter and Baryonic Kinematics in SPARC Galaxies from Dimensional Analysis"**

Thirathep N. Phiankham — *SciPost Astronomy Core (Q1), submitted*

- `paper/paper.pdf` — full manuscript (11 pages)
- `paper/paper.tex`, `paper/references.bib` — LaTeX source
- `paper/figures/` — 8 publication figures

## Key Results

| Result | Value |
|--------|-------|
| Universal function | $\Pi_1 = 0.746 \times \Pi_2^{-0.298}$ (binned $R^2 = 0.982$) |
| DM-baryon coupling | $g_{\rm DM} \propto g_{\rm bar}^{0.405 \pm 0.013}$ (sub-linear) |
| Bootstrap | $\alpha = -0.298 \pm 0.006$, 5000 realizations |
| Cross-validation | $\alpha = -0.297 \pm 0.007$, test $R^2 = 0.55 \pm 0.06$ |
| Baryonification | $\Lambda$CDM predicts $\alpha \approx -0.45$ to $-0.53$ |
| PySR validation | $\Delta R^2 \approx 0$ — Pi theorem complete |
| DM prediction | Global $R^2 = 0.76$ — DM halo from $V_{\rm bar}$ alone |

## Project Structure

```
pi-symbolic-rar/
├── src/
│   ├── analysis/        # 43 analysis scripts
│   ├── data/            # SPARC/MaNGA data loaders
│   └── stats/           # Statistical validation
├── paper/
│   ├── paper.tex        # LaTeX manuscript
│   ├── paper.pdf        # Compiled PDF
│   ├── references.bib   # 24 references
│   └── figures/         # Publication figures
├── data/sparc/          # SPARC rotation curve data
├── reproduce_all.py     # Full pipeline script
├── requirements.txt     # Python dependencies
└── README.md
```

## Requirements

- Python 3.10+
- NumPy, SciPy, Pandas, Matplotlib
- PySR (optional, for symbolic regression)

## Reproduce

```bash
pip install -r requirements.txt
python reproduce_all.py
```

## Branches

- `main` — Public-facing: source code, paper, data
- `dev` — Development: includes all outputs, figures, models, and planning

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
