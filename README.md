# SymRot — Symbolic Regression of Rotation Curves

Data-driven discovery of the dark matter-baryon scaling relation in SPARC galaxies using dimensional analysis (Buckingham Pi theorem) and symbolic regression (PySR).

## Key Result

A universal scaling relation between dark matter and baryonic kinematics:

$$\Pi_1 = 0.777 \times \Pi_2^{-0.299}, \quad R^2 = 0.988$$

where $\Pi_1 = V_{\rm DM}/V_{\rm bar}$ and $\Pi_2 = g_{\rm bar}/a_0$ with $a_0 = 1.2 \times 10^{-10}$ m s$^{-2}$.

This implies sub-linear DM-baryon coupling: $g_{\rm DM} \propto g_{\rm bar}^{0.43}$ — doubling baryonic mass increases DM acceleration by only ~35%, consistent with $\Lambda$CDM simulations that include baryonic feedback.

## Paper

`paper/paper.tex` — "A Universal Scaling Relation between Dark Matter and Baryonic Kinematics in SPARC Galaxies from Dimensional Analysis"

Target: SciPost Astronomy Core (Q1)

## Project Structure

```
symrot/
├── src/
│   ├── analysis/        # 27 analysis scripts (core pipeline)
│   ├── data/            # Data loaders
│   └── stats/           # Statistical validation
├── paper/               # LaTeX paper
├── output/
│   ├── figures/         # 6 publication figures
│   └── *.json           # Analysis results
├── archive/             # Superseded scripts and figures
├── sparc/               # SPARC data
└── data/                # External datasets
```

## Requirements

- Python 3.10+
- NumPy, SciPy, Pandas, Matplotlib

## Citation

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
