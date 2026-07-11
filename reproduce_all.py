#!/usr/bin/env python3
"""Reproduce all results and figures from the SPARC Buckingham Pi paper.

Usage:
    python reproduce_all.py          # Run all analyses
    python reproduce_all.py --paper  # Only compile the paper PDF
    python reproduce_all.py --clean  # Remove all generated outputs
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent

SCRIPTS = [
    ("src/analysis/fit_universal_function.py", "Fitting the universal Pi1-Pi2 function"),
    ("src/analysis/bootstrap_powerlaw.py", "Bootstrapping power-law parameters"),
    ("src/analysis/validate_universal_function.py", "BIC/AIC model comparison"),
    ("src/analysis/cross_validation.py", "Galaxy-level cross-validation"),
    ("src/analysis/morphology_pi_analysis.py", "Morphology dependence analysis"),
    ("src/analysis/baryonification_model.py", "Running baryonification model"),
    ("src/analysis/generate_morphology_figures.py", "Generating publication figures"),
]


def run_script(script_path, description):
    print(f"\n{'='*60}")
    print(f"  {description}")
    print(f"{'='*60}")
    result = subprocess.run(
        [sys.executable, str(ROOT / script_path)],
        cwd=ROOT, capture_output=True, text=True
    )
    if result.returncode != 0:
        print(f"  FAILED (code {result.returncode})")
        print(f"  stderr: {result.stderr[:500]}")
        return False
    print(f"  Done.")
    return True


def compile_paper():
    print(f"\n{'='*60}")
    print(f"  Compiling paper PDF")
    print(f"{'='*60}")
    paper_dir = ROOT / "paper"
    result = subprocess.run(
        ["pdflatex", "-interaction=nonstopmode", "paper.tex"],
        cwd=paper_dir, capture_output=True, text=True
    )
    # Run twice for cross-references
    subprocess.run(
        ["pdflatex", "-interaction=nonstopmode", "paper.tex"],
        cwd=paper_dir, capture_output=True
    )
    pdf_path = paper_dir / "paper.pdf"
    if pdf_path.exists():
        print(f"  PDF created: {pdf_path} ({pdf_path.stat().st_size / 1024:.0f} KB)")
        return True
    print("  FAILED")
    return False


def clean():
    import shutil
    patterns = [
        ROOT / "output" / "*.json",
        ROOT / "output" / "*.csv",
        ROOT / "output" / "figures" / "*.pdf",
        ROOT / "output" / "figures" / "*.png",
    ]
    for pattern in patterns:
        for f in ROOT.glob(str(pattern.relative_to(ROOT))):
            f.unlink()
    print("  Cleaned generated outputs.")


if __name__ == "__main__":
    if "--clean" in sys.argv:
        clean()
        sys.exit(0)

    if "--paper" in sys.argv:
        compile_paper()
        sys.exit(0)

    print(f"SPARC Buckingham Pi Reproduction Script")
    print(f"Root: {ROOT}")
    print()

    success = True
    for script, desc in SCRIPTS:
        if not run_script(script, desc):
            success = False
            print("  Continuing with next script...")

    if success:
        print(f"\n{'='*60}")
        print(f"  All analyses complete.")
    else:
        print(f"\n{'='*60}")
        print(f"  Some analyses failed. Check output above.")

    compile_paper()
    print(f"\nDone.")
