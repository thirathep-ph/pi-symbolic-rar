#!/usr/bin/env python3
"""Reproduce all results and figures from the SPARC Buckingham Pi paper.

Usage:
    python reproduce_all.py          # Run all analyses (~2h)
    python reproduce_all.py --quick  # Fast sanity run (~5min, reduced samples)
    python reproduce_all.py --paper  # Only compile the paper PDF
    python reproduce_all.py --clean  # Remove all generated outputs
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent

# Dependency-ordered: data prep -> core fits -> uncertainties/robustness ->
# ML/PySR/stats -> figures.
# Note: bayesian_ml before precompute_pi (precompute has fallback if missing)
SCRIPTS = [
    ("src/analysis/bayesian_ml.py", "Bayesian mass-to-light posteriors"),
    ("src/data/precompute_pi.py", "Precomputing Pi groups from the SPARC catalogue"),
    ("src/analysis/fit_universal_function.py", "Fitting the universal Pi1-Pi2 function"),
    ("src/analysis/bootstrap_powerlaw.py", "Bootstrapping power-law parameters"),
    ("src/analysis/validate_universal_function.py", "BIC/AIC model comparison"),
    ("src/analysis/cross_validation.py", "Cross-validation of the power-law fit"),
    ("src/analysis/galaxy_cv_universal.py", "Galaxy-level cross-validation"),
    ("src/analysis/bootstrap_analysis.py", "Extended bootstrap + BIC analysis"),
    ("src/analysis/systematic_errors.py", "Systematic error budget"),
    ("src/analysis/ml_sensitivity.py", "ML model sensitivity"),
    ("src/analysis/mond_comparison.py", "MOND comparison"),
    ("src/analysis/morphology_pi_analysis.py", "Morphology dependence analysis"),
    ("src/analysis/rar_prediction_from_pi.py", "RAR prediction from Pi"),
    ("src/analysis/regime_prediction.py", "Per-galaxy regime prediction (RAR exponents)"),
    ("src/analysis/per_galaxy_ml.py", "Per-galaxy ML fits"),
    ("src/analysis/mcmc_diagnostics.py", "MCMC diagnostics"),
    ("src/analysis/gravity_derivation.py", "Gravity derivation"),
    ("src/analysis/robustness_dm.py", "DM robustness checks"),
    ("src/analysis/interpret_dm.py", "Interpreting the DM fits"),
    ("src/analysis/manga_offset_investigation.py", "MaNGA offset investigation"),
    ("src/analysis/baryonification_robustness.py", "Baryonification robustness"),
    ("src/analysis/dm_profile_deep.py", "Deep DM profile fits"),
    ("src/analysis/dm_profile_discovery.py", "DM profile discovery"),
    ("src/analysis/dm_halo_from_pi.py", "Predicting V_dm profiles from the universal function"),
    ("src/analysis/baryonification_model.py", "First-principles baryonification prediction of alpha"),
    ("src/analysis/per_galaxy_analysis.py", "Per-galaxy RAR fits"),
    ("src/analysis/per_galaxy_novelty.py", "Per-galaxy novelty analysis"),
    ("src/analysis/ml_optimizer.py", "ML optimizer"),
    ("src/analysis/physical_analysis.py", "Physical analysis"),
    ("src/analysis/radial_dm_analysis.py", "Radial DM analysis"),
    ("src/analysis/rar_tf_analysis.py", "RAR TensorFlow analysis"),
    ("src/analysis/robustness_checks.py", "Robustness checks (partial correlations)"),
    ("src/analysis/upsilon_propagation.py", "Propagating mass-to-light uncertainties"),
    ("src/analysis/sim_rar_comparison.py", "Simulation ground-truth comparison + figure"),
    ("src/analysis/challenge_pi_theorem.py", "Challenging the Pi theorem"),
    ("src/analysis/dimensional_pysr.py", "Dimensional-analysis PySR search"),
    ("src/analysis/cross_survey_pysr.py", "Cross-survey PySR search"),
    ("src/analysis/dm_profile_pysr.py", "DM profile PySR search"),
    ("src/analysis/rar_pysr.py", "RAR PySR search"),
    ("src/stats/statistical_analysis.py", "Statistical analysis"),
    ("src/stats/robustness_checks.py", "Statistical robustness checks"),
    ("src/stats/hierarchical_model.py", "Hierarchical model"),
    ("src/stats/bayesian_v2.py", "Bayesian analysis v2"),
    ("src/stats/bayesian_analysis.py", "Bayesian analysis"),
    # canonical paper figures (legacy paper_figures.py excluded - see its header)
    ("src/analysis/generate_paper_figures.py", "Generating publication figures"),
    ("src/analysis/generate_morphology_figures.py", "Generating morphology figures"),
    ("src/analysis/generate_baryonification_fig.py", "Generating baryonification figure"),
    ("src/analysis/supplementary_figures.py", "Generating supplementary figures"),
    ("src/analysis/visualization.py", "Visualization"),
    ("src/analysis/insight_analysis.py", "Insight analysis"),
    ("src/analysis/load_model.py", "Loading trained models"),
]

# Scripts that need Julia/PySR - skip in --quick if Julia missing
PYSR_SCRIPTS = {
    "src/analysis/challenge_pi_theorem.py",
    "src/analysis/dimensional_pysr.py",
    "src/analysis/cross_survey_pysr.py",
    "src/analysis/dm_profile_pysr.py",
    "src/analysis/rar_pysr.py",
}


def has_julia() -> bool:
    return shutil.which("julia") is not None


def run_script(script_path, description, quick=False):
    # Glob-discovered resilience: if script was renamed, warn and skip instead of crashing
    if not (ROOT / script_path).exists():
        print(f"\n{'='*60}")
        print(f"  {description} [SKIPPED - not found: {script_path}]")
        print(f"{'='*60}")
        return True
    print(f"\n{'='*60}")
    print(f"  {description} {'[quick]' if quick else ''}")
    print(f"{'='*60}")
    env = os.environ.copy()
    if quick:
        env["REPRO_QUICK"] = "1"
    cmd = [sys.executable, str(ROOT / script_path)]
    if quick:
        cmd.append("--quick")
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env=env)
    if result.returncode != 0:
        # Check if it's a missing optional dep (Julia/PySR) -> warn not fail
        if quick and script_path in PYSR_SCRIPTS and "julia" in result.stderr.lower():
            print(f"  SKIPPED (Julia/PySR not installed, quick mode)")
            return True
        print(f"  FAILED (code {result.returncode})")
        print(f"  stderr: {result.stderr[:800]}")
        if result.stdout:
            print(f"  stdout tail: {result.stdout[-800:]}")
        return False
    # print last line of stdout for progress
    if result.stdout:
        tail = result.stdout.strip().splitlines()[-1] if result.stdout.strip() else ""
        if tail:
            print(f"  {tail}")
    print(f"  Done.")
    return True


def compile_paper():
    print(f"\n{'='*60}")
    print(f"  Compiling paper PDF")
    print(f"{'='*60}")
    paper_dir = ROOT / "paper"
    # main paper: pdflatex -> bibtex -> pdflatex x2 if references.bib changed
    bib_path = paper_dir / "references.bib"
    bbl_path = paper_dir / "paper.bbl"
    need_bibtex = not bbl_path.exists() or (bib_path.stat().st_mtime > bbl_path.stat().st_mtime)
    if need_bibtex and shutil.which("bibtex"):
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "paper.tex"], cwd=paper_dir, capture_output=True)
        subprocess.run(["bibtex", "paper"], cwd=paper_dir, capture_output=True)
    for _ in range(2):
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "paper.tex"], cwd=paper_dir, capture_output=True)
    # supp
    supp_dir = paper_dir / "supp"
    if (supp_dir / "supplementary.tex").exists():
        if shutil.which("bibtex") and (supp_dir / "supplementary.bib").exists():
            subprocess.run(["pdflatex", "-interaction=nonstopmode", "supplementary.tex"], cwd=supp_dir, capture_output=True)
            subprocess.run(["bibtex", "supplementary"], cwd=supp_dir, capture_output=True)
        for _ in range(2):
            subprocess.run(["pdflatex", "-interaction=nonstopmode", "supplementary.tex"], cwd=supp_dir, capture_output=True)
        # copy supp pdf to paper for convenience
        supp_pdf = supp_dir / "supplementary.pdf"
        if supp_pdf.exists():
            print(f"  Supp PDF: {supp_pdf} ({supp_pdf.stat().st_size/1024:.0f} KB)")
    # sync canonical figures only (prevent exploratory output polluting paper/figures)
    out_figs = ROOT / "output" / "figures"
    paper_figs = paper_dir / "figures"
    canonical = {
        "fig1_universal.png", "fig1_universal.pdf",
        "fig2_baryonification.png", "fig2_baryonification.pdf",
        "fig3_residuals.png", "fig3_residuals.pdf",
        "fig4_dm_from_pi.png", "fig4_dm_from_pi.pdf",
        "fig7_pi_challenge.png", "fig7_pi_challenge.pdf",
        "fig8_sim_comparison.png", "fig8_sim_comparison.pdf",
        "fig_s1_pergalaxy_r2.png", "fig_s1_pergalaxy_r2.pdf",
        "fig_s2_mass_stratified.png", "fig_s2_mass_stratified.pdf",
        "fig_s3_bayesian_ml.png", "fig_s3_bayesian_ml.pdf",
    }
    if out_figs.exists() and paper_figs.exists():
        for f in out_figs.glob("*.*"):
            if f.name not in canonical:
                continue
            dest = paper_figs / f.name
            if not dest.exists() or f.stat().st_mtime > dest.stat().st_mtime:
                shutil.copy2(f, dest)
                print(f"  Synced figure {f.name}")
    pdf_path = paper_dir / "paper.pdf"
    if pdf_path.exists():
        print(f"  PDF created: {pdf_path} ({pdf_path.stat().st_size / 1024:.0f} KB)")
        return True
    print("  FAILED - paper.pdf not found")
    return False


def clean():
    patterns = [
        ROOT / "output" / "*.json",
        ROOT / "output" / "*.csv",
        ROOT / "output" / "figures" / "*.pdf",
        ROOT / "output" / "figures" / "*.png",
        ROOT / "outputs" / "*.pkl",
    ]
    for pattern in patterns:
        for f in ROOT.glob(str(pattern.relative_to(ROOT))):
            try:
                f.unlink()
            except Exception:
                pass
    # also clean latex aux
    for pat in ["paper/*.aux", "paper/*.log", "paper/*.out", "paper/supp/*.aux", "paper/supp/*.log", "paper/supp/*.out"]:
        for f in ROOT.glob(pat):
            try:
                f.unlink()
            except Exception:
                pass
    print("  Cleaned generated outputs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reproduce SPARC Pi results")
    parser.add_argument("--clean", action="store_true", help="Remove generated outputs")
    parser.add_argument("--paper", action="store_true", help="Only compile paper PDF")
    parser.add_argument("--quick", action="store_true", help="Fast sanity run (reduced samples, skip heavy Julia)")
    args = parser.parse_args()

    if args.clean:
        clean()
        sys.exit(0)
    if args.paper:
        compile_paper()
        sys.exit(0)

    print(f"SPARC Buckingham Pi Reproduction Script {'[QUICK]' if args.quick else ''}")
    print(f"Root: {ROOT}")
    if args.quick and not has_julia():
        print("Note: Julia not found, PySR scripts will be skipped in --quick")
    print()

    success = True
    for script, desc in SCRIPTS:
        if args.quick and script in PYSR_SCRIPTS and not has_julia():
            print(f"\n{'='*60}\n  {desc} [SKIPPED - no Julia]\n{'='*60}")
            continue
        if not run_script(script, desc, quick=args.quick):
            success = False
            print("  Continuing with next script...")

    if success:
        print(f"\n{'='*60}\n  All analyses complete.")
    else:
        print(f"\n{'='*60}\n  Some analyses failed. Check output above.")

    compile_paper()
    print(f"\nDone.")
