"""
Track 1: MANGA/SAMI Data
=========================
Download and analyze MANGA survey data for per-galaxy RAR.
MANGA has ~10,000 galaxies with IFU spectroscopy.

Note: This is a skeleton. MANGA data access requires SDSS login.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent))
from data_loader import compute_derived_quantities

def download_manga_data():
    """Download MANGA data from SDSS."""
    print("=" * 70)
    print("Track 1: MANGA Data")
    print("=" * 70)
    print("\nMANGA data available at: https://www.sdss.org/dr17/manga/")
    print("Requires: pip install sdss-marvin")
    print("\nTo download:")
    print("  from marvin import marvin_start")
    print("  from marvin.tools import Maps")
    print("  maps = Maps(plateifu='...')")
    print("\nThis script provides the analysis pipeline.")
    print("Data download requires SDSS account.")
    return None

def manga_rar_analysis():
    """Analyze RAR from MANGA data."""
    print("\nMANGA RAR Analysis Pipeline:")
    print("  1. For each galaxy:")
    print("     - Extract rotation curve from IFU data")
    print("     - Compute g_obs = Vobs^2 / R")
    print("     - Estimate g_bar from stellar mass maps")
    print("  2. Fit RAR per galaxy")
    print("  3. Compare exponent distribution with SPARC")
    print("\nNote: MANGA has ~10,000 galaxies vs SPARC's 175.")
    print("This would provide a powerful validation.")
    return None

if __name__ == '__main__':
    download_manga_data()
    manga_rar_analysis()
