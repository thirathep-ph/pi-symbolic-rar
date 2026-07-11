"""
MANGA Data Downloader
=====================
Downloads MANGA survey DAP (Data Analysis Pipeline) files from SDSS.

MANGA DAP files contain stellar velocity maps needed for rotation curves.

Data source: https://www.sdss.org/dr17/manga/manga-data/
Reference: Bundy et al. 2015 (ApJ, 798, 7)
"""

import urllib.request
import json
import time
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

# MANGA data paths
MANGA_URL = "https://data.sdss.org/sas/dr17/manga/spectro/redux/v2_5_3/"
MANGA_LOCAL = Path(__file__).parent.parent.parent / 'data' / 'manga'
DAP_LOCAL = MANGA_LOCAL / 'dap'

def get_manga_plateifus():
    """Get list of MANGA plate-ifus from SDSS API."""
    url = "https://data.sdss.org/sas/dr17/manga/spectro/redux/v2_5_3/manga-lite.list"
    print(f"Fetching MANGA plate-ifu list from SDSS...")
    try:
        with urllib.request.urlopen(url, timeout=30) as f:
            content = f.read().decode()
            lines = content.strip().split('\n')
            plateifus = [line.strip() for line in lines if line.strip()]
            print(f"Found {len(plateifus)} MANGA galaxies")
            return plateifus
    except Exception as e:
        print(f"Error fetching list: {e}")
        print("Using fallback: first 100 galaxies")
        # Fallback: generate some common plate-ifus
        return [f"7443-12701", f"7443-12702", f"7443-12703", f"7443-12704", f"7443-12705"]

def download_dap_file(plateifu, output_dir):
    """Download a single MANGA DAP file."""
    # DAP file naming: manga-[plate]-[ifu].fits.gz
    parts = plateifu.split('-')
    if len(parts) != 2:
        return False
    
    plate, ifu = parts
    filename = f"manga-{plate}-{ifu}.fits.gz"
    url = f"{MANGA_URL}/{plate}/stack/manga-{plate}-{ifu}.fits.gz"
    output_path = output_dir / filename
    
    if output_path.exists():
        return True
    
    try:
        print(f"  Downloading {filename}...")
        urllib.request.urlretrieve(url, output_path)
        return True
    except Exception as e:
        print(f"  Failed: {e}")
        return False

def download_sample(n_galaxies=10):
    """Download a sample of MANGA data for testing."""
    print("=" * 70)
    print("MANGA Data Downloader")
    print("=" * 70)
    
    DAP_LOCAL.mkdir(parents=True, exist_ok=True)
    
    print(f"\nDownloading {n_galaxies} MANGA galaxies to {DAP_LOCAL}")
    print(f"Estimated size: ~{n_galaxies * 50} MB")
    print()
    
    plateifus = get_manga_plateifus()
    plateifus = plateifus[:n_galaxies]
    
    successful = 0
    for i, plateifu in enumerate(plateifus):
        print(f"[{i+1}/{len(plateifus)}] {plateifu}")
        if download_dap_file(plateifu, DAP_LOCAL):
            successful += 1
        time.sleep(0.5)  # Be nice to the server
    
    print(f"\nDownloaded {successful}/{len(plateifus)} files")
    print(f"Location: {DAP_LOCAL}")
    
    # Check total size
    total_size = sum(f.stat().st_size for f in DAP_LOCAL.glob('*.fits*'))
    print(f"Total size: {total_size / 1e6:.1f} MB")
    
    return successful

def download_full_survey():
    """Instructions for downloading full MANGA survey."""
    print("\n" + "=" * 70)
    print("Full MANGA Survey Download")
    print("=" * 70)
    
    print("""
The full MANGA survey (~10,000 galaxies, ~10 GB) can be downloaded using:

Option 1: rsync (recommended)
  rsync -avz rsync://data.sdss.org/dr17/manga/ ./data/manga/

Option 2: wget
  wget -r -np -nH --cut-dirs=3 \\
    https://data.sdss.org/sas/dr17/manga/spectro/redux/v2_5_3/ \\
    -P ./data/manga/

Option 3: Web browser
  Visit: https://www.sdss.org/dr17/manga/manga-data/
  Download DAP files to: data/manga/dap/

Required files:
  - DAP (Data Analysis Pipeline) files: */*/stack/manga-*.fits.gz
  - These contain stellar velocity maps (STELLAR_VEL extension)
""")

if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == 'full':
        download_full_survey()
    else:
        n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
        download_sample(n_galaxies=n)
