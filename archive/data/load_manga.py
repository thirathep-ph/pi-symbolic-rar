"""
MANGA Data Downloader and Parser
=================================
Downloads MANGA survey data from SDSS and extracts rotation curves.

MANGA data: https://www.sdss.org/dr17/manga/manga-data/
Reference: Bundy et al. 2015 (ApJ, 798, 7)
"""

import numpy as np
import pandas as pd
from pathlib import Path
import sys
import os
import urllib.request
import json
import time

sys.path.insert(0, str(Path(__file__).parent.parent))

# MANGA data paths
MANGA_URL = "https://data.sdss.org/sas/dr17/manga/spectro/redux/v2_5_3/"
MANGA_LOCAL = Path(__file__).parent.parent / 'data' / 'manga'

def check_manga_data():
    """Check if MANGA data is available locally."""
    print("=" * 70)
    print("MANGA Data Check")
    print("=" * 70)
    
    if MANGA_LOCAL.exists():
        fits_files = list(MANGA_LOCAL.glob('*.fits')) + list(MANGA_LOCAL.glob('*.fits.gz'))
        print(f"Local directory: {MANGA_LOCAL}")
        print(f"FITS files found: {len(fits_files)}")
        
        if len(fits_files) > 0:
            total_size = sum(f.stat().st_size for f in fits_files)
            print(f"Total size: {total_size / 1e9:.2f} GB")
            return True
        else:
            print("No FITS files found.")
            return False
    else:
        print(f"Directory {MANGA_LOCAL} does not exist.")
        return False

def download_manga_sample():
    """Download a small sample of MANGA data for testing."""
    print("\n" + "=" * 70)
    print("Downloading MANGA Sample Data")
    print("=" * 70)
    
    MANGA_LOCAL.mkdir(parents=True, exist_ok=True)
    
    # MANGA data is available through SDSS SAS
    # For a full download, use rsync or wget
    # Example rsync command:
    # rsync -avz rsync://data.sdss.org/dr17/manga/ ./
    
    print("""
MANGA data can be downloaded using:
1. Web browser: https://www.sdss.org/dr17/manga/manga-data/
2. rsync: rsync -avz rsync://data.sdss.org/dr17/manga/ ./data/manga/
3. wget: wget -r -np -nH --cut-dirs=3 URL

For this analysis, we need:
- MANGA spectroscopy cubes (for stellar velocity maps)
- MANGA DAP (Data Analysis Pipeline) outputs (for rotation curves)

A minimal download (~1 GB) includes:
- 100 galaxies for testing
- DAP maps for rotation curves

Full MANGA survey: ~10 GB
""")
    
    return False

def parse_manga_dap_file(filename):
    """
    Parse a MANGA DAP (Data Analysis Pipeline) file.
    
    DAP files contain stellar velocity maps from which
    rotation curves can be extracted.
    
    Parameters
    ----------
    filename : str
        Path to MANGA DAP .fits file
        
    Returns
    -------
    dict
        Extracted rotation curve data
    """
    from astropy.io import fits
    
    try:
        hdul = fits.open(filename)
        
        # DAP file structure:
        # Primary HDU: header
        # Extension 'STELLAR_VEL': stellar velocity map
        # Extension 'STELLAR_VEL_IVAR': inverse variance
        # Extension 'STELLAR_VEL_MASK': mask
        
        if 'STELLAR_VEL' in hdul:
            vel_map = hdul['STELLAR_VEL'].data
            ivar_map = hdul['STELLAR_VEL_IVAR'].data
            mask_map = hdul['STELLAR_VEL_MASK'].data
            
            # Get spatial coordinates
            if 'SPATIAL' in hdul:
                spatial = hdul['SPATIAL'].data
                x = spatial['x']
                y = spatial['y']
            else:
                # Create coordinate grid
                ny, nx = vel_map.shape
                x, y = np.meshgrid(range(nx), range(ny))
            
            hdul.close()
            
            return {
                'vel': vel_map,
                'ivar': ivar_map,
                'mask': mask_map,
                'x': x,
                'y': y,
            }
        else:
            hdul.close()
            return None
            
    except Exception as e:
        print(f"Error reading {filename}: {e}")
        return None

def extract_rotation_curve(vel_map, ivar_map, x, y, pa=0, incl=45):
    """
    Extract rotation curve from stellar velocity map.
    
    Parameters
    ----------
    vel_map : 2D array
        Stellar velocity map (km/s)
    ivar_map : 2D array
        Inverse variance map
    x, y : 2D arrays
        Spatial coordinates (arcsec)
    pa : float
        Position angle (degrees)
    incl : float
        Inclination (degrees)
        
    Returns
    -------
    tuple
        (radius, velocity, error)
    """
    # Convert PA to radians
    pa_rad = np.radians(pa)
    
    # Rotate coordinates to galaxy frame
    x_rot = x * np.cos(pa_rad) + y * np.sin(pa_rad)
    y_rot = -x * np.sin(pa_rad) + y * np.cos(pa_rad)
    
    # Radius
    r = np.sqrt(x_rot**2 + (y_rot / np.cos(np.radians(incl)))**2)
    
    # Extract rotation curve along major axis
    # Use a slit along the major axis
    slit_width = 2  # arcsec
    major_mask = np.abs(y_rot) < slit_width
    
    if major_mask.sum() < 10:
        return None, None, None
    
    r_major = r[major_mask]
    v_major = vel_map[major_mask]
    ivar_major = ivar_map[major_mask]
    
    # Bin in radius
    r_bins = np.arange(0, r_major.max() + 2, 2)
    r_mean = []
    v_mean = []
    v_err = []
    
    for i in range(len(r_bins) - 1):
        in_bin = (r_major >= r_bins[i]) & (r_major < r_bins[i+1])
        if in_bin.sum() > 3:
            r_mean.append(np.mean(r_major[in_bin]))
            v_mean.append(np.median(v_major[in_bin]))
            v_err.append(np.std(v_major[in_bin]) / np.sqrt(in_bin.sum()))
    
    return np.array(r_mean), np.array(v_mean), np.array(v_err)

def main():
    """Check MANGA data status."""
    has_data = check_manga_data()
    
    if not has_data:
        print("\nMANGA data not found locally.")
        download_manga_sample()
        print("\nTo download MANGA data:")
        print("  1. Visit: https://www.sdss.org/dr17/manga/manga-data/")
        print("  2. Download DAP files to: data/manga/")
        print("  3. Re-run this script")
    else:
        print("\nMANGA data is ready for analysis.")
        print("Run manga_rar_analysis.py to compute RAR.")

if __name__ == '__main__':
    main()
