"""
SPARC Data Loader
=================
Parses the SPARC MassModels_Lelli2016c.mrt file and individual rotation curve files.
Computes derived quantities: g_obs, g_bar, Vbar, Vdm.

References:
    Lelli, McGaugh, Schombert (2016) - SPARC: Mass Models for 175 Disk Galaxies
    https://astroweb.cwru.edu/SPARC/
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, Tuple

# Physical constants
KPC_TO_M = 3.08567758128e19  # 1 kpc in meters
KM_S_TO_M_S = 1000.0  # 1 km/s in m/s


def parse_sparc_catalog(filepath: str) -> pd.DataFrame:
    """
    Parse the SPARC galaxy catalog .mrt file (SPARC_Lelli2016c.mrt).

    Contains per-galaxy metadata: Hubble type T, distance, inclination,
    luminosity, surface brightness, HI mass, Vflat, quality flag Q.

    Columns parsed via whitespace split (tokens per line):
        ID, T, D, e_D, f_D, Inc, e_Inc, L36, e_L36, Reff, SBeff,
        Rdisk, SBdisk, MHI, RHI, Vflat, e_Vflat, Q, Ref
    """
    records = []
    with open(filepath, 'r') as f:
        lines = f.readlines()

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        # Skip header, notes, references
        if (stripped.startswith('Title:') or stripped.startswith('Authors:') or
            stripped.startswith('Table:') or stripped.startswith('====') or
            stripped.startswith('Byte') or stripped.startswith('----') or
            stripped.startswith('Note') or stripped.startswith('  |') or
            stripped.startswith('   |') or '=' in stripped[:5] or
            '---' in stripped[:5]):
            continue
        tokens = stripped.split()
        # Data lines have 19 tokens; reference table entries are shorter
        if len(tokens) < 18 or len(tokens) > 20:
            continue
        try:
            galaxy = tokens[0]
            T = int(tokens[1])
            D = float(tokens[2])
            e_D = float(tokens[3])
            f_D = int(tokens[4])
            Inc = float(tokens[5])
            e_Inc = float(tokens[6])
            L36 = float(tokens[7])
            e_L36 = float(tokens[8])
            Reff = float(tokens[9])
            SBeff = float(tokens[10])
            Rdisk = float(tokens[11])
            SBdisk = float(tokens[12])
            MHI = float(tokens[13])
            RHI = float(tokens[14])
            Vflat = float(tokens[15])
            e_Vflat = float(tokens[16])
            Q = int(tokens[17])
            ref = ' '.join(tokens[18:]) if len(tokens) > 18 else ''

            records.append({
                'ID': galaxy, 'T': T, 'D': D, 'e_D': e_D, 'f_D': f_D,
                'Inc': Inc, 'e_Inc': e_Inc, 'L36': L36, 'e_L36': e_L36,
                'Reff': Reff, 'SBeff': SBeff, 'Rdisk': Rdisk, 'SBdisk': SBdisk,
                'MHI': MHI, 'RHI': RHI, 'Vflat': Vflat, 'e_Vflat': e_Vflat,
                'Q': Q, 'Ref': ref,
            })
        except (ValueError, IndexError):
            continue

    df = pd.DataFrame(records)

    def t_to_class(t):
        if t < 0:
            return 'unknown'
        elif t <= 2:
            return 'early'
        elif t <= 6:
            return 'intermediate'
        else:
            return 'late'
    df['class'] = df['T'].apply(t_to_class)
    print(f"Catalog: {len(df)} galaxies ({df['class'].value_counts().to_dict()})")
    return df


def parse_mass_models(filepath: str) -> pd.DataFrame:
    """
    Parse the SPARC mass models .mrt file.
    
    The file has a fixed-width format with columns:
    ID (1-11), D (13-18), R (20-25), Vobs (27-32), e_Vobs (34-38),
    Vgas (40-45), Vdisk (47-52), Vbul (54-59), SBdisk (61-67), SBbul (69-76)
    
    Parameters
    ----------
    filepath : str
        Path to the MassModels_Lelli2016c.mrt file
        
    Returns
    -------
    pd.DataFrame
        DataFrame with parsed data
    """
    records = []
    
    with open(filepath, 'r') as f:
        lines = f.readlines()
    
    # Skip header lines (first 25 lines contain column descriptions)
    data_start = 0
    for i, line in enumerate(lines):
        if line.strip() and line[0] != '#' and line[0] != '|' and line[0] != 'B':
            # Check if this looks like data (starts with a galaxy name)
            if line[0].isalpha() or line[0].isdigit():
                data_start = i
                break
    
    # Actually, let's be smarter: skip until we find the first data line
    # Data lines start with a galaxy ID (letters/numbers) followed by spaces
    for i, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        # Skip header/description lines
        if stripped.startswith('Title:') or stripped.startswith('Authors:') or \
           stripped.startswith('Table:') or stripped.startswith('====') or \
           stripped.startswith('Byte') or stripped.startswith('Note') or \
           stripped.startswith('   |') or stripped.startswith('|---'):
            continue
        # Check if first token looks like a galaxy ID (alphanumeric, not a number)
        first_token = stripped.split()[0] if stripped.split() else ''
        if first_token and (first_token[0].isalpha() or first_token.isdigit()):
            data_start = i
            break
    
    print(f"Data starts at line {data_start + 1}")
    
    for line in lines[data_start:]:
        stripped = line.strip()
        if not stripped:
            continue
        
        try:
            # Fixed-width parsing based on the byte-by-byte description
            # Bytes: 1-11 ID, 13-18 D, 20-25 R, 27-32 Vobs, 34-38 e_Vobs,
            #        40-45 Vgas, 47-52 Vdisk, 54-59 Vbul, 61-67 SBdisk, 69-76 SBbul
            if len(line) < 76:
                continue
            
            galaxy_id = line[0:11].strip()
            if not galaxy_id:
                continue
            
            D = float(line[12:18].strip())
            R = float(line[19:25].strip())
            Vobs = float(line[26:32].strip())
            e_Vobs = float(line[33:38].strip())
            Vgas = float(line[39:45].strip())
            Vdisk = float(line[46:52].strip())
            Vbul = float(line[53:59].strip())
            SBdisk = float(line[60:67].strip())
            SBbul = float(line[68:76].strip())
            
            records.append({
                'ID': galaxy_id,
                'D': D,           # Distance in Mpc
                'R': R,           # Radius in kpc
                'Vobs': Vobs,     # Observed velocity in km/s
                'e_Vobs': e_Vobs, # Uncertainty in km/s
                'Vgas': Vgas,     # Gas velocity contribution in km/s
                'Vdisk': Vdisk,   # Disk velocity contribution in km/s (M/L=1)
                'Vbul': Vbul,     # Bulge velocity contribution in km/s (M/L=1)
                'SBdisk': SBdisk, # Disk surface brightness in L_sun/pc^2
                'SBbul': SBbul,   # Bulge surface brightness in L_sun/pc^2
            })
        except (ValueError, IndexError):
            continue
    
    df = pd.DataFrame(records)
    print(f"Parsed {len(df)} data points from {df['ID'].nunique()} galaxies")
    return df


def compute_derived_quantities(df: pd.DataFrame, 
                                ml_disk: float = 1.0, 
                                ml_bul: float = 1.0) -> pd.DataFrame:
    """
    Compute derived quantities from SPARC data.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame from parse_mass_models()
    ml_disk : float
        Mass-to-light ratio for disk (default 1.0)
    ml_bul : float
        Mass-to-light ratio for bulge (default 1.0)
        
    Returns
    -------
    pd.DataFrame
        DataFrame with additional columns for derived quantities
    """
    result = df.copy()
    
    # Baryonic velocity: Vbar^2 = Vgas^2 + (M/L_disk)*Vdisk^2 + (M/L_bul)*Vbul^2
    # Vgas already includes factor 1.33 for helium
    result['Vbar'] = np.sqrt(
        result['Vgas']**2 + 
        ml_disk * result['Vdisk']**2 + 
        ml_bul * result['Vbul']**2
    )
    
    # Observed acceleration: g_obs = Vobs^2 / R  (convert to m/s^2)
    result['g_obs'] = (result['Vobs'] * KM_S_TO_M_S)**2 / (result['R'] * KPC_TO_M)
    
    # Baryonic acceleration: g_bar = Vbar^2 / R  (convert to m/s^2)
    result['g_bar'] = (result['Vbar'] * KM_S_TO_M_S)**2 / (result['R'] * KPC_TO_M)
    
    # Log10 of accelerations (for plotting)
    result['log_g_obs'] = np.log10(result['g_obs'])
    result['log_g_bar'] = np.log10(result['g_bar'])
    
    # Dark matter velocity: Vdm^2 = Vobs^2 - Vbar^2
    # Only compute where Vobs > Vbar (physical)
    vdm_sq = result['Vobs']**2 - result['Vbar']**2
    result['Vdm'] = np.where(vdm_sq > 0, np.sqrt(vdm_sq), np.nan)
    
    # Dark matter acceleration: g_dm = g_obs - g_bar
    result['g_dm'] = result['g_obs'] - result['g_bar']
    result['log_g_dm'] = np.log10(np.maximum(result['g_dm'], 1e-15))
    
    # Fractional contribution
    result['f_dm'] = np.where(result['Vobs'] > 0, 
                               result['Vdm'] / result['Vobs'], np.nan)
    
    return result


def add_quality_flags(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add quality flags to data points without filtering any out.
    
    SPARC data is already curated by Lelli+2016. Rather than applying
    arbitrary cuts, we flag potentially problematic points for later
    analysis. This ensures transparency and reproducibility.
    
    Flags:
    - flag_negative_dm: Vobs < Vbar (negative DM contribution)
    - flag_high_error: e_Vobs / Vobs > 0.5
    - flag_negative_gas: Vgas < 0 (beam smearing effects)
    - flag_low_g_bar: g_bar < 1e-13 m/s^2 (very low acceleration)
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with derived quantities
        
    Returns
    -------
    pd.DataFrame
        DataFrame with additional flag columns
    """
    result = df.copy()
    
    # Flag: negative DM contribution (Vobs < Vbar)
    result['flag_negative_dm'] = result['Vobs'] < result['Vbar']
    
    # Flag: high fractional error
    result['flag_high_error'] = result['e_Vobs'] / result['Vobs'] > 0.5
    
    # Flag: negative gas contribution (beam smearing)
    result['flag_negative_gas'] = result['Vgas'] < 0
    
    # Flag: very low baryonic acceleration
    result['flag_low_g_bar'] = result['g_bar'] < 1e-13
    
    # Combined flag: any issue
    result['flag_any'] = (result['flag_negative_dm'] |
                           result['flag_high_error'] |
                           result['flag_negative_gas'] |
                           result['flag_low_g_bar'])
    
    n_flagged = result['flag_any'].sum()
    print(f"Quality flags added: {n_flagged}/{len(result)} points flagged ({100*n_flagged/len(result):.1f}%)")
    print(f"  - Negative DM:      {result['flag_negative_dm'].sum()}")
    print(f"  - High error:       {result['flag_high_error'].sum()}")
    print(f"  - Negative gas:     {result['flag_negative_gas'].sum()}")
    print(f"  - Low g_bar:        {result['flag_low_g_bar'].sum()}")
    
    return result


def get_galaxy_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute per-galaxy summary statistics.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with derived quantities and quality flags
        
    Returns
    -------
    pd.DataFrame
        Per-galaxy summary
    """
    # Columns to aggregate - handle both with and without flags
    agg_dict = {
        'D': 'first',
        'R': 'max',           # Maximum radius (extent of rotation curve)
        'Vobs': 'max',        # Maximum observed velocity (Vflat proxy)
        'Vbar': 'max',
        'Vdm': 'max',
        'g_obs': 'max',
        'g_bar': 'max',
        'SBdisk': 'first',    # Central surface brightness
        'SBbul': 'first',
        'Vgas': 'mean',
        'Vdisk': 'mean',
        'Vbul': 'mean',
    }
    
    # Add flag columns if they exist
    for flag_col in ['flag_negative_dm', 'flag_high_error',
                      'flag_negative_gas', 'flag_low_g_bar', 'flag_any']:
        if flag_col in df.columns:
            agg_dict[flag_col] = 'any'
    
    summary = df.groupby('ID').agg(agg_dict).reset_index()
    
    # Rename columns for clarity
    rename_map = {
        'R': 'R_max',
        'Vobs': 'Vobs_max',
        'Vbar': 'Vbar_max',
        'Vdm': 'Vdm_max',
        'g_obs': 'g_obs_max',
        'g_bar': 'g_bar_max',
        'Vgas': 'Vgas_mean',
        'Vdisk': 'Vdisk_mean',
        'Vbul': 'Vbul_mean',
    }
    summary = summary.rename(columns=rename_map)
    
    # Compute gas fraction
    summary['fgas'] = summary['Vgas_mean'] / (summary['Vgas_mean'] + summary['Vdisk_mean'] + summary['Vbul_mean'] + 1e-10)
    
    print(f"Galaxy summary: {len(summary)} galaxies")
    return summary


def load_sparc_data(mass_models_path: str,
                    ml_disk: float = 1.0,
                    ml_bul: float = 1.0,
                    add_flags: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Complete pipeline to load and process SPARC data.
    
    Uses all data points without filtering. Quality flags are added
    for transparency, but no data is discarded.
    
    Parameters
    ----------
    mass_models_path : str
        Path to MassModels_Lelli2016c.mrt
    ml_disk : float
        Mass-to-light ratio for disk
    ml_bul : float
        Mass-to-light ratio for bulge
    add_flags : bool
        Whether to add quality flags (default: True)
        
    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        (full_data, galaxy_summary)
    """
    print("=" * 60)
    print("SPARC Data Loader")
    print("=" * 60)
    
    # Parse raw data
    df = parse_mass_models(mass_models_path)
    
    # Compute derived quantities
    df = compute_derived_quantities(df, ml_disk=ml_disk, ml_bul=ml_bul)
    
    # Add quality flags (no filtering)
    if add_flags:
        df = add_quality_flags(df)
    
    # Galaxy summary
    summary = get_galaxy_summary(df)
    
    print(f"\nData shape: {df.shape}")
    print(f"Galaxies: {df['ID'].nunique()}")
    print(f"R range: [{df['R'].min():.2f}, {df['R'].max():.2f}] kpc")
    print(f"Vobs range: [{df['Vobs'].min():.2f}, {df['Vobs'].max():.2f}] km/s")
    print(f"g_obs range: [{df['g_obs'].min():.2e}, {df['g_obs'].max():.2e}] m/s^2")
    print(f"g_bar range: [{df['g_bar'].min():.2e}, {df['g_bar'].max():.2e}] m/s^2")
    print("=" * 60)
    
    return df, summary


A0 = 1.2e-10  # MOND acceleration scale, m/s^2


def compute_pi_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Compute dimensionless Pi groups from SPARC data.

    Pi1 = V_DM / V_bar
    Pi2 = g_bar / a0  (a0 = 1.2e-10 m/s^2)
    """
    result = df.copy()
    Vdm = result['Vdm'].values
    Vb = result['Vbar'].values
    g_bar = result['g_bar'].values

    result['Pi1'] = np.where((Vdm > 0) & (Vb > 0), Vdm / Vb, np.nan)
    result['Pi2'] = g_bar / A0
    return result


def load_sparc_with_metadata(mass_models_path: str,
                              catalog_path: str,
                              ml_disk: float = 0.47,
                              ml_bul: float = 1.04) -> pd.DataFrame:
    """Load SPARC data, compute Pi groups, and join catalog metadata.

    Returns per-ring DataFrame with Pi1, Pi2, T-type, Q, Vflat, etc.
    """
    df = parse_mass_models(mass_models_path)
    df = compute_derived_quantities(df, ml_disk=ml_disk, ml_bul=ml_bul)
    # Keep only points with valid Vdm
    df = df[df['Vdm'].notna() & (df['Vdm'] > 0)].copy()
    df = compute_pi_groups(df)
    # Remove inf/nan
    df = df[(df['Pi1'] > 0) & (df['Pi2'] > 0) & np.isfinite(df['Pi1']) & np.isfinite(df['Pi2'])]
    # Join catalog metadata
    catalog = parse_sparc_catalog(catalog_path)
    df = df.merge(catalog[['ID', 'T', 'class', 'Q', 'Vflat', 'e_Vflat',
                           'L36', 'MHI', 'Inc', 'Reff', 'Rdisk']],
                  on='ID', how='left')
    print(f"Loaded {len(df)} points from {df['ID'].nunique()} galaxies with metadata")
    return df


if __name__ == '__main__':
    # Test the loader
    data_path = Path(__file__).parent.parent.parent / 'data' / 'sparc' / 'MassModels_Lelli2016c.mrt'
    df, summary = load_sparc_data(str(data_path))
    print("\nFirst 5 rows:")
    print(df[['ID', 'R', 'Vobs', 'Vbar', 'g_obs', 'g_bar']].head())
    print("\nGalaxy summary (first 5):")
    print(summary.head())
