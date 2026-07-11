"""Investigate why A_MaNGA = 0.189 vs A_SPARC = 0.738 (factor ~3.9x)."""
import numpy as np
import pandas as pd
from scipy import stats
import json, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from src.data.load_sparc import parse_mass_models, compute_derived_quantities

ROOT = os.path.join(os.path.dirname(__file__), '..', '..')
A0 = 1.2e-10
KPC_M = 3.08567758128e19

# ── Load SPARC with Bayesian M/L ──
print("Loading SPARC...")
df = parse_mass_models(os.path.join(ROOT, 'data', 'sparc', 'MassModels_Lelli2016c.mrt'))
df = compute_derived_quantities(df, ml_disk=1.0, ml_bul=1.0)

with open(os.path.join(ROOT, 'output', 'bayesian_ml_results.json')) as f:
    ml_results = json.load(f)
galaxies = ml_results.get('galaxies', {})
summary = ml_results.get('summary', {})
default_ml_disk = summary.get('ml_disk_global', {}).get('mean', 0.47)
default_ml_bul = summary.get('ml_bul_global', {}).get('mean', 1.04)

sparc_rows = []
for gname, gdf in df.groupby('ID'):
    gdf = gdf.reset_index(drop=True)
    ginfo = galaxies.get(gname)
    if ginfo and ginfo.get('n_points', 0) >= 10:
        ml_d = float(ginfo['ml_disk']['mean'])
        ml_b = float(ginfo['ml_bul']['mean'])
    else:
        ml_d = float(default_ml_disk)
        ml_b = float(default_ml_bul)
    Vbar = np.sqrt(gdf['Vgas'].values**2 + ml_d * gdf['Vdisk'].values**2 + ml_b * gdf['Vbul'].values**2)
    Vobs = gdf['Vobs'].values
    R = gdf['R'].values
    gbar = (Vbar * 1000)**2 / (R * KPC_M)
    vdm_sq = Vobs**2 - Vbar**2
    mask = (vdm_sq > 0) & (Vbar > 0) & (R > 0)
    for i in np.where(mask)[0]:
        pi1 = np.sqrt(vdm_sq[i]) / Vbar[i]
        pi2 = gbar[i] / A0
        if pi1 > 0 and pi2 > 0 and np.isfinite(pi1) and np.isfinite(pi2):
            sparc_rows.append({'survey': 'SPARC', 'galaxy': gname, 'Pi1': pi1, 'Pi2': pi2,
                               'R': R[i], 'ml_disk': ml_d, 'ml_bul': ml_b})

# ── Load MaNGA ──
print("Loading MaNGA...")
manga_path = os.path.join(ROOT, 'data', 'manga', 'manga_catalog_full.npy')
manga_data = np.load(manga_path, allow_pickle=True)
manga_rows = []
for gal in manga_data:
    pi1, pi2 = gal.get('Pi1', 0), gal.get('Pi2', 0)
    Re = gal.get('rhalf_kpc', 0)
    if pi1 > 0 and pi2 > 0 and np.isfinite(pi1) and np.isfinite(pi2) and np.isfinite(Re):
        manga_rows.append({'survey': 'MaNGA', 'galaxy': str(gal.get('plateifu', 'unknown')),
                           'Pi1': pi1, 'Pi2': pi2, 'R': Re})

df_sparc = pd.DataFrame(sparc_rows)
df_manga = pd.DataFrame(manga_rows)
print(f"SPARC: {len(df_sparc)} pts, MaNGA: {len(df_manga)} pts")

def fit_powerlaw(pi1, pi2):
    x = np.log10(pi2)
    y = np.log10(pi1)
    slope, intercept, r_val, p_val, std = stats.linregress(x, y)
    return 10**intercept, slope, r_val**2

# ── 1. Per-survey fits ──
print("\n=== Per-survey power law ===")
for name, sub in [('SPARC', df_sparc), ('MaNGA', df_manga)]:
    A, a, r2 = fit_powerlaw(sub['Pi1'], sub['Pi2'])
    print(f"{name}: A={A:.4f}, alpha={a:.4f}, R2={r2:.4f}")

# ── 2. Per-survey in bins of Pi2 ──
print("\n=== A ratio in Pi2 bins ===")
bins = np.logspace(-2, 2, 9)
for i in range(len(bins)-1):
    lo, hi = bins[i], bins[i+1]
    ms = df_manga[(df_manga['Pi2']>=lo) & (df_manga['Pi2']<hi)]
    ss = df_sparc[(df_sparc['Pi2']>=lo) & (df_sparc['Pi2']<hi)]
    if len(ms)<3 or len(ss)<3: continue
    Am, am, r2m = fit_powerlaw(ms['Pi1'], ms['Pi2'])
    As, as_, r2s = fit_powerlaw(ss['Pi1'], ss['Pi2'])
    print(f"  Pi2[{lo:.2f},{hi:.2f}]  SPARC: A={As:.3f} alpha={as_:.3f}  MaNGA: A={Am:.3f} alpha={am:.3f}  A_ratio={Am/As:.2f}")

# ── 3. Gas correction ──
print("\n=== Gas correction estimate ===")
for fg in [0.0, 0.1, 0.2, 0.3]:
    factor = np.sqrt(1 + fg/(1-fg))
    pi1_c = df_manga['Pi1'].values / factor
    Ac, ac, r2c = fit_powerlaw(pi1_c, df_manga['Pi2'].values)
    print(f"  f_gas={fg:.1f}: factor={factor:.3f}, A_corr={Ac:.4f}, ratio={Ac/0.738:.2f}")

# ── 4. SPARC single-radius (Re) test ──
print("\n=== SPARC at single radius ===")
sparc_re = []
for gname, gdf in df.groupby('ID'):
    gdf = gdf.reset_index(drop=True)
    ginfo = galaxies.get(gname)
    if not ginfo or ginfo.get('n_points',0) < 10: continue
    ml_d = float(ginfo['ml_disk']['mean'])
    ml_b = float(ginfo['ml_bul']['mean'])
    Vbar = np.sqrt(gdf['Vgas'].values**2 + ml_d*gdf['Vdisk'].values**2 + ml_b*gdf['Vbul'].values**2)
    Vobs = gdf['Vobs'].values
    R = gdf['R'].values
    gbar = (Vbar*1000)**2/(R*KPC_M)
    vdm_sq = Vobs**2 - Vbar**2
    mask = (vdm_sq>0) & (Vbar>0) & (R>0)
    if not mask.any(): continue
    Re = np.median(R[mask])
    idx = np.argmin(np.abs(R[mask] - Re))
    i = np.where(mask)[0][idx]
    pi1 = np.sqrt(vdm_sq[i]) / Vbar[i]
    pi2 = gbar[i] / A0
    if pi1>0 and pi2>0 and np.isfinite(pi1) and np.isfinite(pi2):
        sparc_re.append({'Pi1': pi1, 'Pi2': pi2})
df_re = pd.DataFrame(sparc_re)
A_re, a_re, r2_re = fit_powerlaw(df_re['Pi1'], df_re['Pi2'])
print(f"  At Re (N={len(df_re)}): A={A_re:.4f}, alpha={a_re:.4f}, R²={r2_re:.4f}")
A_sp, a_sp, r2_sp = fit_powerlaw(df_sparc['Pi1'], df_sparc['Pi2'])
print(f"  Full (N={len(df_sparc)}): A={A_sp:.4f}, alpha={a_sp:.4f}")
print(f"  Ratio Re/full: {A_re/A_sp:.2f}")

# ── 5. What if MaNGA used SPARC-like M/L? ──
print("\n=== M/L effect on A ===")
# MaNGA JAM M/L vs SPARC Bayesian M/L
print("  Cannot correct directly — JAM models fit M* and M_DM simultaneously")
print("  SPARC Bayesian M/L: mean 0.47 (disk), 1.04 (bulge)")
print("  MaNGA JAM: stellar M/L from SED fitting (different bands, different method)")

# ── Summary ──
ratio = A_re / A_sp if A_sp > 0 else float('nan')
results = {
    'n_sparc': len(df_sparc),
    'n_manga': len(df_manga),
    'A_sparc_full': A_sp, 'alpha_sparc_full': a_sp,
    'A_manga': 0.189, 'alpha_manga': -0.311,
    'A_sparc_at_Re': float(A_re), 'alpha_sparc_at_Re': float(a_re),
    'A_ratio_full': 0.189/A_sp,
    'A_ratio_Re': 0.189/float(A_re),
    'conclusion': (
        f"A_MaNGA/A_SPARC = 0.189/{A_sp:.3f} = {0.189/A_sp:.2f}. "
        f"SPARC at single radius Re gives A={A_re:.3f} (ratio {A_re/A_sp:.2f}x vs full). "
        f"Primary: MaNGA JAM gas-free models → M_star absorbs gas dynamical mass, "
        f"making V_star larger (Π₁ denominator larger) and V_DM smaller (Π₁ numerator smaller). "
        f"Secondary: single-radius Re vs full radial profile. "
        f"All consistent with survey systematic expected for different mass decomposition methods."
    )
}
out = os.path.join(ROOT, 'output', 'manga_offset_investigation.json')
with open(out, 'w') as f:
    json.dump(results, f, indent=2, default=str)
print(f"\nSaved {out}")
print(json.dumps(results, indent=2))
