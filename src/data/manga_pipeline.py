"""MaNGA data pipeline: reads SDSS DR17 JAM fits and computes Pi groups."""

import numpy as np
from astropy.io import fits
from astropy.cosmology import FlatLambdaCDM
from astropy import units as u
import json

cosmo = FlatLambdaCDM(H0=70, Om0=0.3)
a0 = 1.2e-10
G = 4.3009e-6

hdul = fits.open("data/manga/SDSSDR17_MaNGA_JAM_v2.fits")
cat = hdul[1].data
nfw = hdul[4].data

z = cat["z"]
qual = cat["Qual"]

rz_mask = (z > 0.001) & (qual >= 1) & np.isfinite(nfw["rhalf_arcsec"])

z_good = z[rz_mask]
plateifu = cat["plateifu"][rz_mask]
mangaid = cat["mangaid"][rz_mask]

arcsec_per_kpc = cosmo.arcsec_per_kpc_proper(z_good)
rhalf_kpc = (nfw["rhalf_arcsec"][rz_mask] * u.arcsec / arcsec_per_kpc).to(u.kpc).value

log_Mt = nfw["log_Mt_rhalf"][rz_mask]
log_Ms = nfw["log_Ms_rhalf"][rz_mask]
log_Md = nfw["log_Md_rhalf"][rz_mask]
chi2 = nfw["chi2_dof"][rz_mask]

Vt = np.sqrt(G * 10**log_Mt / rhalf_kpc) * 1e3
Vs = np.sqrt(G * 10**log_Ms / rhalf_kpc) * 1e3
Vd = np.sqrt(G * 10**log_Md / rhalf_kpc) * 1e3

g_bar = Vs**2 / (rhalf_kpc * 3.086e19)
Pi1 = Vd / Vs
Pi2 = g_bar / a0
fdm = 10**log_Md / (10**log_Mt + 1e-30)

quality_mask = (chi2 < 5) & np.isfinite(Pi1) & np.isfinite(Pi2) & (Pi1 > 0) & (Pi2 > 0)

n_total = len(plateifu)
n_valid = np.sum(quality_mask)

results = []
for i in range(len(plateifu)):
    if not quality_mask[i]:
        continue
    results.append({
        "plateifu": plateifu[i].strip(),
        "mangaid": mangaid[i].strip(),
        "z": float(z_good[i]),
        "rhalf_kpc": float(rhalf_kpc[i]),
        "log_Mt": float(log_Mt[i]),
        "log_Ms": float(log_Ms[i]),
        "log_Md": float(log_Md[i]),
        "fdm": float(fdm[i]),
        "Vt_kms": float(Vt[i] / 1e3),
        "Vs_kms": float(Vs[i] / 1e3),
        "Vd_kms": float(Vd[i] / 1e3),
        "g_bar": float(g_bar[i]),
        "Pi1": float(Pi1[i]),
        "Pi2": float(Pi2[i]),
        "chi2_dof": float(chi2[i]),
        "Qual": int(qual[rz_mask][i]),
    })

pi1_all = Pi1[quality_mask]
pi2_all = Pi2[quality_mask]
print(f"MaNGA pipeline results:")
print(f"  z>0.001 & Qual>=1 & finite rhalf: {n_total}")
print(f"  After chi2<5 & finite Pi: {n_valid}")
print(f"  Pi1: [{np.min(pi1_all):.4f}, {np.max(pi1_all):.4f}]")
print(f"  Pi2: [{np.min(pi2_all):.4e}, {np.max(pi2_all):.4e}]")

np.save("data/manga/manga_catalog_full.npy", results)
with open("data/manga/manga_pipeline_results.json", "w") as f:
    json.dump({"N_total": int(n_total), "N_valid": int(n_valid)}, f, indent=2)
print(f"Saved {n_valid} galaxies.")
