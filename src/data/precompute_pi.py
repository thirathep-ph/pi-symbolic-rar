"""Precompute Pi1/Pi2 groups for SPARC and MaNGA surveys."""

import numpy as np
import pandas as pd
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.data.load_sparc import parse_mass_models, compute_derived_quantities

SPARC_DIR = Path("data") / "sparc"
DATA_DIR = Path("data")
OUTPUT_DIR = Path("output")
A0 = 1.2e-10

def compute_pi_sparc():
    print("Loading SPARC data...")
    df = parse_mass_models(str(SPARC_DIR / "MassModels_Lelli2016c.mrt"))
    df = compute_derived_quantities(df, ml_disk=1.0, ml_bul=1.0)
    print(f"  SPARC raw: {len(df)} rows, {df.ID.nunique()} galaxies")

    bayes_path = Path("output/bayesian_ml_results.json")
    if bayes_path.exists():
        with open(bayes_path) as f:
            ml_results = json.load(f)
        galaxies = ml_results.get("galaxies", {})
        summary = ml_results.get("summary", {})
        default_ml_disk = summary.get("ml_disk_global", {}).get("mean", 0.47)
        default_ml_bul = summary.get("ml_bul_global", {}).get("mean", 1.04)
    else:
        print("  Note: output/bayesian_ml_results.json not found, using defaults 0.47/1.04")
        galaxies = {}
        default_ml_disk, default_ml_bul = 0.47, 1.04

    rows = []
    for gname, gdf in df.groupby("ID"):
        gdf = gdf.reset_index(drop=True)
        ginfo = galaxies.get(gname)
        if ginfo and ginfo["n_points"] >= 10:
            ml_d = float(ginfo["ml_disk"]["mean"])
            ml_b = float(ginfo["ml_bul"]["mean"])
        else:
            ml_d = float(default_ml_disk)
            ml_b = float(default_ml_bul)

        Vbar_new = np.sqrt(
            gdf["Vgas"].values**2 +
            ml_d * gdf["Vdisk"].values**2 +
            ml_b * gdf["Vbul"].values**2
        )
        Vobs = gdf["Vobs"].values
        Vdm_new = np.sqrt(np.maximum(Vobs**2 - Vbar_new**2, 0))
        g_bar_new = (Vbar_new * 1000)**2 / (gdf["R"].values * 3.086e19)
        Pi2 = g_bar_new / A0
        Pi1 = np.where(Vbar_new > 0, Vdm_new / Vbar_new, np.nan)

        valid = (Pi1 > 0) & (Pi2 > 0) & np.isfinite(Pi1) & np.isfinite(Pi2)
        for i in np.where(valid)[0]:
            rows.append({
                "galaxy": gname, "survey": "SPARC",
                "Pi1": float(Pi1[i]), "Pi2": float(Pi2[i]),
                "ml_disk": ml_d, "ml_bul": ml_b,
            })

    sparc_pi = pd.DataFrame(rows)
    print(f"  SPARC Pi: {len(sparc_pi)} rows, {sparc_pi.galaxy.nunique()} galaxies")
    print(f"  Pi1 [{sparc_pi.Pi1.min():.4f}, {sparc_pi.Pi1.max():.4f}]")
    print(f"  Pi2 [{sparc_pi.Pi2.min():.4f}, {sparc_pi.Pi2.max():.4f}]")
    return sparc_pi

def compute_pi_manga():
    print("Loading MaNGA data...")
    f = DATA_DIR / "manga" / "manga_catalog_full.npy"
    if not f.exists():
        f = Path("data") / "manga" / "manga_catalog_full.npy"
    if not f.exists():
        raise FileNotFoundError("manga_catalog_full.npy not found")
    data = np.load(f, allow_pickle=True)
    if data.ndim == 0:
        data = [data.item()]
    rows = []
    for gal in data:
        Pi1, Pi2 = gal.get("Pi1", 0), gal.get("Pi2", 0)
        if Pi1 > 0 and Pi2 > 0 and np.isfinite(Pi1) and np.isfinite(Pi2):
            rows.append({
                "galaxy": gal.get("plateifu", "unknown"), "survey": "MaNGA",
                "Pi1": float(Pi1), "Pi2": float(Pi2),
                "ml_disk": np.nan, "ml_bul": np.nan,
            })
    manga_pi = pd.DataFrame(rows)
    print(f"  MaNGA Pi: {len(manga_pi)} rows, {manga_pi.galaxy.nunique()} galaxies")
    print(f"  Pi1 [{manga_pi.Pi1.min():.4f}, {manga_pi.Pi1.max():.4f}]")
    print(f"  Pi2 [{manga_pi.Pi2.min():.4f}, {manga_pi.Pi2.max():.4f}]")
    return manga_pi

if __name__ == "__main__":
    sparc_pi = compute_pi_sparc()
    manga_pi = compute_pi_manga()
    combined = pd.concat([sparc_pi, manga_pi], ignore_index=True)
    print(f"\nCombined: {len(combined)} rows")
    print(f"  SPARC: {len(sparc_pi)}, MaNGA: {len(manga_pi)}")
    combined.to_csv(OUTPUT_DIR / "cross_survey_pi.csv", index=False)
    print("Saved to output/cross_survey_pi.csv")
