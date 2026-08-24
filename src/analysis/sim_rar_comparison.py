"""
Simulation Ground-Truth Comparison of the Universal Function
=============================================================
Converts published simulation RARs (where V_DM is known exactly from
particles, unlike SPARC where V_DM is inferred) into Pi-space
Pi1(Pi2) and compares with the SPARC-derived universal function
Pi1 = A * Pi2^alpha (A = 0.746, alpha = -0.298).

Relations (from the literature):
- MB-II (Tenneti et al. 2018, MNRAS 474, 3125): power law
      log10(g_obs) = A * log10(g_bar) + B   (m/s^2)
  with four samples: full disk, bright, faint, centrals.
- EAGLE (Ludlow et al. 2017, PRL 118, 161103):
      g_obs = g_bar / (1 - exp(-sqrt(g_bar / g_dag))),  g_dag = 3.0e-10
- FIRE-2 (Mercado et al. 2024): qualitative only (no closed form).

Conversion:
    Pi2 = g_bar / a0,  a0 = 1.2e-10 m/s^2
    Pi1^2 = g_DM / g_bar = g_obs / g_bar - 1
(valid only where g_obs > g_bar)

Output:
- output/sim_rar_comparison.json
- paper/figures/fig8_sim_comparison.png
"""

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.load_sparc import parse_mass_models, compute_derived_quantities  # noqa: E402
from src.analysis.fit_universal_function import bin_by_pi2, fit_power_law  # noqa: E402

A0 = 1.2e-10  # m/s^2

# --- Literature power laws: log10(g_obs) = A*log10(g_bar) + B (both in m/s^2) ---
MB2_SAMPLES = {
    "MB-II full disk": {"A": 0.6849, "B": -2.759, "err": 0.0004},
    "MB-II bright": {"A": 0.6811, "B": -2.784, "err": 0.0006},
    "MB-II faint": {"A": 0.5523, "B": -4.311, "err": 0.0012},
    "MB-II centrals": {"A": 0.6374, "B": -3.215, "err": 0.0005},
}

EAGLE_G_DAG = 3.0e-10  # m/s^2, Ludlow+2017


def g_obs_mb2(g_bar, params):
    """MB-II power-law RAR in m/s^2."""
    return 10.0 ** (params["A"] * np.log10(g_bar) + params["B"])


def g_obs_eagle(g_bar):
    """EAGLE McGaugh-form RAR in m/s^2."""
    return g_bar / (1.0 - np.exp(-np.sqrt(g_bar / EAGLE_G_DAG)))


def main():
    print("=" * 66)
    print("Simulation Ground-Truth Test of the Universal Function")
    print("=" * 66)

    # 1. SPARC reference (same pipeline as fit_universal_function.py)
    data_path = PROJECT_ROOT / "data" / "sparc" / "MassModels_Lelli2016c.mrt"
    df = parse_mass_models(str(data_path))
    df_ml = compute_derived_quantities(df, ml_disk=0.47, ml_bul=1.04)
    mask = df_ml["Vdm"].notna() & (df_ml["Vdm"] > 0)
    dm = df_ml[mask].copy()
    Pi1 = dm["Vdm"].values / (dm["Vbar"].values + 1e-30)
    Pi2 = dm["g_bar"].values / A0
    valid = (
        np.isfinite(Pi1) & np.isfinite(Pi2) & (Pi1 > 0) & (Pi2 > 0) & (Pi1 < 50)
    )
    Pi1, Pi2 = Pi1[valid], Pi2[valid]

    ref_json = PROJECT_ROOT / "output" / "universal_function_fits.json"
    sparc = {"A": 0.746, "alpha": -0.298, "source": "paper.tex canonical values"}
    print(f"  SPARC reference (paper canonical): A=0.746, alpha=-0.298")
    if ref_json.exists():
        ref = json.loads(ref_json.read_text())
        p = ref["fits"]["power_law"]["params"]
        print(f"  (cross-check universal_function_fits.json: A={p['A']:.4f}, alpha={p['alpha']:.4f})")

    A_SPARC, ALPHA_SPARC = sparc["A"], sparc["alpha"]
    GAMMA_SPARC = 1.0 + 2.0 * ALPHA_SPARC

    # 2. Build Pi-space curves from each simulation relation
    pi2_lo, pi2_hi = 0.5 * Pi2.min(), 2.0 * Pi2.max()
    grid = np.logspace(np.log10(pi2_lo), np.log10(pi2_hi), 400)
    g_bar = grid * A0

    sims = {}
    # MB-II power laws
    for name, params in MB2_SAMPLES.items():
        g_obs = g_obs_mb2(g_bar, params)
        Pi1_s = np.sqrt(np.maximum(g_obs / g_bar - 1.0, 0.0))
        m = (g_obs > g_bar) & (Pi1_s > 0.05)
        sims[name] = {"Pi2": grid[m], "Pi1": Pi1_s[m],
                      "relation": f"log10(g_obs) = {params['A']:.4f} log10(g_bar) + {params['B']:.3f}"}
    # EAGLE
    g_obs = g_obs_eagle(g_bar)
    Pi1_s = np.sqrt(np.maximum(g_obs / g_bar - 1.0, 0.0))
    m = (g_obs > g_bar) & (Pi1_s > 0.05)
    sims["EAGLE"] = {"Pi2": grid[m], "Pi1": Pi1_s[m],
                     "relation": f"g_obs = g_bar/(1-exp(-sqrt(g_bar/g_dag))), g_dag={EAGLE_G_DAG:.1e}"}

    # 3. Effective power-law slope of each sim curve in Pi-space
    results = {}
    for name, s in sims.items():
        x, y = np.log10(s["Pi2"]), np.log10(s["Pi1"])
        if len(x) < 10:
            results[name] = {"alpha_eff": None, "gamma_eff": None, "delta_alpha": None,
                             "n_points": int(len(x)), "note": "insufficient valid range"}
            continue
        coef = np.polyfit(x, y, 1)
        alpha_eff = coef[0]
        gamma_eff = 1.0 + 2.0 * alpha_eff
        results[name] = {
            "alpha_eff": float(alpha_eff),
            "gamma_eff": float(gamma_eff),
            "delta_alpha_vs_sparc": float(alpha_eff - ALPHA_SPARC),
            "pi2_range": [float(s["Pi2"].min()), float(s["Pi2"].max())],
            "n_points": int(len(x)),
        }
        print(f"\n  {name:16s}: alpha_eff = {alpha_eff:+.3f}  (SPARC: {ALPHA_SPARC:+.3f}, "
              f"delta = {alpha_eff - ALPHA_SPARC:+.3f}, gamma_eff = {gamma_eff:.2f})")

    print(f"\n  SPARC: alpha = {ALPHA_SPARC:.3f}, gamma = {GAMMA_SPARC:.3f}")

    # 4. Figure
    fig, ax = plt.subplots(figsize=(7.2, 5.2))

    Pi2_c, Pi1_m, Pi1_s, counts = bin_by_pi2(Pi2, Pi1, n_bins=40)
    ax.errorbar(Pi2_c, Pi1_m, yerr=Pi1_s, fmt="o", ms=4, mfc="0.55",
                mec="0.55", ecolor="0.75", elinewidth=0.8, capsize=0,
                zorder=2, label="SPARC binned data (175 galaxies)")

    x_line = np.logspace(np.log10(pi2_lo), np.log10(pi2_hi), 200)
    ax.plot(x_line, A_SPARC * x_line ** ALPHA_SPARC, "k-", lw=2, zorder=4,
            label=r"SPARC universal function: $\Pi_1 = %.2f\,\Pi_2^{%.2f}$"
            % (A_SPARC, ALPHA_SPARC))

    colors = {"MB-II full disk": "#d62728", "MB-II bright": "#ff7f0e",
              "MB-II faint": "#9467bd", "MB-II centrals": "#8c564b",
              "EAGLE": "#1f77b4"}
    for name, s in sims.items():
        r = results[name]
        lbl = name
        if r.get("alpha_eff") is not None:
            lbl += r"  ($\alpha_{\rm eff}=%.2f$)" % r["alpha_eff"]
        ax.plot(s["Pi2"], s["Pi1"], "-", lw=1.8, color=colors[name], zorder=3, label=lbl)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\Pi_2 = g_{\rm bar} / a_0$  (baryonic acceleration in MOND units)")
    ax.set_ylabel(r"$\Pi_1 = V_{\rm DM} / V_{\rm bar}$  (dark-matter-to-baryon velocity ratio)")
    ax.legend(fontsize=8.5, loc="upper right", framealpha=0.95)
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()

    # Save to canonical locations: output/figures (pipeline) + paper/figures (manuscript)
    for fig_dir in [PROJECT_ROOT / "output" / "figures", PROJECT_ROOT / "paper" / "figures"]:
        fig_dir.mkdir(parents=True, exist_ok=True)
        fig_path = fig_dir / "fig8_sim_comparison.png"
        fig.savefig(fig_path, dpi=200, bbox_inches="tight")
        fig.savefig(fig_path.with_suffix(".pdf"), bbox_inches="tight")
        print(f"  Figure saved: {fig_path}")
    # Legacy alias for backward compat (old manuscripts referenced fig6 name)
    legacy = PROJECT_ROOT / "output" / "figures" / "fig6_simulation_comparison.png"
    try:
        import shutil
        shutil.copy2(PROJECT_ROOT / "output" / "figures" / "fig8_sim_comparison.png", legacy)
    except Exception:
        pass
    plt.close(fig)

    # 5. Save JSON
    output = {
        "metadata": {
            "a0_m_s2": A0,
            "sparc_reference": sparc,
            "sparc_gamma": GAMMA_SPARC,
            "pi2_data_range": [float(Pi2.min()), float(Pi2.max())],
            "n_sparc_points": int(len(Pi1)),
        },
        "simulations": {
            name: {"Pi2": s["Pi2"].tolist(), "Pi1": s["Pi1"].tolist(),
                   "relation": s["relation"]}
            for name, s in sims.items()
        },
        "results": results,
    }
    out_path = PROJECT_ROOT / "output" / "sim_rar_comparison.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"  Results saved: {out_path}")
    print("=" * 66)


if __name__ == "__main__":
    main()
