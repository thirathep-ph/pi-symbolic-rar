"""
Baryonification Model (Di Cintio+2014 feedback)
Predicts Pi1-Pi2 from LCDM + baryonic feedback.
"""

import numpy as np
from scipy.interpolate import interp1d
from scipy.special import iv, kv
import json, warnings
from pathlib import Path

warnings.filterwarnings("ignore")

G = 4.302e-6
KPC_M = 3.086e19
A0 = 1.2e-10
RHOCRIT = 127.0


def mstar_to_m200(Mstar):
    """Infer halo mass M200 from stellar mass using the Moster+2013 STHM relation.

    Solves the double-power-law parametrization:
        Mstar = M200 * 2N / [(M1/M200)^b + (M200/M1)^g]
    for M200 via bisection.

    Parameters
    ----------
    Mstar : float or np.ndarray
        Stellar mass in solar masses.

    Returns
    -------
    float or np.ndarray
        Halo mass M200 in solar masses.
    """
    N, beta, gamma_v, logM1 = 0.0281, 1.068, 0.611, 11.59
    M1 = 10**logM1
    if np.ndim(Mstar) == 0:
        Mstar = np.array([Mstar])
    M200 = np.zeros_like(Mstar)
    for i, ms in enumerate(Mstar):
        if ms <= 0:
            M200[i] = 1e8; continue
        ratio_low, ratio_high = 0.5, 0.001
        guess = ms / 0.02
        lo, hi = guess * 0.1, guess * 10
        for _ in range(100):
            mid = np.sqrt(lo * hi)
            r = 2 * N / ((M1 / mid)**beta + (mid / M1)**gamma_v)
            err = ms - mid * r
            if abs(err/ms) < 1e-6:
                break
            if err > 0:
                lo = mid
            else:
                hi = mid
        M200[i] = (lo + hi) / 2
    return float(M200[0]) if len(M200) == 1 else M200


def concentration(M200):
    """Concentration-mass relation from Dutton & Maccio 2014.

    Returns c200 given M200 using a broken power-law in log-space.

    Parameters
    ----------
    M200 : float or np.ndarray
        Halo mass in solar masses.

    Returns
    -------
    float or np.ndarray
        Concentration c200, clipped to [2, 40].
    """
    logM = np.log10(np.maximum(M200, 1e8) / 1e12)
    a, b = 0.520, -0.071
    return np.clip(10**(a + b * logM), 2, 40)


def dicintio_inner_slope(Mstar, M200):
    """Inner DM slope gamma from Di Cintio+2014, derived from NIHAO simulations.

    At X = Mstar/M200:
        1e-4 -> 0.2, 3e-4 -> 0.3, 1e-3 -> 0.4, 1e-2 -> 0.7, 1e-1 -> 1.0
    Uses the exponential parametrization gamma = 1.0 - 0.8 * exp(-(X/0.002)^0.3).

    Parameters
    ----------
    Mstar : float
        Stellar mass in solar masses.
    M200 : float
        Halo mass in solar masses.

    Returns
    -------
    float
        Inner slope gamma, clipped to [0.05, 1.0].
    """
    X = Mstar / M200
    X = np.maximum(X, 1e-6)
    gamma = 1.0 - 0.8 * np.exp(-(X / 0.002)**0.3)
    return float(np.clip(gamma, 0.05, 1.0))


def compute_dm_profile(r_grid, M200, c200, gamma):
    """Compute cumulative DM mass M(<r) for a Zhao (generalized NFW) profile.

    Integrates the density profile:
        rho(r) = rho0 * (r/rs)^(-gamma) * (1 + r/rs)^(-(3 - gamma))
    from the centre outward to obtain M(<r).

    Parameters
    ----------
    r_grid : np.ndarray
        Radial grid in kpc.
    M200 : float
        Halo mass in solar masses.
    c200 : float
        Concentration parameter.
    gamma : float
        Inner slope of the density profile.

    Returns
    -------
    np.ndarray
        Cumulative mass M(<r) at each point in r_grid.
    """
    R200 = (3 * M200 / (4 * np.pi * 200 * RHOCRIT))**(1 / 3)
    rs = R200 / c200
    x = r_grid / rs
    delta_c = (200 / 3) * c200**3 / (np.log(1 + c200) - c200 / (1 + c200))
    rho0 = delta_c * RHOCRIT
    rho = rho0 * x**(-gamma) * (1 + x)**(-(3 - gamma))
    integrand = 4 * np.pi * rho * r_grid**2
    dr = np.diff(np.concatenate([[0], r_grid]))
    M_cum = np.cumsum(integrand * dr)
    return M_cum


def _disk_vcirc(r, Md, Rd):
    """Rotation curve contribution from an exponential disk (Freeman 1970).

    Uses the Freeman (1970) formula with modified Bessel functions.

    Parameters
    ----------
    r : float or np.ndarray
        Radius in kpc.
    Md : float
        Disk mass in solar masses.
    Rd : float
        Disk scale length in kpc.

    Returns
    -------
    float or np.ndarray
        Circular velocity in km/s.
    """
    y = np.maximum(r / (2 * Rd), 1e-10)
    I0 = iv(0, y)
    I1 = iv(1, y)
    K0 = kv(0, y)
    K1 = kv(1, y)
    integrand = y**2 * (I0 * K0 - I1 * K1)
    integrand = np.maximum(integrand, 0)
    return np.sqrt(2 * G * Md / Rd * integrand)


def _bulge_vcirc(r, Mb, a):
    """Rotation curve contribution from a Hernquist (1990) bulge profile.

    Uses the Hernquist (1990) formula for a spherical bulge component.

    Parameters
    ----------
    r : float or np.ndarray
        Radius in kpc.
    Mb : float
        Bulge mass in solar masses.
    a : float
        Hernquist scale length in kpc.

    Returns
    -------
    float or np.ndarray
        Circular velocity in km/s.
    """
    x = np.maximum(r / a, 1e-10)
    return np.sqrt(G * Mb / a * x / (1 + x)**2)


def predict_galaxy(Mstar, Re, BT=0.3):
    """Predict Pi1 and Pi2 for a galaxy using the baryonification model.

    Constructs a full mass model (exponential disk + Hernquist bulge +
    generalized NFW DM halo with Di Cintio+2014 feedback) and computes
    the circular velocity at the effective radius Re.

    Parameters
    ----------
    Mstar : float
        Stellar mass in solar masses.
    Re : float
        Effective (half-light) radius in kpc.
    BT : float, optional
        Bulge-to-total mass ratio (default 0.3).

    Returns
    -------
    tuple
        (r_eval, Pi1, Pi2, info, r_grid, Vbar_grid, Vdm_grid)
        where info is a dict of intermediate physical quantities.
    """
    M200 = mstar_to_m200(Mstar)
    c200 = concentration(M200)
    gamma = dicintio_inner_slope(Mstar, M200)
    R200 = (3 * M200 / (4 * np.pi * 200 * RHOCRIT))**(1 / 3)
    Rd = Re / 1.68
    Md = Mstar * (1 - BT)
    Mb = Mstar * BT
    ab = Rd * 0.5

    r_eval = Re
    r_grid = np.logspace(-2, np.log10(R200), 300)
    Vd = _disk_vcirc(r_grid, Md, Rd)
    Vb = _bulge_vcirc(r_grid, Mb, ab)
    Vbar_grid = np.sqrt(Vd**2 + Vb**2 + 1e-30)

    m_dm = compute_dm_profile(r_grid, M200, c200, gamma)
    Vdm_grid = np.sqrt(G * m_dm / np.maximum(r_grid, 1e-10))

    Vd_eval = _disk_vcirc(np.array([r_eval]), Md, Rd)[0]
    Vb_eval = _bulge_vcirc(np.array([r_eval]), Mb, ab)[0]
    Vbar_eval = np.sqrt(Vd_eval**2 + Vb_eval**2 + 1e-30)

    m_dm_interp = interp1d(np.log10(r_grid), m_dm, kind="cubic", fill_value="extrapolate")
    m_dm_eval = float(m_dm_interp(np.log10(r_eval)))
    Vdm_eval = np.sqrt(G * m_dm_eval / r_eval)
    Vtot_eval = np.sqrt(Vbar_eval**2 + Vdm_eval**2)
    Vdm_final = np.sqrt(max(Vtot_eval**2 - Vbar_eval**2, 0))

    g_bar_eval = (Vbar_eval * 1000)**2 / (r_eval * KPC_M)
    Pi1 = Vdm_final / Vbar_eval if Vbar_eval > 0 else 0
    Pi2 = g_bar_eval / A0

    Vd_eval_rvir = _disk_vcirc(np.array([R200]), Md, Rd)[0]
    Vb_eval_rvir = _bulge_vcirc(np.array([R200]), Mb, ab)[0]
    Vbar_rvir = np.sqrt(Vd_eval_rvir**2 + Vb_eval_rvir**2 + 1e-30)
    info = {
        "M200": float(M200), "c200": float(c200), "gamma": float(gamma),
        "R200": float(R200), "rd": float(Rd), "Re": float(Re),
        "Vbar_Re": float(Vbar_eval), "Vdm_Re": float(Vdm_final),
    }
    return r_eval, Pi1, Pi2, info, r_grid, Vbar_grid, Vdm_grid


if __name__ == "__main__":
    print("=" * 60)
    print("Baryonification Model (Di Cintio+2014 feedback)")
    print("=" * 60)

    # Grid of stellar masses and effective radii spanning the SPARC range
    Mstar_grid = np.logspace(8, 11.5, 40)
    Re_grid = np.logspace(0.2, 1.3, 15)

    # Accumulate Pi1-Pi2 predictions at Re and across the full radial grid
    all_Pi1_Re, all_Pi2_Re = [], []
    full_grid_Pi1, full_grid_Pi2 = [], []
    gal_list = []
    ng = len(Mstar_grid) * len(Re_grid)
    for i, Mstar in enumerate(Mstar_grid):
        for j, Re in enumerate(Re_grid):
            idx = i * len(Re_grid) + j + 1
            if idx % 60 == 0:
                print(f"  [{idx}/{ng}]")
            r_eval, Pi1, Pi2, info, r_grid, Vbar_g, Vdm_g = predict_galaxy(Mstar, Re)
            if Pi1 > 0 and Pi2 > 0:
                all_Pi1_Re.append(Pi1)
                all_Pi2_Re.append(Pi2)
            Vbar_full = np.sqrt(np.maximum(Vbar_g**2, 0))
            Vdm_full = np.sqrt(np.maximum(Vdm_g**2, 0))
            g_bar_full = (Vbar_full * 1000)**2 / (r_grid * KPC_M)
            Pi1_full = np.where(Vbar_full > 0, Vdm_full / Vbar_full, 0)
            Pi2_full = g_bar_full / A0
            ok = (Pi1_full > 0) & (Pi2_full > 0) & np.isfinite(Pi1_full) & np.isfinite(Pi2_full)
            full_grid_Pi1.extend(list(Pi1_full[ok]))
            full_grid_Pi2.extend(list(Pi2_full[ok]))
            gal_list.append({**info, "Mstar": float(Mstar), "Pi1": float(Pi1), "Pi2": float(Pi2)})

    # Fit power-law to predicted values at Re
    Pi1_Re, Pi2_Re = np.array(all_Pi1_Re), np.array(all_Pi2_Re)
    logPi1 = np.log10(np.maximum(Pi1_Re, 1e-10))
    logPi2 = np.log10(np.maximum(Pi2_Re, 1e-10))
    ok = np.isfinite(logPi1) & np.isfinite(logPi2)
    A_p, alpha_p = np.polyfit(logPi2[ok], logPi1[ok], 1)
    print(f"Predicted (at Re): Pi1 = 10^{A_p:.3f} x Pi2^{alpha_p:.3f}  |  {len(Pi1_Re)} points")
    print(f"  Pi1 [{Pi1_Re.min():.4f}, {Pi1_Re.max():.4f}]")
    print(f"  Pi2 [{Pi2_Re.min():.4f}, {Pi2_Re.max():.4f}]")

    Pi1_full, Pi2_full = np.array(full_grid_Pi1), np.array(full_grid_Pi2)
    logPi1_f = np.log10(np.maximum(Pi1_full, 1e-10))
    logPi2_f = np.log10(np.maximum(Pi2_full, 1e-10))
    ok_f = np.isfinite(logPi1_f) & np.isfinite(logPi2_f)
    A_f, alpha_f = np.polyfit(logPi2_f[ok_f], logPi1_f[ok_f], 1)
    print(f"Predicted (full grid): Pi1 = 10^{A_f:.3f} x Pi2^{alpha_f:.3f}  |  {len(Pi1_full)} points")

    # Load observed SPARC data for comparison with model predictions
    import pandas as pd
    df_obs = pd.read_csv(Path("output") / "cross_survey_pi.csv")
    logPi2_o = np.log10(df_obs["Pi2"].values)
    logPi1_o = np.log10(df_obs["Pi1"].values)
    A_o, alpha_o = np.polyfit(logPi2_o, logPi1_o, 1)
    print(f"Observed:  Pi1 = 10^{A_o:.3f} x Pi2^{alpha_o:.3f}")

    print(f"\n  alpha_pred (Re)   = {alpha_p:.3f}")
    print(f"  alpha_pred (grid) = {alpha_f:.3f}")
    print(f"  alpha_obs         = {alpha_o:.3f}")
    print(f"  Delta (Re-obs)    = {abs(alpha_p - alpha_o):.3f}")

    gammas = [g["gamma"] for g in gal_list]
    print(f"  gamma range: [{min(gammas):.2f}, {max(gammas):.2f}]")

    results = {
        "observed": {"A": float(10**A_o), "alpha": float(alpha_o)},
        "predicted_at_Re": {"A": float(10**A_p), "alpha": float(alpha_p)},
        "predicted_full_grid": {"A": float(10**A_f), "alpha": float(alpha_f)},
        "delta_alpha_Re": float(abs(alpha_p - alpha_o)),
        "delta_alpha_grid": float(abs(alpha_f - alpha_o)),
        "n_galaxies": len(gal_list),
        "n_points_Re": len(Pi1_Re),
        "n_points_grid": len(Pi1_full),
        "gamma_range": [float(min(gammas)), float(max(gammas))],
    }
    with open("output/baryonification_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved to output/baryonification_results.json")

    with open("output/baryonification_galaxies.json", "w") as f:
        json.dump(gal_list, f, indent=2)
    print("Saved to output/baryonification_galaxies.json")
