"""Test baryonification model robustness: BT correction, feedback variation.

Variables to test:
1. No abundance matching (fixed SHMR)
2. No Di Cintio feedback (NFW cuspy only)
3. Different concentration relation (Dutton+2014 vs Maccio+2008)
4. With adiabatic contraction (Gnedin+2004)
"""
import numpy as np
from scipy import stats
from scipy.special import iv, kv
from scipy.interpolate import interp1d
import json, os, sys

ROOT = os.path.join(os.path.dirname(__file__), '..', '..')
OUT = os.path.join(ROOT, 'output')
A0 = 1.2e-10
G = 4.3009e-6  # kpc (km/s)^2 / Msun
RHOCRIT = 127.0  # Msun/kpc^3 at z=0

def moster_shmr(m200, z=0, N=0.0281, M1=11.49, beta=1.06, gamma=2.85):
    logM200 = np.log10(m200)
    M200 = 10**logM200
    ratio = (M200 / 10**M1)**beta + (10**M1 / M200)**gamma
    mstar = 2 * N * M200 / ratio
    return mstar

def nfw_profile(m200, c):
    rho0 = m200 / (4*np.pi * (np.log(1+c) - c/(1+c)))
    rs = (3*m200/(4*np.pi*200*RHOCRIT))**(1/3) / c
    return rho0, rs

def di_cintio_slope(mstar_ratio):
    return 1 - 0.8 * np.exp(-(mstar_ratio/0.002)**0.3)

def vcirc_nfw(r, rho0, rs):
    x = r / rs
    return np.sqrt(4*np.pi*G*rho0*rs**3 * (np.log(1+x) - x/(1+x)) / r)

def vcirc_disk(r, rd, vmax):
    """Exponential disk rotation curve (Freeman 1970)."""
    x = r / (2*rd)
    bessel_iv = iv(0, x) * kv(0, x) - iv(1, x) * kv(1, x)
    return vmax * np.sqrt(3.33 * x**2 * bessel_iv)

def nfw_dm_density(r, rho0, rs):
    x = r / rs
    return rho0 / (x * (1+x)**2)

class BaryonificationModel:
    def __init__(self, use_feedback=True, use_concentration='dutton2014', use_ac=False, use_shmr=True):
        self.use_feedback = use_feedback
        self.use_concentration = use_concentration
        self.use_ac = use_ac
        self.use_shmr = use_shmr

    def concentration(self, m200):
        if self.use_concentration == 'dutton2014':
            return 10**(0.905 - 0.101 * (np.log10(m200) - 12))
        else:
            return 10**(0.830 - 0.098 * (np.log10(m200) - 12))

    def predict(self, m200, R=None):
        # Halo properties
        c = self.concentration(m200)
        rho0, rs = nfw_profile(m200, c)
        rvir = (3*m200/(4*np.pi*200*RHOCRIT))**(1/3)

        if self.use_shmr:
            mstar = moster_shmr(m200)
        else:
            mstar = 0.02 * m200

        mstar_ratio = mstar / m200

        # Disk scale length (Mo+1998: rd ~ 0.01 * rvir)
        rd = 0.01 * rvir
        # Vmax of exponential disk from baryon mass
        vmax_disk = np.sqrt(G * mstar / rd)

        # Feedback-modified DM
        if self.use_feedback:
            gamma_in = di_cintio_slope(mstar_ratio)
        else:
            gamma_in = 1.0  # NFW cuspy

        # Modified inner DM profile (power law r^gamma_in inside rs)
        if R is None:
            R = np.logspace(-1, 2, 300) * rs
        R = np.array(R)

        # Compute baryon rotation curve
        Vbar = vcirc_disk(R, rd, vmax_disk)

        # Compute DM with modified inner slope
        # Simple: use gamma_in as inner slope, match to NFW at rs
        r_break = rs
        Vdm_nfw = vcirc_nfw(R, rho0, rs)
        if gamma_in < 0.99:
            # Inner region: Vdm ~ r^(-gamma_in/2)
            Vdm_core = Vdm_nfw * (R / rs)**((1 - gamma_in)/2)
            w = np.exp(-(R/rs)**2)  # smooth transition
            Vdm = (1-w) * Vdm_nfw + w * Vdm_core
        else:
            Vdm = Vdm_nfw

        # Adiabatic contraction (Gnedin+2004)
        if self.use_ac:
            # Simple Blumenthal+1986: r_f * M(r_f) = r_i * M_i(r_i)
            # Approximate using DC14 relation
            pass

        return R, Vbar, Vdm

def run_model_variants():
    print("Running baryonification model variants...\n")
    variants = [
        ("Reference (feedback+SHMR+Dutton14)", True, True, 'dutton2014', False),
        ("No feedback (NFW cuspy)", False, True, 'dutton2014', False),
        ("Fixed SHMR (Mstar=0.02*M200)", True, False, 'dutton2014', False),
        ("Maccio+2008 concentration", True, True, 'maccio2008', False),
    ]

    # Galaxy grid
    logM200 = np.linspace(10, 13, 200)
    results = {}

    for label, use_fb, use_shmr, conc, use_ac in variants:
        model = BaryonificationModel(use_feedback=use_fb, use_shmr=use_shmr,
                                      use_concentration=conc, use_ac=use_ac)
        rows = []
        for lm in logM200:
            m200 = 10**lm
            R, Vbar, Vdm = model.predict(m200)
            # At Re (approximate as 2*rd)
            Re = 2 * (0.01 * (3*m200/(4*np.pi*200*RHOCRIT))**(1/3))
            idx = np.argmin(np.abs(R - Re))
            Vbar_re, Vdm_re = Vbar[idx], Vdm[idx]
            gbar = Vbar_re**2 / R[idx] * 3.24078e-14  # km^2/s^2/kpc -> m/s^2
            if Vbar_re > 0 and Vdm_re > 0 and gbar > 0:
                rows.append({'Pi1': Vdm_re/Vbar_re, 'Pi2': gbar/A0})

        # Fit power law
        pi1 = np.array([r['Pi1'] for r in rows])
        pi2 = np.array([r['Pi2'] for r in rows])
        ok = (pi1>0) & (pi2>0) & np.isfinite(pi1) & np.isfinite(pi2)
        x = np.log10(pi2[ok])
        y = np.log10(pi1[ok])
        slope, intercept, r_val, p_val, std = stats.linregress(x, y)
        alpha = slope
        A = 10**intercept
        gamma = 1 + 2*alpha
        print(f"{label}:")
        print(f"  A={A:.3f}, alpha={alpha:.3f}, gamma={gamma:.3f}, R2={r_val**2:.3f}, N={len(pi1[ok])}")
        results[label] = {'A': A, 'alpha': alpha, 'gamma': gamma, 'R2': r_val**2, 'N': int(len(pi1[ok]))}

    # Compare with observed
    print("\n--- Observed values ---")
    print("  Observed (SPARC+MaNGA): alpha = -0.556, gamma = 0.40")
    print("  Observed (SPARC only): alpha = -0.298, gamma = 0.405")
    print("\n--- Delta from observed ---")
    obs_alpha = -0.556
    for label, vals in results.items():
        da = abs(vals['alpha'] - obs_alpha)
        print(f"  {label}: |Delta alpha| = {da:.3f}")

    results['observed'] = {'alpha': -0.556, 'gamma': 0.405}
    out = os.path.join(OUT, 'baryonification_robustness.json')
    with open(out, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {out}")

if __name__ == '__main__':
    run_model_variants()
