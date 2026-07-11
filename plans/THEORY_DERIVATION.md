# Theoretical Derivation: DM-Baryon Universal Relation

> **Last updated:** 2026-06-27
> **Goal:** Derive the universal function from first principles and explain α = -0.30

---

## 1. First Principles

### 1.1 Newtonian Dynamics

For a test particle in circular orbit:

```
V_obs² = V_b² + V_DM²             (1)
g_obs = V_obs² / R                  (2)
g_bar = V_b² / R                    (3)
g_DM = V_DM² / R                    (4)
```

### 1.2 Buckingham Pi Theorem

6 physical variables (V_obs, V_b, V_DM, R, g_bar, a₀), 3 dimensions (m, s, kg)
→ 3 dimensionless groups, but only 2 independent:

```
Π₁ = V_DM / V_b                    (velocity ratio)
Π₂ = g_bar / a₀                    (acceleration ratio)
```

Universal relation must have form: `Π₁ = φ(Π₂)`

---

## 2. Power Law Fit → Physical Interpretation

### 2.1 From Data

```
Π₁ = A × Π₂^α
```

With A = 0.78, α = -0.30

### 2.2 Convert to g_DM

```
V_DM / V_b = A × (g_bar/a₀)^α
V_DM² / V_b² = A² × (g_bar/a₀)^(2α)
g_DM / g_bar = A² × (g_bar/a₀)^(2α)
g_DM = A² × a₀^(-2α) × g_bar^(1 + 2α)
```

### 2.3 Effective DM-Baryon Coupling

Define coupling exponent β such that:

```
g_DM ∝ g_bar^β
```

Then: `β = 1 + 2α = 1 + 2(-0.30) = 0.40`

### 2.4 Comparison with Theories

| Model | α | β = 1+2α | Interpretation |
|----|:---:|:---:|----------------|
| Newton (no DM) | 0 | 1 | DM independent of baryon |
| **SPARC data** | **-0.30** | **0.40** | **Sub-linear coupling** |
| Deep MOND | -0.25 | 0.50 | MOND coupling |
| Strong coupling | -0.50 | 0 | DM ∝ constant |

**Key result:** β = 0.40 means DM responds to baryon gravity but sub-linearly — doubling baryon mass less than doubles DM acceleration.

---

## 3. Physical Model: Sub-Linear DM Response

### 3.1 Assumption

DM density responds to baryon density with power law:

```
ρ_DM ∝ ρ_b^γ
```

where γ is the DM-baryon response index.

### 3.2 From Poisson Equation

For a thin disk with surface density Σ:

```
g_DM(R) = 2πG × Σ_DM(R) × (vertical scale height factor)
g_bar(R) = 2πG × Σ_b(R) × (vertical scale height factor)
```

If `Σ_DM ∝ Σ_b^γ`:

```
g_DM ∝ g_bar^γ
```

Therefore: `β = γ`

### 3.3 Result

```
γ = β = 0.40
```

**Physical interpretation:** DM surface density scales as baryon surface density to the power 0.40 — sub-linear response.

This means:
- In high-density regions (galaxy centers), DM is less concentrated than baryons
- In low-density regions (outskirts), DM is more extended than baryons
- This is consistent with cored DM profiles (Burkert 59%)

---

## 4. Why Does α = -0.30 and Not -0.25?

### 4.1 MOND Prediction

In deep-MOND limit: `g_obs = √(g_bar × a₀)`

```
g_DM = g_obs - g_bar = √(g_bar × a₀) - g_bar
```

For `g_bar << a₀`: `g_DM ≈ √(g_bar × a₀) ∝ g_bar^(1/2)`

→ β_MOND = 0.50 → α_MOND = -0.25

### 4.2 SPARC Data

SPARC galaxies are NOT all in deep-MOND limit — they span the transition regime:

```
Π₂ = g_bar/a₀ ranges from 0.004 to 55
```

- Deep MOND: Π₂ << 1 (α = -0.25)
- Newtonian: Π₂ >> 1 (α = 0)
- **Transition: Π₂ ~ 0.01-1 (α = -0.30)**

### 4.3 Effective Exponent

The measured α = -0.30 is an **effective exponent** averaged over the transition regime:

```
α_eff = ∫ α(Π₂) × w(Π₂) dΠ₂
```

where `w(Π₂)` is the weight of data points at each Π₂.

Since SPARC has more data at intermediate Π₂ (transition regime), α_eff is weighted toward transition values.

### 4.4 Prediction

If we select only deep-MOND galaxies (Π₂ < 0.01):
→ α should approach -0.25

If we select only Newtonian galaxies (Π₂ > 10):
→ α should approach 0

---

## 5. Why Doesn't RAR Exponent Correlate with Global Properties?

### 5.1 Local vs Global

The universal function depends on **local** dynamics:
```
Π₁ = f(Π₂) where Π₂ = g_bar(R) / a₀
```

Per-galaxy RAR exponent depends on the **range of Π₂** sampled by each galaxy:
- Dwarf galaxies: sample low Π₂ → low exponent (MOND-like)
- Massive galaxies: sample high Π₂ → high exponent (Newton-like)

### 5.2 Null Result Explained

Global properties (DM fraction, surface density, B/D ratio) don't determine the **shape** of the local relation — they determine **where** on the universal curve a galaxy sits.

The universal function is the same for all galaxies — each galaxy just samples different parts of it.

---

## 6. Predictions

### 6.1 Testable Predictions

1. **Deep-MOND subsample** (Π₂ < 0.01): α → -0.25
2. **Newtonian subsample** (Π₂ > 10): α → 0
3. **High-z galaxies**: should show same universal function (if DM-baryon coupling is universal)
4. **Ellipticals**: should show same universal function (if coupling is independent of morphology)

### 6.2 Simulation Test

LCDM simulations should reproduce:
- Universal function with α ≈ -0.30
- Sub-linear DM-baryon coupling (γ ≈ 0.4)
- Cored DM profiles in DM-dominated regions

---

## 7. Summary

| Question | Answer |
|----------|--------|
| Why α = -0.30? | SPARC galaxies are in transition regime between Newton and deep-MOND |
| Physical meaning? | DM-baryon coupling is sub-linear: γ = 0.40 |
| Why not correlate with global properties? | Universal function is local; global properties determine position on curve, not shape |
| MOND comparison? | MOND predicts α = -0.25 (deep-MOND); data shows α = -0.30 (transition) |
