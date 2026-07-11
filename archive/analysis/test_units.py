"""Test if PySR 1.5.10 supports X_units and y_units"""
import numpy as np
import pandas as pd
from pysr import PySRRegressor

# Simple test: F = m * a
np.random.seed(42)
X = pd.DataFrame({
    "mass": np.random.uniform(1, 10, 100),
    "acceleration": np.random.uniform(0.1, 5, 100)
})
y = X["mass"] * X["acceleration"] + np.random.normal(0, 0.01, 100)

# Try with units
try:
    model = PySRRegressor(
        niterations=40,
        binary_operators=["+", "-", "*", "/"],
        unary_operators=["sin", "cos"],
        dimensional_constraint_penalty=10**5
    )
    model.fit(X, y, X_units=["kg", "m / s^2"], y_units="kg * m / s^2")
    print("SUCCESS: X_units and y_units work!")
    print(model)
except TypeError as e:
    print(f"TypeError: {e}")
    print("X_units/y_units NOT supported in this version")
except Exception as e:
    print(f"Other error: {type(e).__name__}: {e}")

# Try without units (baseline)
print("\n--- Without units (baseline) ---")
model2 = PySRRegressor(
    niterations=40,
    binary_operators=["+", "-", "*", "/"],
    unary_operators=["sin", "cos"],
)
model2.fit(X, y)
print(model2)
