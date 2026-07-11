"""PySR symbolic regression on combined SPARC + MaNGA cross-survey data."""

import numpy as np
import pandas as pd
from pysr import PySRRegressor
import json, pickle
from pathlib import Path

OUTPUT = Path("output")
CSV = OUTPUT / "cross_survey_pi.csv"
MODEL = OUTPUT / "pysr_cross_survey_model.pkl"
RESULTS = OUTPUT / "cross_survey_pysr_results.json"

df = pd.read_csv(CSV)
print(f"Loaded {len(df)} rows: {df.survey.value_counts().to_dict()}")

log_Pi2 = np.log10(df["Pi2"].values).reshape(-1, 1)
log_Pi1 = np.log10(df["Pi1"].values)

model = PySRRegressor(
    niterations=500,
    binary_operators=["+", "-", "*", "/"],
    unary_operators=["exp", "log", "sqrt", "abs", "neg"],
    complexity_of_operators={"/": 2},
    maxsize=25,
    populations=20,
    model_selection="best",
    parsimony=0.001,
    warm_start=False,
    verbosity=1,
    progress=False,
)

print("Running PySR on log10(Pi1) vs log10(Pi2)...")
model.fit(log_Pi2, log_Pi1)

eqs = model.equations_
print(f"\nFound {len(eqs)} equations on Pareto front")
print(eqs.sort_values("score", ascending=False).head(10)[
    ["score", "complexity", "loss", "equation"]
].to_string())

best_eq = eqs.sort_values("score", ascending=False).iloc[0]
results = {
    "n_data_points": len(df),
    "n_sparc": int((df.survey == "SPARC").sum()),
    "n_manga": int((df.survey == "MaNGA").sum()),
    "best_equation": best_eq["equation"],
    "best_score": float(best_eq["score"]),
    "best_complexity": int(best_eq["complexity"]),
    "best_loss": float(best_eq["loss"]),
    "pareto_front": [
        {
            "complexity": int(r["complexity"]),
            "loss": float(r["loss"]),
            "score": float(r["score"]),
            "equation": r["equation"],
        }
        for _, r in eqs.sort_values("complexity").iterrows()
    ],
}

with open(RESULTS, "w") as f:
    json.dump(results, f, indent=2)

with open(MODEL, "wb") as f:
    pickle.dump(model, f)

print(f"\nResults saved to {RESULTS}")
print(f"Model saved to {MODEL}")

print("\n=== BEST EQUATION ===")
print(f"  log10(Pi1) = {best_eq['equation']}")
print(f"  Score: {best_eq['score']:.4f}")
print(f"  Complexity: {best_eq['complexity']}")
print(f"  Loss: {best_eq['loss']:.6f}")
