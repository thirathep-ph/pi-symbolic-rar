"""Utility to load pickled PySR model files."""

import pickle
import sys

# Load all models
models = {
    'cosmological_equation': 'output/pysr_models/cosmological_equation.pkl',
    'dm_final': 'output/pysr_models/dm_final.pkl',
    'rar_final': 'output/pysr_models/rar_final.pkl',
    'dm_profile_discovery': 'output/pysr_models/dm_profile_discovery.pkl',
}

for name, path in models.items():
    print("")
    print("=" * 60)
    print("=== " + name + " ===")
    print("=" * 60)
    
    m = pickle.load(open(path, 'rb'))
    
    # Try sympy
    try:
        result = m.sympy()
        print(f"sympy: {result}")
    except Exception as e:
        print(f"sympy: ERROR - {e}")
    
    # Try equations_
    try:
        eqs = m.equations_
        print(f"equations_ type: {type(eqs)}")
        if hasattr(eqs, 'head'):
            for i, row in eqs.head(5).iterrows():
                sym = row.get('sympy_format', row.get('sympy', 'N/A'))
                score = row.get('score', 'N/A')
                print(f"  {i+1}. {sym}  score={score}")
    except Exception as e:
        print(f"equations_: ERROR - {e}")
    
    # Try hall_of_fame_
    try:
        hof = m.__dict__.get('hall_of_fame_', 'N/A')
        if hof != 'N/A':
            print(f"hall_of_fame_: {type(hof)}")
            print(hof)
    except Exception as e:
        print(f"hall_of_fame_: ERROR - {e}")
    
    # Try best_
    try:
        best = m.__dict__.get('best_', 'N/A')
        if best != 'N/A':
            print(f"best_: {best}")
    except Exception as e:
        print(f"best_: ERROR - {e}")
    
    # Try run_id_ and output_directory_
    for attr in ['run_id_', 'output_directory_', 'feature_names_in_', 'n_features_in_']:
        try:
            val = m.__dict__.get(attr, 'MISSING')
            if val != 'MISSING':
                print(f"{attr}: {val}")
        except:
            pass
