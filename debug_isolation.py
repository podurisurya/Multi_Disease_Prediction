import joblib
import pandas as pd
import numpy as np

# Load model
model = joblib.load('kidney_disease_model.pkl')
model_columns = joblib.load('kidney_model_columns.pkl')

# Known Working Sick Case (Step 587)
# rbc: 1, hemo: 9.0, sc: 3.5, al: 4, su: 4, bp: 90
# Others: Means
# means = {'age': 51.48, 'bp': 76.47, 'sg': 1.017, 'al': 1.017, 'su': 0.45, 
#           'bgr': 148.03, 'bu': 57.42, 'sc': 3.07, 'sod': 137.52, 'pot': 4.62, 
#           'hemo': 12.52, 'pcv': 38.88, 'wc': 8406, 'rc': 4.70}

working_sick = {
    'age': 51.48, 'bp': 90.0, 'sg': 1.017, 'al': 4.0, 'su': 4.0, 
    'bgr': 148.03, 'bu': 57.42, 'sc': 3.5, 'sod': 137.52, 'pot': 4.62, 
    'hemo': 9.0, 'pcv': 38.88, 'wc': 8406.0, 'rc': 4.70,
    'rbc': 1, 'pc': 1, 'pcc': 1, 'ba': 0, 'htn': 1, 'dm': 1, 'cad': 0, 
    'appet': 0, 'pe': 1, 'ane': 1
}

# User Outliers
outliers = {
    'bgr': 900.0,
    'bu': 900.0,
    'sc': 1000.0,
    'sod': 200.0,
    'pot': 300.0,
    'hemo': 2.0,
    'pcv': 1400.0,
    'wc': 120.0,
    'rc': 200.0,
    'bp': 180.0
}

def predict(data, label):
    df = pd.DataFrame([data])
    df = df[model_columns]
    prob = model.predict_proba(df)[0]
    print(f"{label}: {prob}")

print("--- Baseline ---")
predict(working_sick, "Working Sick")

print("\n--- Testing Single Outliers ---")
for feat, val in outliers.items():
    test_case = working_sick.copy()
    test_case[feat] = val
    predict(test_case, f"Sick + {feat}={val}")

print("\n--- Testing Combo (User Case) ---")
user_case = working_sick.copy()
user_case.update(outliers)
predict(user_case, "Full User Case")
