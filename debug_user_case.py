import joblib
import pandas as pd
import numpy as np

# Load model
model = joblib.load('kidney_disease_model.pkl')
model_columns = joblib.load('kidney_model_columns.pkl')

print("Model Classes:", model.classes_)

# User values from screenshot
# Age: 49, BP: 180, SG: 1.015, Alb: 5, Su: 5, RBC: Abnormal, PC: Abnormal, PCC: Present, Ba: Present
# BGR: 900, BU: 900, SC: 1000, Sod: 200, Pot: 300, Hemo: 2
# PCV: 1400, WC: 120, RC: 200
# HTN: Yes, DM: Yes, CAD: Yes, Appet: Poor, PE: Yes, Ane: Yes

input_data = {
    'age': 49.0,
    'bp': 180.0,
    'sg': 1.015,
    'al': 5.0,
    'su': 5.0,
    'rbc': 1, # Abnormal
    'pc': 1, # Abnormal
    'pcc': 1, # Present
    'ba': 1, # Present
    'bgr': 900.0,
    'bu': 900.0,
    'sc': 1000.0,
    'sod': 200.0,
    'pot': 300.0,
    'hemo': 2.0,
    'pcv': 1400.0,
    'wc': 120.0,
    'rc': 200.0,
    'htn': 1, # Yes
    'dm': 1, # Yes
    'cad': 1, # Yes
    'appet': 0, # Poor (Check mapping! In training: good:1, poor:0)
    'pe': 1, # Yes
    'ane': 1 # Yes
}

df = pd.DataFrame([input_data])
# Ensure columns match
df = df[model_columns]

print("Input Data:\n", df.T)

# Predict
pred = model.predict(df)[0]
proba = model.predict_proba(df)[0]

print(f"Prediction: {pred}")
print(f"Probabilities: {proba}")
print(f"Classes: {model.classes_}")

# Hypothesis test: Clip RC and PCV to realistic max values
print("\n--- Testing with Clipped RC and PCV ---")
input_data_clipped = input_data.copy()
input_data_clipped['rc'] = 6.0 # Normal high
input_data_clipped['pcv'] = 50.0 # Normal high

df_clipped = pd.DataFrame([input_data_clipped])
df_clipped = df_clipped[model_columns]

pred_clipped = model.predict(df_clipped)[0]
proba_clipped = model.predict_proba(df_clipped)[0]

print(f"Prediction (Clipped): {pred_clipped}")
print(f"Probabilities (Clipped): {proba_clipped}")
