import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

# Load the dataset
# Using the file path identified in the user's workspace
csv_path = "heart-disease-cleveland.csv"

try:
    df = pd.read_csv(csv_path)
    # Clean column names by removing spaces
    df.columns = df.columns.str.strip()
    print("Dataset loaded successfully.")
except FileNotFoundError:
    print(f"Error: Dataset not found at {csv_path}. Please ensure the file is in the same directory.")
    exit()

# Preprocessing
# Replace '?' with NaN
df.replace("?", np.nan, inplace=True)

# Convert object columns to numeric (if any were affected by '?')
# Based on notebook analysis, all columns should be numeric ideally
for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Fill missing values with median
df.fillna(df.median(), inplace=True)

# Define features (X) and target (y)
# 'diagnosis' is the target. Values > 0 indicate heart disease.
# We will convert it to a binary classification: 0 (No Disease) vs 1 (Disease)
X = df.drop('diagnosis', axis=1)
y = df['diagnosis'].apply(lambda x: 1 if x > 0 else 0)

print(f"Features: {X.columns.tolist()}")
print(f"Target distribution:\n{y.value_counts()}")

# Train-test split (optional for final model training on full data, but good practice to validate)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train the Random Forest model
# Using parameters similar to notebook or defaults for robustness
model_rf = RandomForestClassifier(n_estimators=100, random_state=42)
model_rf.fit(X_train, y_train)

# Calculate accuracy on test set
accuracy = model_rf.score(X_test, y_test)
print(f"Model Accuracy on Test Set: {accuracy:.4f}")

# Train on full dataset for the production model
model_final = RandomForestClassifier(n_estimators=100, random_state=42)
model_final.fit(X, y)
print("Final model training complete.")

# Save the model
model_filename = "heart_disease_model.pkl"
joblib.dump(model_final, model_filename)
print(f"Model saved to {model_filename}")

# We don't have a scaler in this simple pipeline, but if we did, we'd save it too.
# The notebook used normalization/scaling in some parts, but tree-based models like Random Forest
# don't strictly require feature scaling. For simplicity and robustness, we proceed without specific scaling 
# unless the notebook heavily relied on it for the specifically chosen model.
# Re-checking notebook... Notebook used StandardScaler for some models but Random Forest handles raw data well.
# We will assume raw input for now to simplify integration, as seen in the notebook's Random Forest usage.
