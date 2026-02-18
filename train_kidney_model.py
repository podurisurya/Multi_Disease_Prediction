import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

def train_model():
    print("Loading dataset...")
    try:
        dataset = pd.read_csv("Kidney_data.csv")
    except FileNotFoundError:
        print("Error: Kidney_data.csv not found.")
        return

    # Drop unnecessary feature
    if 'id' in dataset.columns:
        dataset = dataset.drop('id', axis=1)

    # Data Cleaning & Encoding (Matching Notebook Logic)
    # Replacing Categorical values with numbers
    
    # 1. rbc
    dataset['rbc'] = dataset['rbc'].replace(to_replace={'normal': 0, 'abnormal': 1})
    
    # 2. pc
    dataset['pc'] = dataset['pc'].replace(to_replace={'normal': 0, 'abnormal': 1})
    
    # 3. pcc
    dataset['pcc'] = dataset['pcc'].replace(to_replace={'notpresent': 0, 'present': 1})
    
    # 4. ba
    dataset['ba'] = dataset['ba'].replace(to_replace={'notpresent': 0, 'present': 1})
    
    # 5. htn
    dataset['htn'] = dataset['htn'].replace(to_replace={'yes': 1, 'no': 0})
    
    # 6. dm
    dataset['dm'] = dataset['dm'].replace(to_replace={'\tyes': 'yes', ' yes': 'yes', '\tno': 'no'})
    dataset['dm'] = dataset['dm'].replace(to_replace={'yes': 1, 'no': 0})
    
    # 7. cad
    dataset['cad'] = dataset['cad'].replace(to_replace={'\tno': 'no'})
    dataset['cad'] = dataset['cad'].replace(to_replace={'yes': 1, 'no': 0})
    
    # 8. appet
    dataset['appet'] = dataset['appet'].replace(to_replace={'good': 1, 'poor': 0, 'no': np.nan})
    
    # 9. pe
    dataset['pe'] = dataset['pe'].replace(to_replace={'yes': 1, 'no': 0})
    
    # 10. ane
    dataset['ane'] = dataset['ane'].replace(to_replace={'yes': 1, 'no': 0})
    
    # 11. classification (Target)
    # Robust cleanup
    dataset['classification'] = dataset['classification'].astype(str).str.strip()
    print("Unique target values after strip:", dataset['classification'].unique())
    
    # Map to 0 and 1
    # notckd -> 0, ckd -> 1
    dataset['classification'] = dataset['classification'].map({'ckd': 1, 'notckd': 0})
    
    print("Target distribution after mapping:\n", dataset['classification'].value_counts())

    # Handling Numerical Columns (Converting object to numeric, coercing errors)
    # The notebook implies strict type conversions aren't handled explicitly before fillna in some sections,
    # but for a robust script, we should ensure types.
    # Columns like pcv, wc, rc are object type in dataset.dtypes output in notebook.
    
    numeric_cols = ['age', 'bp', 'sg', 'al', 'su', 'bgr', 'bu', 'sc', 'sod', 'pot', 'hemo', 'pcv', 'wc', 'rc']
    for col in numeric_cols:
        dataset[col] = pd.to_numeric(dataset[col], errors='coerce')

    # Handling Missing Values (Imputation)
    # The notebook strategy isn't explicitly detailed for every col in the provided view, 
    # but typically mean/mode imputation is safe for this level of accuracy.
    # We'll use ffill/bfill or mean as per common practices if notebook details are sparse, 
    # but let's try to drop NaNs first for clean training if dataset allows, or simple imputation.
    # Given the high accuracy in notebook, they likely dropped or imputed well.
    # Let's use simple mean imputation for numerical and mode for categorical if any left.
    
    dataset.fillna(dataset.mean(), inplace=True) 
    
    # Features and Target
    # Features and Target
    X = dataset.drop('classification', axis=1)
    y = dataset['classification']

    print("Target Distribution:\n", y.value_counts())
    print("Sample Data:\n", X.head())
    print("Data Types:\n", X.dtypes)
    
    # Check for NaNs
    print("NaNs after preprocessing:\n", X.isna().sum().sum())

    print("Training features:", X.columns.tolist())

    # Split Data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=33)

    # Train Model (Decision Tree)
    dtree = DecisionTreeClassifier(max_depth=5) # Limit depth to prevent overfitting
    dtree.fit(X_train, y_train)

    # Evaluate
    y_pred = dtree.predict(X_test)
    print("Model Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))

    # Save Model
    joblib.dump(dtree, 'kidney_disease_model.pkl')
    # Use a dummy scaler or save columns to ensure input order match in app.py
    # Since we didn't scale in this script (Decision Trees don't strictly need it), 
    # we just need to ensure app.py processes inputs same way.
    joblib.dump(X.columns.tolist(), 'kidney_model_columns.pkl')
    
    print("Model saved as kidney_disease_model.pkl")
    print("Column format saved as kidney_model_columns.pkl")

if __name__ == "__main__":
    train_model()
