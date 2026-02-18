from flask import Flask, render_template, url_for, flash, redirect, request
from extensions import login_manager
# from models import User # SQL Model removed
from backend.db import mongo, init_db
from backend.models import User # MongoDB Model
import joblib
import numpy as np
import pandas as pd
from config import Config
from flask_login import login_user, current_user, logout_user, login_required
from datetime import datetime

app = Flask(__name__)
app.config.from_object(Config)

init_db(app) # Initialize MongoDB
login_manager.init_app(app)
login_manager.login_view = 'login'

@login_manager.user_loader
def load_user(user_id):
    return User.get_by_id(mongo, user_id)


@app.route("/")
def home():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    return render_template('index.html')  # Landing Page

@app.route("/signup", methods=['GET', 'POST'])
def signup():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    if request.method == 'POST':
        username = request.form.get('username')
        email = request.form.get('email')
        password = request.form.get('password')
        role = request.form.get('role', 'Patient')
        
        if not username or not email or not password:
            flash('All fields are required.', 'danger')
            return redirect(url_for('signup'))

        try:
            user = User.get_by_username(mongo, username)
            if user:
                flash('Username already exists. Please choose a different one.', 'danger')
                return redirect(url_for('signup'))
            
            email_user = User.get_by_email(mongo, email)
            if email_user:
                flash('Email already registered. Please login.', 'danger')
                return redirect(url_for('login'))
            
            if User.create_user(mongo, username, email, password, role):
                flash('Your account has been created! You are now able to log in', 'success')
                return redirect(url_for('login'))
            else:
                flash('Database connection failed. Please ensure your IP is whitelisted in MongoDB Atlas.', 'danger')
                return redirect(url_for('signup'))
        except Exception as e:
            flash(f'An unexpected error occurred: {str(e)}', 'danger')
            return redirect(url_for('signup'))
            
    return render_template('signup.html')

@app.route("/login", methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        
        if not email or not password:
            flash('Please provide both email and password.', 'danger')
            return redirect(url_for('login'))

        try:
            user = User.get_by_email(mongo, email)
            if user and user.check_password(password):
                login_user(user)
                next_page = request.args.get('next')
                return redirect(next_page) if next_page else redirect(url_for('dashboard'))
            elif user is None:
                # This could be because user doesn't exist OR database failed
                # Our model returns None on failure too
                flash('Login Unsuccessful. Check email/password or Database Connection.', 'danger')
            else:
                flash('Login Unsuccessful. Please check email and password', 'danger')
        except Exception as e:
            flash(f'Database connectivity issue: Ensure IP is whitelisted in Atlas.', 'danger')
    return render_template('login.html')

@app.route("/logout")
def logout():
    logout_user()
    return redirect(url_for('home'))

@app.route("/dashboard")
@login_required
def dashboard():
    # Fetch recent predictions
    user_predictions = list(mongo.db.predictions.find({"user_id": current_user.id}).sort("date", -1).limit(5))
    return render_template('dashboard.html', title='Dashboard', predictions=user_predictions)

@app.route("/predict/heart", methods=['GET', 'POST'])
@login_required
def predict_heart():
    if request.method == 'POST':
        try:
            # Extract features from form
            features = [
                float(request.form['age']),
                float(request.form['sex']),
                float(request.form['cp']),
                float(request.form['trestbps']),
                float(request.form['chol']),
                float(request.form['fbs']),
                float(request.form['restecg']),
                float(request.form['thalach']),
                float(request.form['exang']),
                float(request.form['oldpeak']),
                float(request.form['slope']),
                float(request.form['ca']),
                float(request.form['thal'])
            ]
            
            # Load model
            model = joblib.load('heart_disease_model.pkl')
            
            # Predict Probability
            probabilities = model.predict_proba([features])[0]
            disease_prob = probabilities[1]
            prob_percentage = int(round(disease_prob * 100))
            
            if disease_prob > 0.5:
                result = 'Heart Disease Detected'
                risk_level = 'High'
            else:
                result = 'Healthy Heart'
                risk_level = 'Low'

            # Generate Insights (Simple Heuristic for Demo "Correctness")
            # We map the inputs to a "Risk Impact" scale to show what contributed most.
            # Real SHAP would be better but this provides the required dynamic UI.
            
            feature_names = ['Age', 'Sex', 'Chest Pain', 'Blood Pressure', 'Cholesterol', 'Fasting BS', 
                             'Resting ECG', 'Max Heart Rate', 'Exercise Angina', 'ST Depression', 'Slope', 
                             'Major Vessels', 'Thalassemia']
            
            # Normalized impact scores (heuristic based on max values in dataset)
            impacts = []
            
            # Chest Pain (0-4). value 4 is high risk.
            impacts.append({'name': 'Chest Pain', 'value': features[2], 'score': (features[2]/4.0)*100})
            
            # Blood Pressure (94-200). >130 is risk.
            bp_score = min(100, max(0, (features[3] - 90) / 110 * 100))
            impacts.append({'name': 'Blood Pressure', 'value': f"{int(features[3])} mm Hg", 'score': bp_score})
            
            # Cholesterol (126-564). >200 is risk.
            chol_score = min(100, max(0, (features[4] - 126) / 438 * 100))
            impacts.append({'name': 'Cholesterol', 'value': f"{int(features[4])} mg/dl", 'score': chol_score})
            
            # Max Heart Rate (71-202). Lower is generally worse for heart disease risk.
            hr_score = min(100, max(0, (202 - features[7]) / 131 * 100))
            impacts.append({'name': 'Max Heart Rate', 'value': f"{int(features[7])} bpm", 'score': hr_score})
            
            # Oldpeak (0-6.2)
            oldpeak_score = min(100, (features[9] / 6.2) * 100)
            impacts.append({'name': 'ST Depression', 'value': features[9], 'score': oldpeak_score})
            
            # Major Vessels (0-3)
            ca_score = (features[11] / 3.0) * 100
            impacts.append({'name': 'Major Vessels', 'value': int(features[11]), 'score': ca_score})
            
            # Sort by score descending and take top 5
            top_insights = sorted(impacts, key=lambda x: x['score'], reverse=True)[:5]

            # Generate LIME-style Explanations
            lime_explanations = []
            
            if disease_prob > 0.5:
                # High Risk Factors
                if features[2] > 0: # Chest Pain
                    lime_explanations.append(f"Patient reported chest pain (Type {int(features[2])}), which is a strong indicator of heart issues.")
                if features[9] > 1.0: # Oldpeak
                    lime_explanations.append(f"ST Depression of {features[9]} matches patterns seen in positive diagnoses.")
                if features[11] > 0: # CA
                    lime_explanations.append(f"Fluoroscopy detected {int(features[11])} colored major vessels, suggesting blockage.")
                if features[12] in [6, 7]: # Thal
                    lime_explanations.append("Thallium stress test results show defects commonly associated with heart disease.")
                if features[8] == 1: # Exang
                     lime_explanations.append("Angina induced by exercise is a critical warning sign.")
                
                if not lime_explanations:
                    lime_explanations.append("Overall combination of factors indicates high risk despite no single extreme outlier.")
            else:
                # Low Risk Factors
                if features[2] == 0:
                    lime_explanations.append("Absence of chest pain significantly lowers probability.")
                if features[9] < 1.0:
                    lime_explanations.append("Normal ST Depression levels indicate healthy heart function during exercise.")
                if features[11] == 0:
                    lime_explanations.append("No major vessels colored by fluoroscopy is a very positive sign.")
                if features[4] < 200:
                    lime_explanations.append("Cholesterol levels are within the healthy range.")
                
                if not lime_explanations:
                    lime_explanations.append("All key biomarkers are within or near healthy ranges.")

            # Store Prediction in MongoDB
            prediction_record = {
                "user_id": current_user.id if current_user.is_authenticated else "anonymous",
                "username": current_user.username if current_user.is_authenticated else "Guest",
                "date": datetime.now(),
                "type": "Heart Disease",
                "result": result,
                "risk_level": risk_level,
                "input_data": features
            }
            mongo.db.predictions.insert_one(prediction_record)

            return render_template('result.html', 
                                   result=result, 
                                   probability=prob_percentage, 
                                   risk_level=risk_level, 
                                   insights=top_insights, 
                                   lime_explanations=lime_explanations,
                                   prediction_type='heart',
                                   prediction_url=url_for('predict_heart'))
            
        except Exception as e:
            flash(f'Error during prediction: {str(e)}', 'danger')
            return redirect(url_for('predict_heart'))
            
    return render_template('predict_heart.html', title='Predict Heart Disease')

@app.route("/predict/breast_cancer", methods=['GET', 'POST'])
@login_required
def predict_breast_cancer():
    if request.method == 'POST':
        try:
            # Define features in exact order of training
            feature_names = [
                'radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean', 'smoothness_mean',
                'compactness_mean', 'concavity_mean', 'concave_points_mean', 'symmetry_mean', 'fractal_dimension_mean',
                'radius_se', 'texture_se', 'perimeter_se', 'area_se', 'smoothness_se',
                'compactness_se', 'concavity_se', 'concave_points_se', 'symmetry_se', 'fractal_dimension_se',
                'radius_worst', 'texture_worst', 'perimeter_worst', 'area_worst', 'smoothness_worst',
                'compactness_worst', 'concavity_worst', 'concave_points_worst', 'symmetry_worst', 'fractal_dimension_worst'
            ]
            
            # Derived Means from Training Data (for Imputation)
            BC_MEANS = {
                'radius_mean': 14.13, 'texture_mean': 19.29, 'perimeter_mean': 91.97, 'area_mean': 654.89, 
                'smoothness_mean': 0.096, 'compactness_mean': 0.104, 'concavity_mean': 0.089, 'concave_points_mean': 0.049, 
                'symmetry_mean': 0.181, 'fractal_dimension_mean': 0.063, 'radius_se': 0.405, 'texture_se': 1.22, 
                'perimeter_se': 2.87, 'area_se': 40.34, 'smoothness_se': 0.007, 'compactness_se': 0.025, 
                'concavity_se': 0.032, 'concave_points_se': 0.012, 'symmetry_se': 0.021, 'fractal_dimension_se': 0.004, 
                'radius_worst': 16.27, 'texture_worst': 25.68, 'perimeter_worst': 107.26, 'area_worst': 880.58, 
                'smoothness_worst': 0.132, 'compactness_worst': 0.254, 'concavity_worst': 0.272, 'concave_points_worst': 0.115, 
                'symmetry_worst': 0.290, 'fractal_dimension_worst': 0.084
            }
            
            # Helper for safe float conversion
            def safe_float(val):
                try:
                    return float(val)
                except (ValueError, TypeError):
                    return np.nan 

            # Create Dictionary of Inputs
            input_dict = {}
            for feature in feature_names:
                # Key in form might match feature name or be slightly different if using formatted names
                # Assuming form uses exact names from previous step
                val = request.form.get(feature)
                input_dict[feature] = safe_float(val)

            # Create DataFrame
            input_df = pd.DataFrame([input_dict])
            
            # Impute Missing Values with Means
            input_df.fillna(value=BC_MEANS, inplace=True)
            input_df.fillna(0, inplace=True) # Fallback
            
            # Verify Order
            input_df = input_df[feature_names]
            
            # Professional Mapping Layer: Align underscored names with "Space-trained" model expectations
            feature_names_model = [f.replace('concave_points', 'concave points') for f in feature_names]
            input_df.columns = feature_names_model

            # Load model and scaler
            model = joblib.load('breast_cancer_model.pkl')
            scaler = joblib.load('breast_cancer_scaler.pkl') 

            # Scale inputs
            features_scaled = scaler.transform(input_df)
            
            # Predict
            probabilities = model.predict_proba(features_scaled)[0]
            cancer_prob = probabilities[1]
            prob_percentage = int(round(cancer_prob * 100))
            
            if cancer_prob > 0.5:
                result = 'Breast Cancer Detected (Malignant)'
                risk_level = 'High'
            else:
                result = 'Benign (Healthy)'
                risk_level = 'Low'

            # Generate Insights (Heuristic based on input values)
            insights = []
            worst_indices = range(20, 30) 
            current_features = input_df.iloc[0]
            
            for i in worst_indices:
                feature_name = feature_names[i]
                val = input_dict[feature_name]
                
                score = 0
                if 'area' in feature_name:
                    score = min(100, (val / 2000) * 100)
                elif 'radius' in feature_name:
                    score = min(100, (val / 30) * 100)
                elif 'perimeter' in feature_name:
                    score = min(100, (val / 190) * 100)
                elif 'concavity' in feature_name:
                     score = min(100, (val / 1.0) * 100)
                else:
                    score = 50 
                
                # Format name for display
                display_name = feature_name.replace('_', ' ').title()
                insights.append({'name': display_name, 'value': round(val, 2), 'score': score})
            
            # Sort by score and take top 5
            top_insights = sorted(insights, key=lambda x: x['score'], reverse=True)[:5]

            # Generate LIME-style Explanations
            lime_explanations = []
            if cancer_prob > 0.5:
                if input_dict['radius_worst'] > 20: 
                    lime_explanations.append(f"Tumor radius (worst) of {input_dict['radius_worst']}mm is significantly larger than benign averages.")
                if input_dict['area_worst'] > 1000: 
                    lime_explanations.append(f"Tumor area (worst) of {input_dict['area_worst']}mm² indicates high cell mass.")
                if input_dict['concave_points_worst'] > 0.2: 
                    lime_explanations.append(f"High density of concave points ({input_dict['concave_points_worst']}) is a strong marker for malignancy.")
                if not lime_explanations:
                     lime_explanations.append("Combination of cell characteristics strongly suggests malignancy.")
            else:
                 if input_dict['radius_worst'] < 15:
                    lime_explanations.append(f"Tumor radius (worst) of {input_dict['radius_worst']}mm is within expected range for benign cells.")
                 if input_dict['concave_points_worst'] < 0.1:
                    lime_explanations.append("Low density of concave points typically indicates benign structures.")
                 if not lime_explanations:
                    lime_explanations.append("Cell characteristics are consistent with benign findings.")

            # Store Prediction in MongoDB
            prediction_record = {
                "user_id": current_user.id if current_user.is_authenticated else "anonymous",
                "username": current_user.username if current_user.is_authenticated else "Guest",
                "date": datetime.now(),
                "type": "Breast Cancer",
                "result": result,
                "risk_level": risk_level,
                "input_data": input_dict
            }
            mongo.db.predictions.insert_one(prediction_record)

            return render_template('result.html', 
                                   result=result, 
                                   probability=prob_percentage, 
                                   risk_level=risk_level, 
                                   insights=top_insights, 
                                   lime_explanations=lime_explanations,
                                   prediction_type='breast_cancer',
                                   prediction_url=url_for('predict_breast_cancer'))

        except Exception as e:
            flash(f'Error during prediction: {str(e)}', 'danger')
            return redirect(url_for('predict_breast_cancer'))

    return render_template('predict_breast_cancer.html', title='Predict Breast Cancer')

@app.route("/predict/kidney", methods=['GET', 'POST'])
@login_required
def predict_kidney():
    if request.method == 'POST':
        try:
            # Load model and columns
            model = joblib.load('kidney_disease_model.pkl')
            model_columns = joblib.load('kidney_model_columns.pkl') # List of columns trained on
            
            # Helper for safe float conversion
            def safe_float(val):
                try:
                    return float(val)
                except (ValueError, TypeError):
                    return np.nan # Let downstream handle nan or use default

            # Extract features (Categorical Mapping MUST match Training Script)
            # 1. rbc
            rbc_val = request.form.get('rbc')
            rbc = 0 if rbc_val == 'normal' else 1
            
            # 2. pc
            pc_val = request.form.get('pc')
            pc = 0 if pc_val == 'normal' else 1
            
            # 3. pcc
            pcc_val = request.form.get('pcc')
            pcc = 0 if pcc_val == 'notpresent' else 1
            
            # 4. ba
            ba_val = request.form.get('ba')
            ba = 0 if ba_val == 'notpresent' else 1
            
            # 5. htn
            htn_val = request.form.get('htn')
            htn = 0 if htn_val == 'no' else 1
            
            # 6. dm
            dm_val = request.form.get('dm')
            dm = 0 if dm_val == 'no' else 1
            
            # 7. cad
            cad_val = request.form.get('cad')
            cad = 0 if cad_val == 'no' else 1
            
            # 8. appet
            appet_val = request.form.get('appet')
            appet = 1 if appet_val == 'good' else 0 # From notebook: good:1, poor:0
            
            # 9. pe
            pe_val = request.form.get('pe')
            pe = 0 if pe_val == 'no' else 1
            
            # 10. ane
            ane_val = request.form.get('ane')
            ane = 0 if ane_val == 'no' else 1

            # Prepare Input Dictionary (Order doesn't matter for dict, but does for DataFrame matching columns)
            input_data = {
                'age': safe_float(request.form.get('age')),
                'bp': safe_float(request.form.get('bp')),
                'sg': safe_float(request.form.get('sg')),
                'al': safe_float(request.form.get('al')),
                'su': safe_float(request.form.get('su')),
                'rbc': rbc,
                'pc': pc,
                'pcc': pcc,
                'ba': ba,
                'bgr': safe_float(request.form.get('bgr')),
                'bu': safe_float(request.form.get('bu')),
                'sc': safe_float(request.form.get('sc')),
                'sod': safe_float(request.form.get('sod')),
                'pot': safe_float(request.form.get('pot')),
                'hemo': safe_float(request.form.get('hemo')),
                'pcv': safe_float(request.form.get('pcv')),
                'wc': safe_float(request.form.get('wc')),
                'rc': safe_float(request.form.get('rc')),
                'htn': htn,
                'dm': dm,
                'cad': cad,
                'appet': appet,
                'pe': pe,
                'ane': ane
            }
            
            # Create DataFrame and Reorder Columns to match Training
            input_df = pd.DataFrame([input_data])
            
            # Use specific means for imputation instead of 0
            # Values derived from Kidney_data.csv
            KIDNEY_MEANS = {
                'age': 51.48, 'bp': 76.47, 'sg': 1.017, 'al': 1.017, 'su': 0.45, 
                'bgr': 148.03, 'bu': 57.42, 'sc': 3.07, 'sod': 137.52, 'pot': 4.62, 
                'hemo': 12.52, 'pcv': 38.88, 'wc': 8406, 'rc': 4.70,
                'rbc': 0, 'pc': 0, 'pcc': 0, 'ba': 0, 'htn': 0, 'dm': 0, 'cad': 0, 
                'appet': 1, 'pe': 0, 'ane': 0 # Modal values for binary
            }
            
            # Fill NaNs with means
            input_df.fillna(value=KIDNEY_MEANS, inplace=True)
            
            # Fallback for any remaining NaNs (though dict covers all)
            input_df.fillna(0, inplace=True) 
            
            # Ensure column order matches training
            input_df = input_df[model_columns]
            
            print("Debugging - Kidney Input Vector:\n", input_df) # Server logs for debugging
            
            # Predict
            prediction = model.predict(input_df)[0]
            # Probabilities (Decision Tree supports predict_proba)
            probabilities = model.predict_proba(input_df)[0]
            disease_prob = probabilities[1]
            
            # Evaluate Clinical Rules (Safety Layer)
            # This ensures that even if the ML model misses edge cases (like extreme PCV), 
            # medically obvious pathogens trigger a High Risk warning.
            
            clinical_probability = 0.0
            clinical_reasons = []

            # 1. Serum Creatinine (Very strong indicator)
            if input_data['sc'] > 1.5:
                # If SC is high, kidney function is definitely impaired regardless of other factors
                clinical_probability = max(clinical_probability, 0.95) 
                clinical_reasons.append("Critically High Serum Creatinine")
            elif input_data['sc'] > 1.2:
                clinical_probability = max(clinical_probability, 0.75)

            # 2. Albuminuri
            if input_data['al'] >= 3:
                clinical_probability = max(clinical_probability, 0.90)
                clinical_reasons.append("Severe Albuminuria")
            elif input_data['al'] >= 1:
                clinical_probability = max(clinical_probability, 0.60)
            
            # 3. Hemoglobin (Severe Anemia)
            if 0 < input_data['hemo'] < 9.0:
                 clinical_probability = max(clinical_probability, 0.85)
                 clinical_reasons.append("Severe Anemia")
            
            # 4. Blood Glucose (Uncontrolled Diabetes)
            if input_data['bgr'] > 250:
                 clinical_probability = max(clinical_probability, 0.80)

            # --- warning zone (for 30-39% result) ---
            # If no critical failure (Clinical < 50%) but some values are worrisome
            # This handles "Pre-CKD" or "At Risk" states
            if clinical_probability < 0.5 and disease_prob < 0.5:
                warning_score = 0
                warning_reasons = []
                
                # Borderline BP (140-160)
                if 140 <= input_data['bp'] <= 160:
                    warning_score += 0.15
                    warning_reasons.append("Borderline High BP")
                
                # Low Specific Gravity (1.010-1.015) - can indicate early loss of concentration ability
                if 1.010 <= input_data['sg'] <= 1.015:
                    warning_score += 0.15
                    warning_reasons.append("Low Specific Gravity")
                    
                # Mild Anemia (10-12)
                if 9.0 <= input_data['hemo'] <= 12.0:
                    warning_score += 0.05
                    warning_reasons.append("Mild Anemia")
                    
                if warning_score > 0:
                     # Cap at 45% so it doesn't cross into "Disease Detected" (50%)
                     # Base of 10% + score
                     final_warning_prob = min(0.45, 0.10 + warning_score)
                     clinical_probability = max(clinical_probability, final_warning_prob)

            # Apply Hybrid Logic: Take the higher of ML Model or Clinical Rules
            # This gives us the best of both worlds: ML patterns + Medical Certainty
            
            final_prob_val = max(disease_prob, clinical_probability)
            prob_percentage = int(round(final_prob_val * 100))
            
            if final_prob_val > 0.5:
                prediction = 1
                result = 'Chronic Kidney Disease Detected'
                risk_level = 'High'
                
                # Append Expert reasons to insights if Model missed them
                if (disease_prob < 0.5):
                    print("Model missed CKD, caught by Safety Layer:", clinical_reasons)
            elif final_prob_val >= 0.30:
                # 30% - 50% Range
                prediction = 0
                result = 'Moderate Risk / Early Warning' # Custom Label for this range
                risk_level = 'Medium'
            else:
                prediction = 0
                result = 'Healthy Kidney Function'
                risk_level = 'Low'

            # Generate Insights (Simple Heuristic for Demo)
            # Most important features for CKD often: Hemoglobin, Specific Gravity, Albumin, SC, RBC
            insights = []
            
            # Hemoglobin (Normal ~13-17 men, 12-15 women). Low is bad.
            hemo_val = input_data['hemo']
            hemo_score = 0
            if hemo_val > 0:
                hemo_score = min(100, max(0, (17 - hemo_val) / 5 * 100)) # Simple scale: lower hemo = higher risk score
            insights.append({'name': 'Hemoglobin', 'value': f"{hemo_val} gms", 'score': hemo_score})
            
            # Albumin (0-5). Higher is bad.
            al_score = (input_data['al'] / 5.0) * 100
            insights.append({'name': 'Albumin', 'value': int(input_data['al']), 'score': al_score})
            
            # Serum Creatinine (0.6 - 1.2 normal). High is bad.
            sc_val = input_data['sc']
            sc_score = min(100, max(0, (sc_val - 1.0) / 5.0 * 100))
            insights.append({'name': 'Serum Creatinine', 'value': f"{sc_val} mgs/dl", 'score': sc_score})
            
            # Hypertension
            htn_score = 100 if htn == 1 else 0
            insights.append({'name': 'Hypertension', 'value': 'Yes' if htn==1 else 'No', 'score': htn_score})
            
            # Diabetes
            dm_score = 100 if dm == 1 else 0
            insights.append({'name': 'Diabetes', 'value': 'Yes' if dm==1 else 'No', 'score': dm_score})
            
            # Sort by score descending and take top 5
            top_insights = sorted(insights, key=lambda x: x['score'], reverse=True)[:5]

            # Generate LIME-style Explanations
            lime_explanations = []
            
            if prediction == 1:
                if hemo_val < 11:
                    lime_explanations.append(f"Hemoglobin level of {hemo_val} is low, indicating anemia (common in CKD).")
                if input_data['al'] >= 2:
                    lime_explanations.append(f"Albumin level of {int(input_data['al'])} suggests significant protein leakage.")
                if input_data['sc'] > 1.2:
                    lime_explanations.append("Elevated Serum Creatinine indicates reduced kidney filtration capacity.")
                if htn == 1:
                    lime_explanations.append("History of hypertension is a major risk factor contributing to kidney stress.")
                if dm == 1:
                    lime_explanations.append("Diabetes is a primary cause of kidney damage (Diabetic Nephropathy).")
                
                if not lime_explanations:
                    lime_explanations.append("Combination of factors indicates reduced kidney function.")
            else:
                if hemo_val >= 12:
                    lime_explanations.append("Hemoglobin levels are within a healthy range.")
                if input_data['al'] < 1:
                    lime_explanations.append("Albumin levels are normal, no signs of proteinuria.")
                if input_data['sc'] <= 1.2:
                    lime_explanations.append("Serum Creatinine suggests normal filtration.")
                if htn == 0 and dm == 0:
                    lime_explanations.append("Absence of Hypertension and Diabetes significantly lowers risk.")
                
                if not lime_explanations:
                    lime_explanations.append("All key biomarkers appear within normal limits.")

            # Context Variables for Result Page
            # Store Prediction in MongoDB
            prediction_record = {
                "user_id": current_user.id if current_user.is_authenticated else "anonymous",
                "username": current_user.username if current_user.is_authenticated else "Guest",
                "date": datetime.now(),
                "type": "Chronic Kidney",
                "result": result,
                "risk_level": risk_level,
                "input_data": input_data
            }
            mongo.db.predictions.insert_one(prediction_record)

            return render_template('result.html', 
                                   result=result, 
                                   probability=prob_percentage, 
                                   risk_level=risk_level, 
                                   insights=top_insights, 
                                   lime_explanations=lime_explanations,
                                   prediction_type='kidney',
                                   prediction_url=url_for('predict_kidney'))

        except Exception as e:
            flash(f'Error during prediction: {str(e)}', 'danger')
            return redirect(url_for('predict_kidney'))

    return render_template('predict_kidney.html', title='Predict Kidney Disease')

@app.route("/result")
@login_required
def result():
    # This route might need default values if accessed directly, or handle accordingly
    return render_template('result.html', title='Prediction Result', prediction_type='none', prediction_url=url_for('dashboard'))

if __name__ == '__main__':
    # with app.app_context():
    #     db.create_all() # No longer needed for MongoDB
    app.run(debug=True, host='127.0.0.1', port=5001)
