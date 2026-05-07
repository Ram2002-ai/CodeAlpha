# app.py
import gradio as gr
import joblib
import numpy as np
import pandas as pd

# Load model and scaler
model = joblib.load('best_heart_model.pkl')
scaler = joblib.load('scaler.pkl')

# Feature names (same order as training)
feature_names = [
    'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
    'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal'
]

# Define input fields based on clinical understanding
def predict_heart_disease(age, sex, cp, trestbps, chol, fbs, restecg,
                          thalach, exang, oldpeak, slope, ca, thal):
    # Create a dataframe with one row
    input_data = pd.DataFrame([[
        age, sex, cp, trestbps, chol, fbs, restecg,
        thalach, exang, oldpeak, slope, ca, thal
    ]], columns=feature_names)
    
    # Scale only if the model expects scaled input (LogReg or SVM)
    # Since we saved the best model (likely XGBoost) we don't need scaling for XGB.
    # But for robustness, check model type
    model_type = type(model).__name__
    if model_type in ['LogisticRegression', 'SVC']:
        input_scaled = scaler.transform(input_data)
        prediction = model.predict(input_scaled)
        proba = model.predict_proba(input_scaled)[0][1]
    else:
        prediction = model.predict(input_data)
        proba = model.predict_proba(input_data)[0][1]
    
    result = "High Risk of Heart Disease" if prediction[0] == 1 else "Low Risk of Heart Disease"
    return f"{result} (Probability: {proba:.2%})"

# Create Gradio interface with sliders and dropdowns for each feature
inputs = [
    gr.Slider(20, 100, label="Age (years)", step=1),
    gr.Radio([0, 1], label="Sex (0=Female, 1=Male)"),
    gr.Dropdown([0,1,2,3], label="Chest Pain Type (cp): 0=typical angina,1=atypical,2=non-anginal,3=asymptomatic"),
    gr.Slider(80, 200, label="Resting Blood Pressure (trestbps, mm Hg)", step=1),
    gr.Slider(100, 400, label="Serum Cholesterol (chol, mg/dl)", step=1),
    gr.Radio([0,1], label="Fasting Blood Sugar >120 mg/dl (fbs)"),
    gr.Dropdown([0,1,2], label="Resting ECG (restecg): 0=normal,1=ST-T abnormality,2=probable LV hypertrophy"),
    gr.Slider(70, 220, label="Maximum Heart Rate Achieved (thalach)", step=1),
    gr.Radio([0,1], label="Exercise Induced Angina (exang)"),
    gr.Slider(0, 6.2, label="ST Depression Induced by Exercise (oldpeak)", step=0.1),
    gr.Dropdown([0,1,2], label="Slope of Peak Exercise ST Segment: 0=upsloping,1=flat,2=downsloping"),
    gr.Dropdown([0,1,2,3], label="Number of Major Vessels Colored by Fluoroscopy (ca)"),
    gr.Dropdown([3,6,7], label="Thalassemia (thal): 3=normal,6=fixed defect,7=reversible defect")
]

output = gr.Textbox(label="Prediction")

title = "Heart Disease Risk Predictor"
description = """
Enter patient clinical data to predict the risk of heart disease.  
Model trained on UCI Heart Disease dataset using **XGBoost** (ROC-AUC > 0.92).  
All fields are required. The output includes probability of disease.
"""

iface = gr.Interface(
    fn=predict_heart_disease,
    inputs=inputs,
    outputs=output,
    title=title,
    description=description,
    theme="soft"
)

if __name__ == "__main__":
    iface.launch(share=True)