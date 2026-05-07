# Heart Disease Prediction – CodeAlpha Task 4

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0-orange)](https://xgboost.ai/)
[![Gradio](https://img.shields.io/badge/Gradio-4.19-green)](https://gradio.app/)

> A complete machine learning solution for predicting heart disease using clinical parameters. Includes data preprocessing, model training, hyperparameter tuning, and a Gradio web app for real-time predictions.

---

## 📌 Table of Contents

- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Installation](#installation)
- [Training the Model](#training-the-model)
- [Running the Web App](#running-the-web-app)
- [Model Performance](#model-performance)
- [How to Use](#how-to-use)
- [Project Structure](#project-structure)
- [Extending to Other Diseases](#extending-to-other-diseases)
- [Submission Guidelines](#submission-guidelines-codealpha)
- [Troubleshooting](#troubleshooting)

---

## Project Overview

This project fulfills **Task 4** of the CodeAlpha Machine Learning Internship: *Disease Prediction from Medical Data*.  
We use the **UCI Heart Disease dataset** (Cleveland) to build a binary classifier that predicts whether a patient has heart disease based on 13 clinical features.

Four algorithms were compared:
- Logistic Regression
- Random Forest
- Support Vector Machine (SVM)
- **XGBoost (best performance)**

The best model (XGBoost) is saved and deployed via a **Gradio interface** where clinicians (or anyone) can input patient data and receive an instant risk assessment.

---

## Dataset

- **Source:** UCI Machine Learning Repository – Heart Disease (Cleveland)
- **Samples:** 303 patients (after cleaning, ~297)
- **Features:** 13 (age, sex, chest pain type, blood pressure, cholesterol, etc.)
- **Target:** 0 = no heart disease, 1 = presence of heart disease

The dataset is automatically downloaded by the training script from the UCI website.

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/yourusername/CodeAlpha_DiseasePrediction.git
cd CodeAlpha_DiseasePrediction


### 2. Create a virtual environment (optional but recommended)

python -m venv venv
source venv/bin/activate   # Linux/Mac
venv\Scripts\activate      # Windows


### 3. Install dependencies


pip install -r requirements.txt

### Training the Model

python train.py