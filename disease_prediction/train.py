# train.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             classification_report)
import joblib
import warnings
warnings.filterwarnings('ignore')

# ------------------------------
# 1. Load Dataset (UCI Heart Disease)
# ------------------------------
# You can also download from: https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data
# Column names as per UCI
column_names = [
    'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
    'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target'
]

url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
df = pd.read_csv(url, names=column_names, na_values='?')

print("Dataset shape:", df.shape)
print(df.head())

# ------------------------------
# 2. Data Cleaning
# ------------------------------
# Check missing values
print("\nMissing values:\n", df.isnull().sum())
# Drop rows with missing target or important columns
df = df.dropna()
print(f"After dropping NaNs: {df.shape}")

# Convert target: 0 = no disease, 1 = disease (original has 0-4, we treat >0 as disease)
df['target'] = (df['target'] > 0).astype(int)

# ------------------------------
# 3. Exploratory Data Analysis
# ------------------------------
# Distribution of target
sns.countplot(x='target', data=df)
plt.title('Heart Disease Prevalence')
plt.savefig('target_dist.png')
plt.close()

# Correlation heatmap
plt.figure(figsize=(12,10))
sns.heatmap(df.corr(), annot=True, fmt='.2f', cmap='coolwarm')
plt.title('Feature Correlations')
plt.savefig('corr_heatmap.png')
plt.close()

# ------------------------------
# 4. Feature and Target Separation
# ------------------------------
X = df.drop('target', axis=1)
y = df['target']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Standardize features (important for SVM & Logistic Regression)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ------------------------------
# 5. Model Definition & Training
# ------------------------------
models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Random Forest': RandomForestClassifier(random_state=42),
    'SVM': SVC(probability=True, random_state=42),
    'XGBoost': XGBClassifier(random_state=42, eval_metric='logloss')
}

# Hyperparameter grids for tuning (simplified for speed)
param_grids = {
    'Logistic Regression': {'C': [0.1, 1, 10]},
    'Random Forest': {'n_estimators': [100, 200], 'max_depth': [5, 10, None]},
    'SVM': {'C': [0.1, 1, 10], 'gamma': ['scale', 'auto']},
    'XGBoost': {'n_estimators': [100, 200], 'max_depth': [3, 5], 'learning_rate': [0.01, 0.1]}
}

best_estimators = {}
results = []

for name, model in models.items():
    print(f"\nTraining {name}...")
    grid = GridSearchCV(model, param_grids[name], cv=5, scoring='roc_auc', n_jobs=-1)
    if name in ['Logistic Regression', 'SVM']:
        grid.fit(X_train_scaled, y_train)
        y_pred = grid.predict(X_test_scaled)
        y_proba = grid.predict_proba(X_test_scaled)[:, 1]
    else:
        grid.fit(X_train, y_train)
        y_pred = grid.predict(X_test)
        y_proba = grid.predict_proba(X_test)[:, 1]
    
    best_estimators[name] = grid.best_estimator_
    
    # Metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc = roc_auc_score(y_test, y_proba)
    
    results.append({
        'Model': name,
        'Best Params': grid.best_params_,
        'Accuracy': acc,
        'Precision': prec,
        'Recall': rec,
        'F1 Score': f1,
        'ROC-AUC': roc
    })
    
    print(f"Best params: {grid.best_params_}")
    print(f"Accuracy: {acc:.4f}, ROC-AUC: {roc:.4f}")

# ------------------------------
# 6. Compare Models
# ------------------------------
results_df = pd.DataFrame(results)
print("\n===== Model Comparison =====")
print(results_df.to_string(index=False))

# Plot comparison
metrics = ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'ROC-AUC']
results_df.set_index('Model')[metrics].plot(kind='bar', figsize=(12,6))
plt.title('Model Performance Comparison')
plt.ylabel('Score')
plt.ylim(0,1)
plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig('model_comparison.png')
plt.show()

# ------------------------------
# 7. Save Best Model (XGBoost) and Scaler
# ------------------------------
best_model_name = results_df.loc[results_df['ROC-AUC'].idxmax(), 'Model']
print(f"\nBest model based on ROC-AUC: {best_model_name}")

best_model = best_estimators[best_model_name]
# Save model and scaler (note: XGBoost uses unscaled data, but we save scaler for future use)
joblib.dump(best_model, 'best_heart_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
print("Model and scaler saved as 'best_heart_model.pkl' and 'scaler.pkl'")

# ------------------------------
# 8. Confusion Matrix for Best Model
# ------------------------------
if best_model_name in ['Logistic Regression', 'SVM']:
    y_pred_best = best_model.predict(X_test_scaled)
else:
    y_pred_best = best_model.predict(X_test)

cm = confusion_matrix(y_test, y_pred_best)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['No Disease', 'Disease'], yticklabels=['No Disease', 'Disease'])
plt.title(f'Confusion Matrix - {best_model_name}')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.savefig('confusion_matrix.png')
plt.show()

print("\nClassification Report:\n", classification_report(y_test, y_pred_best))