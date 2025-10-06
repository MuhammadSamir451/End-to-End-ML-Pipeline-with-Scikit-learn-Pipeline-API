import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
import joblib

# Load and prepare the Telco Churn dataset
def load_data():
    df = pd.read_csv(r"C:\Users\hp\OneDrive\Desktop\DHC Projects\End-to-End ML Pipeline with Scikit-learn Pipeline API\WA_Fn-UseC_-Telco-Customer-Churn.csv")
    return df

# Preprocessing and pipeline setup
def create_pipeline():
    # Define numeric and categorical columns
    # SeniorCitizen is numeric (0/1); TotalCharges needs conversion
    numeric_features = ['SeniorCitizen', 'tenure', 'MonthlyCharges', 'TotalCharges']
    categorical_features = ['gender', 'Partner', 'Dependents', 
                           'PhoneService', 'MultipleLines', 'InternetService',
                           'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
                           'TechSupport', 'StreamingTV', 'StreamingMovies',
                           'Contract', 'PaperlessBilling', 'PaymentMethod']
    
    # Create preprocessing steps
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), categorical_features)
        ])
    
    # Define models
    models = {
        'logistic_regression': LogisticRegression(random_state=42),
        'random_forest': RandomForestClassifier(random_state=42)
    }
    
    # Create pipeline for each model
    pipelines = {
        name: Pipeline([
            ('preprocessor', preprocessor),
            ('classifier', model)
        ]) for name, model in models.items()
    }
    
    return pipelines, numeric_features, categorical_features

# Hyperparameter tuning
def tune_model(pipeline, X_train, y_train, model_name):
    param_grid = {}
    
    if model_name == 'logistic_regression':
        param_grid = {
            'classifier__C': [0.1, 1.0, 10.0],
            'classifier__solver': ['lbfgs', 'liblinear']
        }
    elif model_name == 'random_forest':
        param_grid = {
            'classifier__n_estimators': [100, 200],
            'classifier__max_depth': [None, 10, 20],
            'classifier__min_samples_split': [2, 5]
        }
    
    # Perform GridSearchCV
    grid_search = GridSearchCV(
        pipeline,
        param_grid,
        cv=5,
        scoring='roc_auc',
        n_jobs=-1
    )
    
    grid_search.fit(X_train, y_train)
    return grid_search

# Main execution
def main():
    # Load data
    df = load_data()
    
    # Handle missing values and data cleaning
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].mean())
    
    # Prepare features and target
    X = df.drop(['Churn', 'customerID'], axis=1)
    y = df['Churn'].map({'Yes': 1, 'No': 0})
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Create pipelines
    pipelines, _, _ = create_pipeline()
    
    # Ensure save directory exists
    save_dir = r"C:\Users\hp\OneDrive\Desktop\DHC Projects\End-to-End ML Pipeline with Scikit-learn Pipeline API"
    os.makedirs(save_dir, exist_ok=True)
    
    # Train and evaluate models, track best model
    best_score = 0
    best_model = None
    best_model_name = None
    best_models = {}
    
    for model_name, pipeline in pipelines.items():
        print(f"\nTraining {model_name}...")
        
        # Perform hyperparameter tuning
        grid_search = tune_model(pipeline, X_train, y_train, model_name)
        
        # Best model for this pipeline
        best_models[model_name] = grid_search.best_estimator_
        
        # Evaluate on test set
        y_pred = best_models[model_name].predict(X_test)
        y_pred_proba = best_models[model_name].predict_proba(X_test)[:, 1]
        
        # Calculate ROC AUC score
        score = roc_auc_score(y_test, y_pred_proba)
        
        print(f"\nBest parameters for {model_name}:")
        print(grid_search.best_params_)
        print(f"\nClassification Report for {model_name}:")
        print(classification_report(y_test, y_pred))
        print(f"ROC AUC Score: {score:.3f}")
        
        # Update best model if this one has higher ROC AUC
        if score > best_score:
            best_score = score
            best_model = best_models[model_name]
            best_model_name = model_name
    
    # Save only the best model
    if best_model is not None:
        model_path = os.path.join(save_dir, 'best_model_pipeline.joblib')
        joblib.dump(best_model, model_path)
        print(f"\nBest model ({best_model_name}) saved as {model_path} with ROC AUC: {best_score:.3f}")

if __name__ == "__main__":
    main()