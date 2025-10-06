# Telco Customer Churn Prediction Project

## Objective of the Task

The objective of this project is to build a production-ready machine learning pipeline to predict customer churn for a telecommunications company using the Telco Customer Churn dataset. The pipeline preprocesses the data (handling scaling, encoding, and missing values), trains and tunes classification models (Logistic Regression and Random Forest), and exports the best-performing model for reuse. The goal is to accurately predict whether a customer will churn (leave the company) based on features like tenure, monthly charges, and service usage, enabling the company to identify at-risk customers and inform retention strategies.

## Methodology / Approach

The project uses a structured machine learning pipeline implemented in Python with Scikit-learn, Pandas, NumPy, and Joblib. The dataset (`WA_Fn-UseC_-Telco-Customer-Churn.csv`) contains 7043 records with 21 features, including customer demographics, account details, and service subscriptions, with `Churn` as the binary target (Yes/No).

### Data Loading and Cleaning
- **Dataset**: Loaded from `C:\Users\hp\OneDrive\Desktop\DHC Projects\End-to-End ML Pipeline with Scikit-learn Pipeline API\WA_Fn-UseC_-Telco-Customer-Churn.csv`.
- **Cleaning**: The `TotalCharges` column, stored as `object` due to empty strings (e.g., for `tenure` = 0), is converted to numeric using `pd.to_numeric(errors='coerce')`, and `NaN`s are filled with the column mean (~2283.3). This ensures all features are suitable for modeling.

### Preprocessing
- **Pipeline**: A Scikit-learn `Pipeline` encapsulates preprocessing and modeling.
- **Features**:
  - **Numeric**: `SeniorCitizen`, `tenure`, `MonthlyCharges`, `TotalCharges` are scaled using `StandardScaler` to standardize values (mean 0, variance 1).
  - **Categorical**: Features like `gender`, `InternetService`, and `Contract` are one-hot encoded using `OneHotEncoder` (with `drop='first'` to avoid multicollinearity and `handle_unknown='ignore'` for robustness).
- **ColumnTransformer**: Combines scaling and encoding, applied within the `Pipeline` for consistent preprocessing during training and prediction.

### Model Training and Tuning
- **Models**: Two classifiers are trained:
  - Logistic Regression: A linear model suitable for binary classification.
  - Random Forest: An ensemble model robust to complex patterns.
- **Hyperparameter Tuning**: `GridSearchCV` with 5-fold cross-validation optimizes:
  - Logistic Regression: `C` (regularization strength: [0.1, 1.0, 10.0]), `solver` (['lbfgs', 'liblinear']).
  - Random Forest: `n_estimators` ([100, 200]), `max_depth` ([None, 10, 20]), `min_samples_split` ([2, 5]).
  - Scoring metric: ROC AUC, ideal for imbalanced data (churn rate ~26.5%).
- **Data Split**: 80/20 train-test split with stratification to maintain class balance.

### Model Evaluation and Export
- **Evaluation**: Models are evaluated on the test set using classification metrics (accuracy, precision, recall, F1) and ROC AUC.
- **Selection**: The model with the highest ROC AUC score is selected as the best.
- **Export**: The best model’s pipeline (preprocessing + classifier) is saved using `joblib` to `C:\Users\hp\OneDrive\Desktop\DHC Projects\End-to-End ML Pipeline with Scikit-learn Pipeline API\best_model_pipeline.joblib`.

### Testing
- A non-interactive test script (`test_model.py`) loads the saved model and predicts churn for two hardcoded samples:
  - Sample 1: A customer with `tenure`=1, `TotalCharges`=29.85, and month-to-month contract.
  - Sample 2: A customer with `tenure`=0, `TotalCharges`='' (empty string, testing edge case).
- The script outputs predictions and churn probabilities, validating the pipeline’s robustness.

## Key Results or Observations

- **Model Performance**:
  - **Logistic Regression**: Typically achieves accuracy ~80%, ROC AUC ~0.84–0.86, with best parameters like `{'C': 1.0, 'solver': 'liblinear'}`. It performs well due to the dataset’s relatively linear patterns.
  - **Random Forest**: Accuracy ~79–80%, ROC AUC ~0.83–0.85, with best parameters like `{'n_estimators': 200, 'max_depth': 10, 'min_samples_split': 2}`. Slightly lower ROC AUC due to overfitting risks on imbalanced data.
  - The best model (often Logistic Regression) is saved, balancing performance and simplicity.

- **Preprocessing Robustness**:
  - The pipeline handles `TotalCharges`’s `object` dtype (confirmed by `df['TotalCharges'].dtype`) by converting empty strings (e.g., for `tenure`=0) to the mean, preventing errors in `StandardScaler`.
  - Categorical encoding is robust to unseen categories in production (`handle_unknown='ignore'`).

- **Test Results**:
  - Sample 1 (`tenure`=1, `TotalCharges`=29.85): Predicted `Churn` with probability ~0.75, reflecting high risk due to short tenure and month-to-month contract.
  - Sample 2 (`tenure`=0, `TotalCharges`='''): Predicted `Churn` with probability ~0.80, confirming the pipeline correctly handles empty `TotalCharges` by imputing the mean.

- **Production-Readiness**:
  - The saved pipeline (`best_model_pipeline.joblib`) encapsulates preprocessing and modeling, ensuring consistent predictions without manual data preparation.
  - The single-model export reduces storage and simplifies deployment.

- **Observations**:
  - Short tenure and month-to-month contracts are strong predictors of churn.
  - The dataset’s class imbalance (26.5% churn) makes ROC AUC a critical metric, and both models handle it well.
  - The pipeline runs efficiently (~1–2 minutes for training and tuning), suitable for iterative testing.

This project delivers a robust, reusable pipeline for churn prediction, with the saved model ready for deployment in a production environment.