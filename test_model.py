import joblib
import pandas as pd

def main():
    # Load the saved model
    model_path = r"C:\Users\hp\OneDrive\Desktop\DHC Projects\End-to-End ML Pipeline with Scikit-learn Pipeline API\best_model_pipeline.joblib"
    try:
        model = joblib.load(model_path)
        print(f"Loaded model from {model_path}")
    except FileNotFoundError:
        print(f"Error: Model file not found at {model_path}")
        return

    # Define test samples
    samples = [
        # Sample 1: Customer with short tenure and numeric TotalCharges
        {
            'gender': 'Female',
            'SeniorCitizen': 0,
            'Partner': 'Yes',
            'Dependents': 'No',
            'tenure': 1,
            'PhoneService': 'No',
            'MultipleLines': 'No phone service',
            'InternetService': 'DSL',
            'OnlineSecurity': 'No',
            'OnlineBackup': 'Yes',
            'DeviceProtection': 'No',
            'TechSupport': 'No',
            'StreamingTV': 'No',
            'StreamingMovies': 'No',
            'Contract': 'Month-to-month',
            'PaperlessBilling': 'Yes',
            'PaymentMethod': 'Electronic check',
            'MonthlyCharges': 29.85,
            'TotalCharges': 29.85
        },
        # Sample 2: Customer with tenure=0 and empty TotalCharges
        {
            'gender': 'Male',
            'SeniorCitizen': 0,
            'Partner': 'No',
            'Dependents': 'No',
            'tenure': 0,
            'PhoneService': 'Yes',
            'MultipleLines': 'No',
            'InternetService': 'No',
            'OnlineSecurity': 'No internet service',
            'OnlineBackup': 'No internet service',
            'DeviceProtection': 'No internet service',
            'TechSupport': 'No internet service',
            'StreamingTV': 'No internet service',
            'StreamingMovies': 'No internet service',
            'Contract': 'Month-to-month',
            'PaperlessBilling': 'Yes',
            'PaymentMethod': 'Mailed check',
            'MonthlyCharges': 20.0,
            'TotalCharges': 0.0
        }
    ]

    # Predict for each sample
    for i, sample in enumerate(samples, 1):
        print(f"\nTesting Sample {i}:")
        sample_df = pd.DataFrame([sample])
        try:
            pred = model.predict(sample_df)
            proba = model.predict_proba(sample_df)[:, 1]
            print(f"Prediction: {'Churn' if pred[0] == 1 else 'No Churn'}")
            print(f"Churn Probability: {proba[0]:.3f}")
        except Exception as e:
            print(f"Error during prediction for Sample {i}: {e}")

if __name__ == "__main__":
    main()