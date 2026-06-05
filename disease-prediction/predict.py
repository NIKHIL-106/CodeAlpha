import os
import sys
import numpy as np
import pandas as pd
import joblib

def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')

def get_input(prompt, val_type=float, default=None, options=None):
    prompt_suffix = f" (default: {default})" if default is not None else ""
    if options:
        prompt_suffix += f" Options: {', '.join(map(str, options))}"
        
    while True:
        try:
            user_input = input(f"{prompt}{prompt_suffix}: ").strip()
            if user_input == "" and default is not None:
                return default
            val = val_type(user_input)
            if options and val not in options:
                print(f"Error: Input must be one of the options: {options}")
                continue
            return val
        except ValueError:
            print(f"Error: Invalid input format. Expected {val_type.__name__}.")

def main():
    clear_screen()
    print("=" * 60)
    print("       DISEASE PREDICTION (BREAST CANCER) CLI PREDICTOR     ")
    print("=" * 60)
    
    # Paths
    base_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(base_dir, "models")
    scaler_path = os.path.join(models_dir, "scaler.joblib")
    model_path = os.path.join(models_dir, "disease_model.joblib")
    
    if not os.path.exists(scaler_path) or not os.path.exists(model_path):
        print("\n[!] Error: Model artifacts not found!")
        print("Please run the 'disease_prediction.ipynb' Jupyter notebook first")
        print("to generate the dataset, train models, and serialize assets.")
        print(f"Expected files at:\n  - {scaler_path}\n  - {model_path}\n")
        sys.exit(1)
        
    # Load model and scaler
    try:
        scaler = joblib.load(scaler_path)
        model = joblib.load(model_path)
        print("[*] Successfully loaded preprocessor scaler and XGBoost model.\n")
    except Exception as e:
        print(f"[!] Error loading model files: {e}")
        sys.exit(1)
        
    # Full list of 30 features from Wisconson Breast Cancer dataset
    feature_names = [
        'mean radius', 'mean texture', 'mean perimeter', 'mean area', 'mean smoothness', 
        'mean compactness', 'mean concavity', 'mean concave points', 'mean symmetry', 'mean fractal dimension',
        'radius error', 'texture error', 'perimeter error', 'area error', 'smoothness error',
        'compactness error', 'concavity error', 'concave points error', 'symmetry error', 'fractal dimension error',
        'worst radius', 'worst texture', 'worst perimeter', 'worst area', 'worst smoothness',
        'worst compactness', 'worst concavity', 'worst concave points', 'worst symmetry', 'worst fractal dimension'
    ]
    
    # Approximate mean values for all 30 features from the standard dataset 
    # to fill in non-critical inputs during manual custom prediction
    feature_means = {
        'mean radius': 14.12, 'mean texture': 19.29, 'mean perimeter': 91.96, 'mean area': 654.88, 'mean smoothness': 0.096, 
        'mean compactness': 0.104, 'mean concavity': 0.088, 'mean concave points': 0.048, 'mean symmetry': 0.181, 'mean fractal dimension': 0.062,
        'radius error': 0.40, 'texture error': 1.21, 'perimeter error': 2.86, 'area error': 40.33, 'smoothness error': 0.007,
        'compactness error': 0.025, 'concavity error': 0.031, 'concave points error': 0.011, 'symmetry error': 0.020, 'fractal dimension error': 0.003,
        'worst radius': 16.26, 'worst texture': 25.67, 'worst perimeter': 107.26, 'worst area': 880.58, 'worst smoothness': 0.132,
        'worst compactness': 0.254, 'worst concavity': 0.272, 'worst concave points': 0.114, 'worst symmetry': 0.290, 'worst fractal dimension': 0.083
    }
    
    # Quick presets
    print("Select a patient profile template or enter custom inputs:")
    print("  1) Healthy / Benign Cell Profile (Expected Low Risk)")
    print("  2) Malignant Cell Profile (Expected High Risk)")
    print("  3) Custom Profile (Enter core cell measurements manually)")
    
    choice = get_input("Select option [1-3]", int, default=3, options=[1, 2, 3])
    
    if choice == 1:
        # Healthy / Benign profile
        data = feature_means.copy()
        data['mean radius'] = 11.20
        data['mean texture'] = 13.08
        data['mean perimeter'] = 71.30
        data['mean area'] = 380.50
        data['mean concavity'] = 0.015
        data['mean smoothness'] = 0.078
        data['worst radius'] = 12.00
        data['worst area'] = 450.00
        print("\nUsing Template: Benign Cell Profile")
    elif choice == 2:
        # High-risk / Malignant profile
        data = feature_means.copy()
        data['mean radius'] = 20.29
        data['mean texture'] = 22.44
        data['mean perimeter'] = 135.10
        data['mean area'] = 1297.00
        data['mean concavity'] = 0.239
        data['mean smoothness'] = 0.118
        data['worst radius'] = 25.38
        data['worst area'] = 2019.00
        print("\nUsing Template: Malignant Cell Profile")
    else:
        # Custom manual inputs for 6 core features
        print("\n--- Enter Patient Core Cell Measurements ---")
        radius = get_input("Mean Radius (e.g. 6.0 - 28.0)", float, default=14.12)
        texture = get_input("Mean Texture (e.g. 9.0 - 40.0)", float, default=19.29)
        perimeter = get_input("Mean Perimeter (e.g. 43.0 - 188.0)", float, default=91.96)
        area = get_input("Mean Area (e.g. 143.0 - 2500.0)", float, default=654.88)
        concavity = get_input("Mean Concavity (e.g. 0.0 - 0.45)", float, default=0.088)
        smoothness = get_input("Mean Smoothness (e.g. 0.05 - 0.16)", float, default=0.096)
        
        data = feature_means.copy()
        data['mean radius'] = radius
        data['mean texture'] = texture
        data['mean perimeter'] = perimeter
        data['mean area'] = area
        data['mean concavity'] = concavity
        data['mean smoothness'] = smoothness
        
        # Scale corresponding worst case features proportionally
        ratio = radius / 14.12
        data['worst radius'] = feature_means['worst radius'] * ratio
        data['worst perimeter'] = feature_means['worst perimeter'] * ratio
        data['worst area'] = feature_means['worst area'] * (ratio ** 2)
        
    # Convert data dictionary to DataFrame matching the exact feature order
    df_input = pd.DataFrame([data], columns=feature_names)
    
    # Preprocess (Scale inputs)
    try:
        X_scaled = scaler.transform(df_input)
    except Exception as e:
        print(f"\n[!] Error scaling inputs: {e}")
        sys.exit(1)
        
    # Predict
    # Target class labels in UCI Breast Cancer: 
    # 0 = Malignant (High Risk), 1 = Benign (Low Risk)
    prob_benign = model.predict_proba(X_scaled)[0][1] # Probability of benign
    prob_malignant = 1.0 - prob_benign # Probability of disease (malignancy)
    prediction = model.predict(X_scaled)[0]
    
    risk_score = prob_malignant * 100
    
    # Display the inputs
    print("\n" + "-" * 50)
    print("Applicant Parameters (Core Features):")
    print(f"  Mean Radius:     {data['mean radius']:.2f}")
    print(f"  Mean Texture:    {data['mean texture']:.2f}")
    print(f"  Mean Perimeter:  {data['mean perimeter']:.2f}")
    print(f"  Mean Area:       {data['mean area']:.2f} sq mm")
    print(f"  Mean Concavity:  {data['mean concavity']:.4f}")
    print(f"  Mean Smoothness: {data['mean smoothness']:.4f}")
    print("-" * 50)
    
    print("\n" + "=" * 55)
    print("                   ANALYSIS RESULT                   ")
    print("=" * 55)
    print(f"Computed Malignancy (Disease) Risk: {risk_score:.2f}%")
    
    # Note: 0 = Malignant, 1 = Benign
    if prediction == 1:
        print("\n>>> DECISION: [ LOW RISK / BENIGN DIAGNOSIS ]")
        print("Recommendation: Standard screening scheduler applies. No critical indicators.")
    else:
        print("\n>>> DECISION: [ HIGH RISK / MALIGNANT DIAGNOSIS ]")
        print("Recommendation: Immediate biopsy referral and oncological consult advised.")
        
    # Factor breakdown
    print("\nChecked Cell Metrics:")
    warnings = []
    if data['mean radius'] > 16.0:
        warnings.append(f"  - CRITICAL: Large cell nucleus radius ({data['mean radius']:.2f})")
    if data['mean concavity'] > 0.15:
        warnings.append(f"  - CRITICAL: Extreme cell boundaries concavity ({data['mean concavity']:.4f})")
    if data['mean area'] > 850.0:
        warnings.append(f"  - WARNING: High cell surface area size ({data['mean area']:.2f} sq mm)")
        
    if not warnings:
        print("  - All core cellular parameters are within healthy thresholds.")
    else:
        for w in warnings:
            print(w)
            
    print("=" * 55 + "\n")

if __name__ == "__main__":
    main()
