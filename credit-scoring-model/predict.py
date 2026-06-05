import os
import sys
import pandas as pd
import numpy as np
import joblib

def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')

def get_input(prompt, val_type=float, default=None, options=None):
    prompt_suffix = f" (default: {default})" if default is not None else ""
    if options:
        prompt_suffix += f" Options: {', '.join(options)}"
        
    while True:
        try:
            user_input = input(f"{prompt}{prompt_suffix}: ").strip()
            if user_input == "" and default is not None:
                return default
            
            if options:
                if user_input.upper() in [o.upper() for o in options]:
                    # Match exact casing from options list
                    idx = [o.upper() for o in options].index(user_input.upper())
                    return options[idx]
                else:
                    print(f"Error: Input must be one of the options: {options}")
                    continue
                    
            val = val_type(user_input)
            return val
        except ValueError:
            print(f"Error: Invalid input format. Expected {val_type.__name__}.")

def main():
    clear_screen()
    print("=" * 60)
    print("        CREDIT RISK ASSESSMENT TERMINAL PREDICTOR        ")
    print("=" * 60)
    
    # Paths
    base_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(base_dir, "models")
    scaler_path = os.path.join(models_dir, "scaler.joblib")
    model_path = os.path.join(models_dir, "random_forest.joblib")
    
    # Check if files exist
    if not os.path.exists(scaler_path) or not os.path.exists(model_path):
        print("\n[!] Error: Model artifacts not found!")
        print("Please run the 'credit_scoring_model.ipynb' Jupyter notebook first")
        print("to generate the dataset, train the models, and serialize the assets.")
        print(f"Expected files at:\n  - {scaler_path}\n  - {model_path}\n")
        sys.exit(1)
        
    # Load assets
    try:
        preprocessor = joblib.load(scaler_path)
        model = joblib.load(model_path)
        print("[*] Successfully loaded preprocessor and Random Forest model.\n")
    except Exception as e:
        print(f"[!] Error loading model files: {e}")
        sys.exit(1)
        
    # Quick profile presets option
    print("Select a quick profile template or enter custom inputs:")
    print("  1) Prime Borrower (Very Low Risk)")
    print("  2) Subprime Borrower (High Risk / Late Payments)")
    print("  3) Young Professional (Medium Risk / High Debt)")
    print("  4) Custom (Enter parameters manually)")
    
    choice = get_input("Select option [1-4]", int, default=4, options=['1', '2', '3', '4'])
    
    if choice == '1':
        # Low risk
        data = {
            'age': 38,
            'income': 95000,
            'emp_length': 12,
            'home_ownership': 'MORTGAGE',
            'loan_intent': 'VENTURE',
            'loan_amount': 12000,
            'credit_history_length': 10,
            'historical_default': 0,
            'delinquency_history': 0,
            'debt_to_income': 0.15
        }
        print("\nUsing Template: Prime Borrower")
    elif choice == '2':
        # High risk
        data = {
            'age': 25,
            'income': 32000,
            'emp_length': 2,
            'home_ownership': 'RENT',
            'loan_intent': 'DEBT_CONSOLIDATION',
            'loan_amount': 15000,
            'credit_history_length': 3,
            'historical_default': 1,
            'delinquency_history': 4,
            'debt_to_income': 0.48
        }
        print("\nUsing Template: Subprime Borrower")
    elif choice == '3':
        # Med risk
        data = {
            'age': 29,
            'income': 52000,
            'emp_length': 4,
            'home_ownership': 'RENT',
            'loan_intent': 'MEDICAL',
            'loan_amount': 22000,
            'credit_history_length': 5,
            'historical_default': 0,
            'delinquency_history': 1,
            'debt_to_income': 0.38
        }
        print("\nUsing Template: Young Professional")
    else:
        # Custom manual inputs
        print("\n--- Enter Applicant Financial Metrics ---")
        age = get_input("Age (18-70)", int, default=30)
        income = get_input("Annual Income ($)", int, default=50000)
        emp_length = get_input("Employment Length in Years", int, default=5)
        home_ownership = get_input("Home Ownership Status", str, default='RENT', options=['RENT', 'MORTGAGE', 'OWN'])
        loan_intent = get_input("Loan Intent", str, default='PERSONAL', options=['EDUCATION', 'MEDICAL', 'PERSONAL', 'VENTURE', 'DEBT_CONSOLIDATION', 'HOME_IMPROVEMENT'])
        loan_amount = get_input("Loan Amount ($)", int, default=10000)
        credit_history_length = get_input("Credit History Length in Years", int, default=5)
        historical_default = get_input("Prior Bankruptcy/Default? (0=No, 1=Yes)", int, default=0, options=['0', '1'])
        delinquency_history = get_input("Late Payments in last 2 years (0-10)", int, default=0)
        debt_to_income = get_input("Monthly Debt-to-Income Ratio (0.0 - 1.0)", float, default=0.25)
        
        data = {
            'age': age,
            'income': income,
            'emp_length': emp_length,
            'home_ownership': home_ownership,
            'loan_intent': loan_intent,
            'loan_amount': loan_amount,
            'credit_history_length': credit_history_length,
            'historical_default': int(historical_default),
            'delinquency_history': delinquency_history,
            'debt_to_income': debt_to_income
        }
        
    # Convert data dictionary to DataFrame (matching original headers)
    df_input = pd.DataFrame([data])
    
    # Print the inputs
    print("\n" + "-" * 50)
    print("Applicant Parameters:")
    for k, v in data.items():
        if k in ['income', 'loan_amount']:
            print(f"  {k.replace('_', ' ').title()}: ${v:,}")
        elif k == 'debt_to_income':
            print(f"  Debt-To-Income (DTI): {v*100:.1f}%")
        else:
            print(f"  {k.replace('_', ' ').title()}: {v}")
    print("-" * 50)
    
    # Preprocess inputs
    try:
        X_trans = preprocessor.transform(df_input)
    except Exception as e:
        print(f"\n[!] Error preprocessing inputs: {e}")
        sys.exit(1)
        
    # Predict
    prob = model.predict_proba(X_trans)[0][1]
    prediction = model.predict(X_trans)[0]
    
    # Risk calculation & mapping
    risk_score = prob * 100
    
    print("\n" + "=" * 55)
    print("                   ANALYSIS RESULT                   ")
    print("=" * 55)
    print(f"Computed Default Risk Score: {risk_score:.2f}%")
    
    # Output approval text and warnings
    if prediction == 0:
        print("\n>>> DECISION: [ CREDIT APPROVED ]")
        print("Recommendation: Standard loan terms apply. Low probability of default.")
    else:
        print("\n>>> DECISION: [ CREDIT REJECTED - HIGH RISK ]")
        print("Recommendation: Reject application or request additional collateral / co-signer.")
        
    # Factor breakdown / warnings
    print("\nKey Risk Indicators Checked:")
    warnings = []
    if data['debt_to_income'] > 0.40:
        warnings.append(f"  - CRITICAL: Elevated Debt-to-Income ratio ({data['debt_to_income']*100:.1f}%)")
    elif data['debt_to_income'] > 0.30:
        warnings.append(f"  - WARNING: Moderate Debt-to-Income ratio ({data['debt_to_income']*100:.1f}%)")
        
    if data['delinquency_history'] >= 3:
        warnings.append(f"  - CRITICAL: Severe delinquency history ({data['delinquency_history']} late payments in past 2 yrs)")
    elif data['delinquency_history'] > 0:
        warnings.append(f"  - WARNING: Minor delinquency history ({data['delinquency_history']} late payments)")
        
    if data['historical_default'] == 1:
        warnings.append("  - CRITICAL: Prior default history observed")
        
    if data['loan_amount'] > (data['income'] * 0.45):
        warnings.append("  - WARNING: Requested loan amount exceeds 45% of annual income")
        
    if not warnings:
        print("  - All checked credit ratios and payment indicators are healthy.")
    else:
        for w in warnings:
            print(w)
            
    print("=" * 55 + "\n")

if __name__ == "__main__":
    main()
