import os
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import joblib

def main():
    print("=" * 60)
    print("     TRAINING PIPELINE: DISEASE PREDICTION (UCI CANCER)      ")
    print("=" * 60)
    
    # 1. Setup Folders
    data_dir = os.path.join(os.getcwd(), "data")
    models_dir = os.path.join(os.getcwd(), "models")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)
    
    # 2. Load UCI Breast Cancer dataset
    print("\n[*] Loading Breast Cancer structured dataset...")
    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df['target'] = data.target # 0 = Malignant (High Risk), 1 = Benign (Low Risk)
    
    # Export CSV
    csv_path = os.path.join(data_dir, "uci_breast_cancer.csv")
    df.to_csv(csv_path, index=False)
    print(f"[+] Saved dataset copy to {csv_path}")
    print(f"[+] Total samples: {len(df)} | Features: {len(data.feature_names)}")
    print(f"    - Malignant cases (Disease): {(df['target'] == 0).sum()}")
    print(f"    - Benign cases (Healthy):    {(df['target'] == 1).sum()}")
    
    # 3. Train-test split & Scaling
    X = df.drop(columns=['target'])
    y = df['target']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print("\n[*] Scaling 30 clinical features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 4. Train Models
    print("\n[*] Training SVM, Logistic Regression, Random Forest, and XGBoost...")
    models = {
        "SVM (Support Vector Machine)": SVC(kernel='rbf', probability=True, random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "XGBoost": XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1, random_state=42, eval_metric='logloss')
    }
    
    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        print(f"  [+] Trained: {name}")
        
    # 5. Evaluate and Compare
    print("\n[*] Model Evaluation on Test Partition:")
    print("-" * 75)
    print(f"{'Classifier':<30} | {'Accuracy':<8} | {'Precision':<9} | {'Recall':<8} | {'F1-Score':<8} | {'ROC-AUC':<8}")
    print("-" * 75)
    
    best_name = None
    best_auc = 0.0
    
    for name, model in models.items():
        y_pred = model.predict(X_test_scaled)
        y_prob = model.predict_proba(X_test_scaled)[:, 1] # Probability of benign
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)
        
        print(f"{name:<30} | {acc:.4f}   | {prec:.4f}    | {rec:.4f}   | {f1:.4f}   | {auc:.4f}")
        
        # We track the best model based on ROC-AUC score
        if auc > best_auc:
            best_auc = auc
            best_name = name
            
    print("-" * 75)
    print(f"[+] Best performing model: {best_name} (ROC-AUC = {best_auc:.4f})")
    
    # 6. Serialize scaler and best model (XGBoost / SVM)
    scaler_path = os.path.join(models_dir, "scaler.joblib")
    model_path = os.path.join(models_dir, "disease_model.joblib")
    
    joblib.dump(scaler, scaler_path)
    # Save the XGBoost classifier specifically as our disease prediction model
    joblib.dump(models["XGBoost"], model_path)
    
    print(f"\n[+] Serialized Scaler saved to {scaler_path}")
    print(f"[+] Serialized XGBoost model saved to {model_path}")
    print("=" * 60 + "\n")

if __name__ == "__main__":
    main()
