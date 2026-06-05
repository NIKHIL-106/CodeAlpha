# Disease Prediction from Medical Data - CodeAlpha Internship Submission

This project implements a complete structured medical classification workflow that predicts the possibility of disease (malignancy) based on cell nucleus parameters (simulating standard clinical patient records).

The workflow uses the UCI Breast Cancer Wisconsin dataset and evaluates four machine learning classifiers: **SVM, Logistic Regression, Random Forest, and XGBoost**.

---

## 📁 Project Structure

```
disease-prediction/
├── requirements.txt            # Project dependencies
├── disease_prediction.ipynb    # Step-by-step EDA, training, and evaluation
├── train.py                    # Standalone training pipeline
├── predict.py                  # CLI predictor script with core features filler
├── README.md                   # Documentation
├── models/                     # Serialized pipeline assets
│   ├── scaler.joblib          # Standard scaling parameters
│   └── disease_model.joblib   # Saved XGBoost classifier weights
└── data/
    └── uci_breast_cancer.csv  # Saved dataset copy
```

---

## 🛠️ Machine Learning Workflow

1. **Dataset Loading**:
   Uses the real-world Wisconsin Breast Cancer structured clinical dataset from the UCI Machine Learning Repository (built into `scikit-learn`), featuring 569 samples and 30 numerical parameters representing characteristics of cell nuclei.

2. **Preprocessing**:
   Features are normalized using a fitted `StandardScaler` to ensure consistent optimization.

3. **Model Training & Comparison**:
   Trains and compares:
   - **Support Vector Machine (SVM)** (RBF kernel)
   - **Logistic Regression** (baseline linear)
   - **Random Forest** (ensemble tree bagging)
   - **XGBoost** (gradient tree boosting)

4. **Interactive Prediction CLI**:
   The `predict.py` command-line script loads the serialized models, offers healthy/benign and malignant cell templates, and allows manual inputs. To maintain a simple interface, users only need to enter **6 core cell features** (radius, texture, perimeter, area, concavity, and smoothness). The remaining 24 inputs are filled automatically with clinical averages, producing instant classification output.

---

## 🚀 How to Run the Project

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Notebook
The notebook parses the dataset, scales inputs, trains all models, plots ROC/confusion heatmaps, and saves model joblib files:
```bash
jupyter notebook disease_prediction.ipynb
```
*(Alternatively, you can run all cells using VS Code's interactive notebook window).*

### 3. Run Predictions via the CLI
Use the interactive terminal script to test different patient profiles:
```bash
python predict.py
```

Upon launching, select a profile (1-3):
* **Option 1: Healthy / Benign Cell Profile (Expected Low Risk)**: Cell nuclei have small dimensions, smooth borders, and low concavity. (Benign)
* **Option 2: Malignant Cell Profile (Expected High Risk)**: Large dimensions, irregular boundaries, and extreme concavity. (Malignant)
* **Option 3: Custom**: Interactively type in the 6 core metrics to score custom cells.

---

## 📊 Model Performance Outcomes

Trained on 569 clinical samples (80/20 train/test split):

| Classifier | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **SVM (Support Vector Machine)** | 0.9825 | 0.9861 | 0.9861 | 0.9861 | 0.9950 |
| **Logistic Regression** | **0.9825** | **0.9861** | **0.9861** | **0.9861** | **0.9954** (Best Model) |
| **Random Forest** | 0.9561 | 0.9589 | 0.9722 | 0.9655 | 0.9939 |
| **XGBoost** | 0.9474 | 0.9459 | 0.9722 | 0.9589 | 0.9927 |
