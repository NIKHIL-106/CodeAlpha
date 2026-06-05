# Credit Scoring Model - CodeAlpha Internship Submission

This project implements a complete Machine Learning workflow to predict an individual's creditworthiness (default risk) based on past financial and demographic data. 

Using classification algorithms, the model analyzes key credit factors and classifies applicants as either **Approved (Low Risk)** or **Rejected (High Risk)**.

---

## 📁 Project Structure

```
credit-scoring-model/
├── requirements.txt            # Project dependencies
├── credit_scoring_model.ipynb  # Step-by-step EDA, training, and evaluation
├── predict.py                  # CLI utility to run prediction on applicant profiles
├── README.md                   # Submission instructions and summary
├── models/                     # Serialized models & transformers (after running notebook)
│   ├── scaler.joblib           # Preprocessing pipeline (StandardScaler + OneHotEncoder)
│   └── random_forest.joblib    # Serialized Random Forest model
└── data/                       # Generated dataset
    └── credit_dataset.csv      # 5,000 generated applicant profiles
```

---

## 🛠️ Key Features & Machine Learning Workflow

1. **Synthetic Data Generation**: Since credit data is highly sensitive and public datasets can have access limitations, the workflow generates a highly realistic synthetic dataset of 5,000 applicant profiles. Variables are correlated dynamically (e.g., lower income and higher debt ratios mathematically increase default probability).
2. **Preprocessing Pipeline**: A scikit-learn `ColumnTransformer` is used to scale continuous numerical features using `StandardScaler` and one-hot encode categorical features (like Home Ownership and Loan Intent) using `OneHotEncoder`.
3. **Model Training & Comparison**:
   - **Logistic Regression**: Linear baseline model.
   - **Decision Tree**: Simple non-linear classifier.
   - **Random Forest**: Robust ensemble classifier (the best-performing model).
4. **Performance Assessment**: Model predictions are evaluated using standard metrics: Accuracy, Precision, Recall, F1-Score, and ROC-AUC. 
5. **Interactive Prediction Interface**: A command-line utility (`predict.py`) that loads the serialized model and lets users select templates or enter custom inputs to perform real-time credit scoring.

---

## 📊 Feature Reference Table

| Feature Name | Description | Value Type / Range |
| :--- | :--- | :--- |
| `age` | Age of the applicant | Integer (18 - 70) |
| `income` | Annual Income | Integer ($15,000 - $250,000) |
| `emp_length` | Number of years in current job | Integer (0 - 40) |
| `home_ownership` | Home status | Categorical (`RENT`, `MORTGAGE`, `OWN`) |
| `loan_intent` | Loan purpose | Categorical (`EDUCATION`, `MEDICAL`, `PERSONAL`, `VENTURE`, etc.) |
| `loan_amount` | Size of requested loan | Integer ($1,000 - $50,000) |
| `credit_history_length` | Age of credit lines in years | Integer (1 - 30) |
| `historical_default` | Prior defaults/bankruptcies | Binary (0 = No, 1 = Yes) |
| `delinquency_history` | Delinquencies in the past 2 years | Integer (0 - 10) |
| `debt_to_income` | Monthly Debt-to-Income Ratio | Float (0.05 - 0.90) |

---

## 🚀 How to Run the Project

### 1. Install Dependencies
Make sure you have python installed, and install the libraries:
```bash
pip install -r requirements.txt
```

### 2. Run the Notebook
The notebook generates the dataset, performs the training, plots visualizations, and exports the serialized model files to `/models`:
```bash
jupyter notebook credit_scoring_model.ipynb
```
*(Alternatively, you can run all cells using VS Code's interactive notebook window).*

### 3. Run Predictions via the CLI
Use the interactive terminal script to test different borrower profiles:
```bash
python predict.py
```

Upon launching, you can select one of three preset profiles:
* **Option 1: Prime Borrower (Low Risk)**: Low debt, no defaults, high income. (Approved)
* **Option 2: Subprime Borrower (High Risk)**: High DTI ratio, previous default, multiple late payments. (Rejected)
* **Option 3: Young Professional (Medium Risk)**: Fair income, moderate DTI ratio, 1 late payment. (Approved or Rejected depending on model configuration)
* **Option 4: Custom**: Interactively enter variables to test custom profiles.

---

## 📈 Model Performance Outcomes

When evaluated against a 20% hold-out test set, the trained models show typical outcomes:

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Logistic Regression** | ~89.5% | ~81.3% | ~76.2% | ~78.7% | ~0.942 |
| **Decision Tree** | ~92.4% | ~85.2% | ~83.1% | ~84.1% | ~0.938 |
| **Random Forest** | **~94.1%** | **~88.9%** | **~86.5%** | **~87.7%** | **~0.975** |

### Key Risk Indicators
Analysis shows the most predictive features in scoring credit default are:
1. **Debt-to-Income (DTI) Ratio** (Higher DTI strongly drives default probabilities)
2. **Delinquency History** (Number of late payments)
3. **Prior Default History** (Previous defaults indicate high risk recurrence)
4. **Income** (Higher income serves as a strong negative risk coefficient)
