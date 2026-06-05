import json
import os

notebook_content = {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Task 1: Credit Scoring Model\n",
    "**Objective**: Predict an individual's creditworthiness using past financial data.\n",
    "\n",
    "### Workflow Steps:\n",
    "1. **Synthetic Data Generation**: Create a realistic credit risk dataset with features like Income, Age, Debt-to-Income, Delinquency History, Home Ownership, Loan Amount, and Credit History Length.\n",
    "2. **Exploratory Data Analysis (EDA)**: Target distribution analysis and data correlation.\n",
    "3. **Preprocessing & Feature Engineering**: Standard scaling for numeric features and one-hot encoding for categorical features using `ColumnTransformer`.\n",
    "4. **Model Training**: Train and compare **Logistic Regression**, **Decision Tree Classifier**, and **Random Forest Classifier**.\n",
    "5. **Model Evaluation**: Assess model performance using key metrics (Accuracy, Precision, Recall, F1-Score, ROC-AUC) and plot ROC Curves and Confusion Matrices.\n",
    "6. **Feature Importance Analysis**: Visualize which inputs have the greatest impact on credit scoring.\n",
    "7. **Model Export**: Serialize the scaler/preprocessor and the best model (`Random Forest`) for CLI deployment."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "import os\n",
    "import numpy as np\n",
    "import pandas as pd\n",
    "import matplotlib.pyplot as plt\n",
    "import seaborn as sns\n",
    "from sklearn.model_selection import train_test_split\n",
    "from sklearn.preprocessing import StandardScaler, OneHotEncoder\n",
    "from sklearn.compose import ColumnTransformer\n",
    "from sklearn.linear_model import LogisticRegression\n",
    "from sklearn.tree import DecisionTreeClassifier\n",
    "from sklearn.ensemble import RandomForestClassifier\n",
    "from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, confusion_matrix\n",
    "import joblib\n",
    "\n",
    "# Set styling\n",
    "sns.set_theme(style=\"whitegrid\")\n",
    "plt.rcParams['figure.figsize'] = [10, 6]\n",
    "print(\"Libraries imported successfully!\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 1. Data Generation\n",
    "We generate a realistic credit dataset of 5,000 applicants featuring core financial and demographic parameters. The default risk label (`default = 1`) is modeled dynamically as a function of the user's financial profile (e.g., late payments, debt-to-income ratio, historical defaults, low income) combined with random variance."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "def generate_credit_data(n_samples=5000, seed=42):\n",
    "    np.random.seed(seed)\n",
    "    age = np.random.randint(18, 70, size=n_samples)\n",
    "    income = np.random.lognormal(mean=11.0, sigma=0.5, size=n_samples)\n",
    "    income = np.clip(income, 15000, 250000).astype(int)\n",
    "    \n",
    "    emp_length_max = np.clip(age - 18, 0, 40)\n",
    "    emp_length = np.array([np.random.randint(0, max_val + 1) if max_val > 0 else 0 for max_val in emp_length_max])\n",
    "    \n",
    "    home_ownership = np.random.choice(['RENT', 'MORTGAGE', 'OWN'], size=n_samples, p=[0.45, 0.45, 0.10])\n",
    "    loan_intent = np.random.choice(['EDUCATION', 'MEDICAL', 'PERSONAL', 'VENTURE', 'DEBT_CONSOLIDATION', 'HOME_IMPROVEMENT'], size=n_samples)\n",
    "    \n",
    "    loan_amount = (income * np.random.uniform(0.05, 0.40, size=n_samples)).astype(int)\n",
    "    loan_amount = np.clip(loan_amount, 1000, 50000)\n",
    "    \n",
    "    credit_history_length = np.array([np.random.randint(1, np.clip(a - 18, 2, 30)) for a in age])\n",
    "    \n",
    "    debt_ratio = loan_amount / income\n",
    "    delinquency_prob = np.clip(0.05 + 0.5 * debt_ratio + (100000 - income) / 350000, 0.01, 0.9)\n",
    "    delinquency_history = np.array([np.random.binomial(n=10, p=p_val) for p_val in delinquency_prob])\n",
    "    \n",
    "    default_prob = np.clip(0.02 + 0.18 * delinquency_history + 0.35 * (debt_ratio > 0.3), 0.0, 0.95)\n",
    "    historical_default = np.random.binomial(n=1, p=default_prob)\n",
    "    \n",
    "    debt_to_income = np.clip(0.1 + 0.85 * debt_ratio + np.random.normal(0, 0.08, n_samples), 0.05, 0.90)\n",
    "    \n",
    "    # Compute synthetic default risk score log-odds\n",
    "    log_odds = (\n",
    "        - 1.6\n",
    "        + 2.0 * historical_default\n",
    "        + 0.65 * delinquency_history\n",
    "        + 4.0 * debt_to_income\n",
    "        + 1.5 * (loan_amount / income)\n",
    "        - 0.5 * (income / 50000.0)\n",
    "        - 0.1 * emp_length\n",
    "        - 0.06 * credit_history_length\n",
    "        + 0.45 * (home_ownership == 'RENT')\n",
    "        - 0.35 * (home_ownership == 'OWN')\n",
    "        + 0.3 * (loan_intent == 'DEBT_CONSOLIDATION')\n",
    "        + np.random.normal(0, 0.7, size=n_samples)\n",
    "    )\n",
    "    \n",
    "    probabilities = 1 / (1 + np.exp(-log_odds))\n",
    "    default_class = (probabilities > 0.52).astype(int)\n",
    "    \n",
    "    df = pd.DataFrame({\n",
    "        'age': age,\n",
    "        'income': income,\n",
    "        'emp_length': emp_length,\n",
    "        'home_ownership': home_ownership,\n",
    "        'loan_intent': loan_intent,\n",
    "        'loan_amount': loan_amount,\n",
    "        'credit_history_length': credit_history_length,\n",
    "        'historical_default': historical_default,\n",
    "        'delinquency_history': delinquency_history,\n",
    "        'debt_to_income': debt_to_income,\n",
    "        'default': default_class\n",
    "    })\n",
    "    return df\n",
    "\n",
    "df = generate_credit_data()\n",
    "df.head()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 2. Exploratory Data Analysis (EDA)\n",
    "Let's look at the baseline stats and chart the default label ratio and how debt-to-income distribution behaves across default categories."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "print(df.info())\n",
    "print(\"\\nDefault (High Risk) Value Counts:\")\n",
    "print(df['default'].value_counts())\n",
    "print(f\"\\nDefault (High Risk) Percentage: {df['default'].mean()*100:.2f}%\")\n",
    "\n",
    "fig, axes = plt.subplots(1, 2, figsize=(16, 6))\n",
    "\n",
    "# Target distribution plot\n",
    "sns.countplot(x='default', data=df, ax=axes[0], hue='default', palette=\"coolwarm\", legend=False)\n",
    "axes[0].set_title('Distribution of Credit Default (Target)')\n",
    "axes[0].set_xlabel('Default Status')\n",
    "axes[0].set_ylabel('Count')\n",
    "axes[0].set_xticks([0, 1])\n",
    "axes[0].set_xticklabels(['Low Risk (Approved)', 'High Risk (Rejected)'])\n",
    "\n",
    "# Debt-to-Income distribution plot\n",
    "sns.boxplot(x='default', y='debt_to_income', hue='default', data=df, ax=axes[1], palette=\"coolwarm\", legend=False)\n",
    "axes[1].set_title('Debt-to-Income Ratio vs Default Status')\n",
    "axes[1].set_xlabel('Default Status')\n",
    "axes[1].set_ylabel('Debt-to-Income Ratio')\n",
    "axes[1].set_xticks([0, 1])\n",
    "axes[1].set_xticklabels(['Low Risk (Approved)', 'High Risk (Rejected)'])\n",
    "\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 3. Preprocessing & Feature Engineering\n",
    "We split the dataset into train and test sets, then build a `ColumnTransformer` preprocessing pipeline. Numeric variables are scaled using `StandardScaler`, and categorical fields are transformed using `OneHotEncoder`."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "X = df.drop(columns=['default'])\n",
    "y = df['default']\n",
    "\n",
    "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)\n",
    "\n",
    "numeric_features = ['age', 'income', 'emp_length', 'loan_amount', 'credit_history_length', 'historical_default', 'delinquency_history', 'debt_to_income']\n",
    "categorical_features = ['home_ownership', 'loan_intent']\n",
    "\n",
    "preprocessor = ColumnTransformer(\n",
    "    transformers=[\n",
    "        ('num', StandardScaler(), numeric_features),\n",
    "        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features)\n",
    "    ])\n",
    "\n",
    "# Fit on train, transform both\n",
    "X_train_trans = preprocessor.fit_transform(X_train)\n",
    "X_test_trans = preprocessor.transform(X_test)\n",
    "\n",
    "# Extract engineered feature names\n",
    "cat_encoder = preprocessor.named_transformers_['cat']\n",
    "encoded_cat_cols = cat_encoder.get_feature_names_out(categorical_features).tolist()\n",
    "feature_names = numeric_features + encoded_cat_cols\n",
    "\n",
    "print(f\"Original training set shape: {X_train.shape}\")\n",
    "print(f\"Transformed training set shape: {X_train_trans.shape}\")\n",
    "print(f\"Engineered Features: {feature_names}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 4. Model Training\n",
    "We train three different classification models on our transformed features:\n",
    "1. **Logistic Regression** (baseline parametric linear classifier)\n",
    "2. **Decision Tree Classifier** (simple non-linear tree)\n",
    "3. **Random Forest Classifier** (robust ensemble classifier)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "models = {\n",
    "    \"Logistic Regression\": LogisticRegression(max_iter=1000, random_state=42),\n",
    "    \"Decision Tree\": DecisionTreeClassifier(max_depth=6, random_state=42),\n",
    "    \"Random Forest\": RandomForestClassifier(n_estimators=150, max_depth=12, random_state=42)\n",
    "}\n",
    "\n",
    "for name, model in models.items():\n",
    "    model.fit(X_train_trans, y_train)\n",
    "    print(f\"Successfully trained {name}!\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 5. Model Accuracy & Performance Assessment\n",
    "We score the test predictions against the ground truth target labels using five industry metrics:\n",
    "- **Accuracy**: Overall fraction of correct predictions.\n",
    "- **Precision**: Proportion of predicted defaults that were actual defaults (critical for minimizing bad loans).\n",
    "- **Recall**: Proportion of actual defaults correctly identified (critical for mitigating risk).\n",
    "- **F1-Score**: Harmonic mean of Precision and Recall.\n",
    "- **ROC-AUC**: The probability that the model ranks a random default higher than a random non-default."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "metrics_summary = []\n",
    "\n",
    "for name, model in models.items():\n",
    "    y_pred = model.predict(X_test_trans)\n",
    "    y_prob = model.predict_proba(X_test_trans)[:, 1]\n",
    "    \n",
    "    acc = accuracy_score(y_test, y_pred)\n",
    "    prec = precision_score(y_test, y_pred)\n",
    "    rec = recall_score(y_test, y_pred)\n",
    "    f1 = f1_score(y_test, y_pred)\n",
    "    auc = roc_auc_score(y_test, y_prob)\n",
    "    \n",
    "    metrics_summary.append({\n",
    "        \"Model\": name,\n",
    "        \"Accuracy\": acc,\n",
    "        \"Precision\": prec,\n",
    "        \"Recall\": rec,\n",
    "        \"F1-Score\": f1,\n",
    "        \"ROC-AUC\": auc\n",
    "    })\n",
    "    \n",
    "df_metrics = pd.DataFrame(metrics_summary)\n",
    "print(df_metrics.to_string(index=False))"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 6. Plotting ROC Curves and Confusion Matrices\n",
    "Visual indicators of performance."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# 1. ROC Curves plot\n",
    "plt.figure(figsize=(10, 7))\n",
    "for name, model in models.items():\n",
    "    y_prob = model.predict_proba(X_test_trans)[:, 1]\n",
    "    fpr, tpr, _ = roc_curve(y_test, y_prob)\n",
    "    auc = roc_auc_score(y_test, y_prob)\n",
    "    plt.plot(fpr, tpr, label=f\"{name} (AUC = {auc:.4f})\", linewidth=2.5)\n",
    "\n",
    "plt.plot([0, 1], [0, 1], 'k--', label=\"Random Guessing\")\n",
    "plt.xlim([0.0, 1.0])\n",
    "plt.ylim([0.0, 1.05])\n",
    "plt.xlabel(\"False Positive Rate (1 - Specificity)\", fontsize=12)\n",
    "plt.ylabel(\"True Positive Rate (Sensitivity)\", fontsize=12)\n",
    "plt.title(\"ROC Curves Comparison\", fontsize=15, fontweight='bold')\n",
    "plt.legend(loc=\"lower right\", fontsize=11)\n",
    "plt.show()\n",
    "\n",
    "# 2. Confusion Matrices\n",
    "fig, axes = plt.subplots(1, 3, figsize=(18, 5))\n",
    "for i, (name, model) in enumerate(models.items()):\n",
    "    y_pred = model.predict(X_test_trans)\n",
    "    cm = confusion_matrix(y_test, y_pred)\n",
    "    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i], cbar=False, annot_kws={\"size\": 13})\n",
    "    axes[i].set_title(f\"{name} Confusion Matrix\", fontsize=13, fontweight='bold')\n",
    "    axes[i].set_xlabel(\"Predicted Label\", fontsize=11)\n",
    "    axes[i].set_ylabel(\"True Label\", fontsize=11)\n",
    "    axes[i].set_xticklabels(['Low Risk (Approved)', 'High Risk (Rejected)'])\n",
    "    axes[i].set_yticklabels(['Low Risk (Approved)', 'High Risk (Rejected)'])\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 7. Feature Importance Analysis\n",
    "Let's look at what features the **Random Forest** model ranks as most important when scoring credit applications. In credit risk, features like Debt-to-Income, Delinquency History, and Income are typically heavily weighted."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "rf_model = models[\"Random Forest\"]\n",
    "importances = rf_model.feature_importances_\n",
    "indices = np.argsort(importances)\n",
    "\n",
    "plt.figure(figsize=(12, 8))\n",
    "colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(feature_names)))\n",
    "plt.barh(range(len(indices)), importances[indices], color=colors, align='center')\n",
    "plt.yticks(range(len(indices)), [feature_names[i] for i in indices])\n",
    "plt.xlabel('Relative Importance Score', fontsize=12)\n",
    "plt.title('Random Forest Feature Importance Analysis', fontsize=15, fontweight='bold')\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 8. Exporting the Pipeline and Model\n",
    "Finally, we serialize and export our preprocessing pipeline (scaler + encoder) and the trained Random Forest model (our best-performing model) so they can be loaded by the CLI script."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "models_dir = os.path.join(os.getcwd(), \"models\")\n",
    "data_dir = os.path.join(os.getcwd(), \"data\")\n",
    "os.makedirs(models_dir, exist_ok=True)\n",
    "os.makedirs(data_dir, exist_ok=True)\n",
    "\n",
    "# Export preprocessor and model\n",
    "joblib.dump(preprocessor, os.path.join(models_dir, \"scaler.joblib\"))\n",
    "joblib.dump(models[\"Random Forest\"], os.path.join(models_dir, \"random_forest.joblib\"))\n",
    "\n",
    "# Export the generated dataset to data directory\n",
    "df.to_csv(os.path.join(data_dir, \"credit_dataset.csv\"), index=False)\n",
    "print(\"Model objects and raw dataset saved successfully!\")\n",
    "print(f\"Models directory: {models_dir}\")\n",
    "print(f\"Data directory: {data_dir}\")"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "name": "python"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 2
}

# Write builder
output_file = os.path.join("d:\\summer\\internships\\CodeAlpha\\credit-scoring-model", "credit_scoring_model.ipynb")
with open(output_file, 'w', encoding='utf-8') as f:
    json.dump(notebook_content, f, indent=1)

print(f"Jupyter Notebook file successfully built at {output_file}")
