import json
import os

notebook_content = {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Task 4: Disease Prediction from Medical Data\n",
    "**Objective**: Predict the possibility of disease (malignancy) based on cell nucleus measurements patient data.\n",
    "\n",
    "### Workflow Steps:\n",
    "1. **Dataset Loading**: Load the Wisconsin Breast Cancer structured dataset built into `scikit-learn` (UCI ML Repository).\n",
    "2. **Exploratory Data Analysis (EDA)**: Target distribution analysis and correlation heatmaps of core features.\n",
    "3. **Preprocessing**: Normalizing the 30 numerical cell parameters using `StandardScaler`.\n",
    "4. **Model Training**: Train and compare **Support Vector Machine (SVM)**, **Logistic Regression**, **Random Forest Classifier**, and **XGBoost Classifier**.\n",
    "5. **Evaluation**: Compare Accuracy, Precision, Recall, F1-Score, and ROC-AUC metrics. Plot Confusion Matrices and comparative ROC curves.\n",
    "6. **Feature Importance**: Visualize feature importance scores using XGBoost.\n",
    "7. **Model Serialization**: Save the StandardScaler and the best performing model (`XGBoost`) for CLI deployment."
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
    "from sklearn.datasets import load_breast_cancer\n",
    "from sklearn.model_selection import train_test_split\n",
    "from sklearn.preprocessing import StandardScaler\n",
    "from sklearn.svm import SVC\n",
    "from sklearn.linear_model import LogisticRegression\n",
    "from sklearn.ensemble import RandomForestClassifier\n",
    "from xgboost import XGBClassifier\n",
    "from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, confusion_matrix\n",
    "import joblib\n",
    "\n",
    "sns.set_theme(style=\"whitegrid\")\n",
    "plt.rcParams['figure.figsize'] = [10, 6]\n",
    "print(\"Libraries loaded successfully!\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 1. Load Dataset\n",
    "We load the Wisconsin Breast Cancer dataset from `scikit-learn` and export it to the `data/` folder as a CSV file."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "data = load_breast_cancer()\n",
    "df = pd.DataFrame(data.data, columns=data.feature_names)\n",
    "df['target'] = data.target  # 0 = Malignant, 1 = Benign\n",
    "\n",
    "data_dir = os.path.join(os.getcwd(), \"data\")\n",
    "os.makedirs(data_dir, exist_ok=True)\n",
    "df.to_csv(os.path.join(data_dir, \"uci_breast_cancer.csv\"), index=False)\n",
    "\n",
    "print(f\"Dataset saved to: {os.path.join(data_dir, 'uci_breast_cancer.csv')}\")\n",
    "print(f\"Shape: {df.shape}\")\n",
    "print(\"\\nTarget Distribution:\")\n",
    "print(\"  Malignant (High Risk):\", (df['target'] == 0).sum())\n",
    "print(\"  Benign (Low Risk):   \", (df['target'] == 1).sum())\n",
    "df.head()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 2. Exploratory Data Analysis & Feature Scaling\n",
    "We check the correlation of core cell features (radius, texture, concavity, etc.) and perform scaling preprocessing."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "core_features = ['mean radius', 'mean texture', 'mean perimeter', 'mean area', 'mean smoothness', 'mean compactness', 'mean concavity', 'mean concave points']\n",
    "plt.figure(figsize=(10, 8))\n",
    "sns.heatmap(df[core_features].corr(), annot=True, cmap='coolwarm', fmt=\".2f\")\n",
    "plt.title('Correlation Heatmap of Core Nucleus Features')\n",
    "plt.show()\n",
    "\n",
    "X = df.drop(columns=['target'])\n",
    "y = df['target']\n",
    "\n",
    "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)\n",
    "\n",
    "scaler = StandardScaler()\n",
    "X_train_scaled = scaler.fit_transform(X_train)\n",
    "X_test_scaled = scaler.transform(X_test)\n",
    "\n",
    "print(\"Train features shape:\", X_train_scaled.shape)\n",
    "print(\"Test features shape:\", X_test_scaled.shape)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 3. Model Training\n",
    "We train the four classification models: SVM, Logistic Regression, Random Forest, and XGBoost."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "models = {\n",
    "    \"SVM (Support Vector Machine)\": SVC(kernel='rbf', probability=True, random_state=42),\n",
    "    \"Logistic Regression\": LogisticRegression(max_iter=1000, random_state=42),\n",
    "    \"Random Forest\": RandomForestClassifier(n_estimators=100, random_state=42),\n",
    "    \"XGBoost\": XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1, random_state=42, eval_metric='logloss')\n",
    "}\n",
    "\n",
    "for name, model in models.items():\n",
    "    model.fit(X_train_scaled, y_train)\n",
    "    print(f\"Trained {name} successfully!\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 4. Model Evaluation & Comparison\n",
    "We score the test predictions against the ground truth labels."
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
    "    y_pred = model.predict(X_test_scaled)\n",
    "    y_prob = model.predict_proba(X_test_scaled)[:, 1]\n",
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
    "## 5. Plotting ROC Curves and Confusion Matrices\n",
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
    "    y_prob = model.predict_proba(X_test_scaled)[:, 1]\n",
    "    fpr, tpr, _ = roc_curve(y_test, y_prob)\n",
    "    auc = roc_auc_score(y_test, y_prob)\n",
    "    plt.plot(fpr, tpr, label=f\"{name} (AUC = {auc:.4f})\", linewidth=2.5)\n",
    "\n",
    "plt.plot([0, 1], [0, 1], 'k--', label=\"Random Guessing\")\n",
    "plt.xlabel(\"False Positive Rate\", fontsize=12)\n",
    "plt.ylabel(\"True Positive Rate\", fontsize=12)\n",
    "plt.title(\"ROC Curves Comparison (UCI Breast Cancer)\", fontsize=15, fontweight='bold')\n",
    "plt.legend(loc=\"lower right\", fontsize=11)\n",
    "plt.show()\n",
    "\n",
    "# 2. Confusion Matrices\n",
    "fig, axes = plt.subplots(2, 2, figsize=(14, 11))\n",
    "axes = axes.ravel()\n",
    "for i, (name, model) in enumerate(models.items()):\n",
    "    y_pred = model.predict(X_test_scaled)\n",
    "    cm = confusion_matrix(y_test, y_pred)\n",
    "    sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges', ax=axes[i], cbar=False, annot_kws={\"size\": 13})\n",
    "    axes[i].set_title(f\"{name} Confusion Matrix\", fontsize=13, fontweight='bold')\n",
    "    axes[i].set_xlabel(\"Predicted Label\")\n",
    "    axes[i].set_ylabel(\"True Label\")\n",
    "    axes[i].set_xticklabels(['Malignant', 'Benign'])\n",
    "    axes[i].set_yticklabels(['Malignant', 'Benign'])\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 6. Feature Importance (XGBoost)\n",
    "Let's look at which parameters XGBoost weighs most heavily when classifying tumors."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "xgb_model = models[\"XGBoost\"]\n",
    "importances = xgb_model.feature_importances_\n",
    "indices = np.argsort(importances)[::-1][:15]\n",
    "\n",
    "plt.figure(figsize=(12, 8))\n",
    "sns.barplot(x=importances[indices], y=np.array(data.feature_names)[indices], palette=\"magma\")\n",
    "plt.title(\"XGBoost - Top 15 Feature Importances\", fontsize=15, fontweight='bold')\n",
    "plt.xlabel('Relative Importance Score', fontsize=12)\n",
    "plt.ylabel('Cell Features', fontsize=12)\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 7. Serializing the Scaler and XGBoost Model"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "models_dir = os.path.join(os.getcwd(), \"models\")\n",
    "os.makedirs(models_dir, exist_ok=True)\n",
    "\n",
    "joblib.dump(scaler, os.path.join(models_dir, \"scaler.joblib\"))\n",
    "joblib.dump(xgb_model, os.path.join(models_dir, \"disease_model.joblib\"))\n",
    "\n",
    "print(\"Model artifacts saved successfully!\")\n",
    "print(f\"Scaler saved to: {os.path.join(models_dir, 'scaler.joblib')}\")\n",
    "print(f\"Model saved to: {os.path.join(models_dir, 'disease_model.joblib')}\")"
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

output_file = os.path.join("d:\\summer\\internships\\CodeAlpha\\disease-prediction", "disease_prediction.ipynb")
with open(output_file, 'w', encoding='utf-8') as f:
    json.dump(notebook_content, f, indent=1)

print(f"Jupyter Notebook file successfully built at {output_file}")
