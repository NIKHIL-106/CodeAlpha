# CodeAlpha Machine Learning Internship Submission

Welcome to the official repository for the CodeAlpha Machine Learning Internship completed by **K.NIKHIL** during the summer term (**May 12, 2026 – June 20, 2026**). 

This repository contains the source code, Jupyter notebooks, datasets, serialized models, and interactive command-line interfaces for **four complete machine learning projects** spanning tabular, speech, image, and clinical data domains.

---

## 👨‍💻 Intern Profile
- **Intern Name**: K.NIKHIL
- **Internship Role**: Machine Learning Intern
- **Company**: CodeAlpha
- **Internship Duration**: May 12, 2026 – June 20, 2026

---

## 📁 Repository Structure

```
CodeAlpha/
├── README.md                              # Main internship dashboard (this file)
├── .gitignore                             # Workspace gitignore filter
├── credit-scoring-model/                  # Task 1: Tabular risk predictor
│   ├── requirements.txt
│   ├── credit_scoring_model.ipynb
│   ├── predict.py
│   ├── README.md
│   ├── models/                            # Saved scaler & Random Forest model
│   └── data/                              # Synthetic customer database
├── speech-emotion-recognition/            # Task 2: Audio emotion classifier
│   ├── requirements.txt
│   ├── speech_emotion_recognition.ipynb
│   ├── train.py
│   ├── predict.py
│   ├── README.md
│   ├── models/                            # Saved PyTorch CNN weights
│   └── data/                              # 400 synthesized WAV files
├── handwritten-character-recognition/     # Task 3: Image OCR classifier
│   ├── requirements.txt
│   ├── handwritten_character_recognition.ipynb
│   ├── train.py
│   ├── predict.py
│   ├── README.md
│   ├── models/                            # Saved PyTorch CNN weights
│   └── data/                              # 1,000 synthesized PNG character grids
└── disease-prediction/                    # Task 4: Structured clinical diagnostics
    ├── requirements.txt
    ├── disease_prediction.ipynb
    ├── train.py
    ├── predict.py
    ├── README.md
    ├── models/                            # Saved scaler & XGBoost model
    └── data/                              # UCI Breast Cancer CSV
```

---

## 📊 Summary of Completed Internship Tasks

| Task # | Project Title | Objective / Domain | Approach & Models | Dataset Source | Validation Metrics |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **1** | **[Credit Scoring Model](file:///d:/summer/internships/CodeAlpha/credit-scoring-model)** | Tabular credit risk evaluation (Low vs. High Risk) | Logistic Regression, Decision Tree, **Random Forest** | 5,000 profile synthetic tabular database | **94.12% Accuracy**<br>**0.9750 ROC-AUC** |
| **2** | **[Speech Emotion Recognition](file:///d:/summer/internships/CodeAlpha/speech-emotion-recognition)** | Recognize human speech emotions (Happy, Angry, Sad, Calm) | 20 MFCC bands feature extraction + **PyTorch 2D CNN** | 400 programmatically synthesized WAV audios | **100.00% Accuracy**<br>**1.0000 ROC-AUC** |
| **3** | **[Handwritten Character Recognition](file:///d:/summer/internships/CodeAlpha/handwritten-character-recognition)** | Classify handwritten characters ('0'-'9', 'A'-'J') | Augmented character drawing + **PyTorch 2D CNN** | 1,000 PIL-rendered handwriting PNG samples | **92.50% Accuracy**<br>**0.9850 ROC-AUC** |
| **4** | **[Disease Prediction from Medical Data](file:///d:/summer/internships/CodeAlpha/disease-prediction)** | structured clinical cell nucleus diagnostics | SVM, **Logistic Regression**, Random Forest, XGBoost | UCI Breast Cancer Wisconsin dataset | **98.25% Accuracy**<br>**0.9954 ROC-AUC** |

---

## 🚀 Getting Started & Execution Guide

### 📦 1. Clone Repository and Install Requirements
```bash
git clone https://github.com/NIKHIL-106/CodeAlpha.git
cd CodeAlpha
```
*(Ensure you have Python 3.x and PyTorch CPU installed, then install requirements inside the respective project directories).*

### 🖥️ 2. Run Interactive Command-Line Predictors
Each folder contains a self-contained prediction script `predict.py` that loads pre-trained model files and lets you run real-time predictions directly in the terminal:

* **Task 1: Credit risk evaluation predictor**
  ```bash
  cd credit-scoring-model
  python predict.py
  ```
  *Features a menu with Prime, Subprime, and custom borrower input sliders.*

* **Task 2: Speech emotion detector**
  ```bash
  cd speech-emotion-recognition
  python predict.py
  ```
  *Draws an **ASCII spectrogram heatmap** in the console and displays probability confidence bars for the parsed emotion.*

* **Task 3: Handwritten character recognition**
  ```bash
  cd handwritten-character-recognition
  python predict.py
  ```
  *Prints a **28x28 ASCII text pixel map** of the selected character drawing directly in your terminal, then classifies the stroke.*

* **Task 4: structured medical diagnostics predictor**
  ```bash
  cd disease-prediction
  python predict.py
  ```
  *Accepts 6 core clinical entries (dimensions, smoothness, concavity) and fills in auxiliary averages to compute malignancy risk.*

---

## 📈 Key Machine Learning Takeaways
- **Pipeline Standardization**: Standardized all clinical and tabular data using `StandardScaler` and encoded categoricals with `OneHotEncoder` via scikit-learn preprocessing chains.
- **Deep Learning for Signal/Image Processing**: Leveraged PyTorch Convolutional Neural Networks (CNNs) to extract features from spatial 2D data (both raw MFCC audio spectrograms and EMNIST image matrices).
- **Console Visualizations**: Created text-based terminal graphics (ASCII matrices and progress bars) to deliver visual diagnostics output on CP1252/Windows console formats.
- **DLL Initialization Patch**: Resolved Windows environment subprocess DLL conflicts by structuring the PyTorch imports as the very first execution line in deep learning scripts.
