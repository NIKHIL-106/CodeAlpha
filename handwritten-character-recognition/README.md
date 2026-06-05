# Handwritten Character Recognition - CodeAlpha Internship Submission

This project implements a complete Handwritten Character Recognition system that classifies alphanumeric images into 20 classes: **Digits '0'-'9' and Letters 'A'-'J'** (simulating MNIST and EMNIST datasets).

The workflow uses Python's Pillow library for character drawing/image augmentation and a PyTorch Convolutional Neural Network (2D CNN) for image classification.

---

## 📁 Project Structure

```
handwritten-character-recognition/
├── requirements.txt                        # Project dependencies
├── handwritten_character_recognition.ipynb # Step-by-step EDA, training, and evaluation
├── train.py                                # Standalone training script
├── predict.py                              # CLI predictor script featuring ASCII character map rendering
├── README.md                               # Project documentation
├── models/                                 # Serialized CNN weights (after running notebook)
│   └── mnist_cnn_model.pth                 # PyTorch model weights
└── data/
    └── characters/                         # Folder containing 1,000 generated PNG character images
```

---

## 🛠️ Image Processing & Deep Learning Workflow

1. **Synthetic Handwriting Generation**:
   Public handwriting datasets like EMNIST are very large (several hundred MBs). To make this project offline-capable and lightweight, we programmatically draw character symbols ('0'-'9' and 'A'-'J') into 28x28 grayscale PNG images using Python's Pillow library and local system fonts (`arial.ttf`).
   To simulate natural handwriting variations, we introduce:
   - Random rotations (-15 to 15 degrees)
   - Random translation offsets (-3 to 3 pixels in x and y)
   - Gaussian noise added to pixel intensities
   We generate 50 samples per class, creating a dataset of 1,000 image files.

2. **Preprocessing**:
   PNG files are loaded, mapped to numpy arrays, and scaled to a `0.0..1.0` range.

3. **PyTorch 2D CNN Model**:
   We define a Convolutional Neural Network containing:
   - Alternating Conv2D, BatchNorm2d, and ReLU activations to learn stroke and edge features.
   - MaxPool2D layers to downsample feature maps.
   - Dropout layers to prevent overfitting.
   - Fully Connected linear layers to map output features to the 20 character classes.

4. **ASCII Character Renderer**:
   An interactive terminal script (`predict.py`) loads the PyTorch model, lets users choose a target class and sample index, and prints a **28x28 character pixel-map** directly in the console using different ASCII character weights (like `@`, `#`, `*`, `.`, and spaces) to visually show the drawing, before running model inference to display classification confidence bars.

---

## 🚀 How to Run the Project

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```
*(Note: Ensure you have PyTorch installed).*

### 2. Run the Notebook
The notebook generates the image database, trains the CNN, plots confusion matrices/loss curves, and exports the serialized model:
```bash
jupyter notebook handwritten_character_recognition.ipynb
```
*(Alternatively, you can run all cells using VS Code's interactive notebook window).*

### 3. Run Predictions via the CLI
Use the interactive terminal script to test different character profiles:
```bash
python predict.py
```

Upon launching, select a character class (1-20) and a sample index (0-49). The script will print the ASCII drawing representation and prediction candidates:

```
---------------------------------------------------------
      ASCII CHARACTER PIXEL MAP (28 x 28)
---------------------------------------------------------
 |                                                        |
 |                                                        |
 |                          ..####..                      |
 |                        ##@@@@@@@@##                    |
 |                      ##@@@@####@@@@##                  |
 |                      @@@@##      @@@@                  |
 |                      @@@@        @@@@                  |
 |                      @@@@        @@@@                  |
 |                      @@@@##      @@@@                  |
 |                      ##@@@@####@@@@##                  |
 |                        ##@@@@@@@@##                    |
 |                          ..####..                      |
 |                                                        |
 |                                                        |
---------------------------------------------------------

=======================================================
                   CLASSIFICATION RESULT                 
=======================================================
 >>> Class '0': [####################] 99.94%
  -  Class 'C': [--------------------] 0.04%
  -  Class 'O': [--------------------] 0.01%
-------------------------------------------------------
 >>> DETECTED CHARACTER: [  0  ]
=======================================================
```
