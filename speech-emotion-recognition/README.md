# Speech Emotion Recognition - CodeAlpha Internship Submission

This project implements a complete Speech Emotion Recognition (SER) system that classifies speech audio into 4 human emotions: **Happy, Angry, Sad, and Calm**.

The workflow uses Mel-Frequency Cepstral Coefficients (MFCCs) for speech feature extraction and a PyTorch Convolutional Neural Network (2D CNN) for emotion classification.

---

## 📁 Project Structure

```
speech-emotion-recognition/
├── requirements.txt                  # Project dependencies
├── speech_emotion_recognition.ipynb  # Step-by-step synthetic generation, feature mapping, training, and plots
├── predict.py                        # CLI tool to run predictions on samples
├── README.md                         # Documentation
├── models/                           # Serialized CNN weights (after running notebook)
│   └── cnn_emotion_model.pth         # PyTorch model weights
└── data/
    └── raw_audio/                    # Folder containing 400 programmatically generated WAV files
```

---

## 🛠️ Speech Signal Processing & Deep Learning Workflow

1. **Synthetic Audio Modeling**: 
   Public datasets like RAVDESS can be very large (hundreds of megabytes) and slow to download. To make this project self-contained and lightweight, we programmatically synthesize audio waveforms for 4 emotions:
   - **Happy**: High base pitch (250Hz) with 6Hz vibrato frequency modulation and a pulsing amplitude envelope.
   - **Angry**: High base pitch (320Hz) with 30Hz jitter frequency fluctuations and a high noise component.
   - **Sad**: Low base pitch (120Hz) with a decaying, soft amplitude envelope.
   - **Calm**: Stable moderate-low pitch (160Hz) with a flat, steady amplitude.
   
   The generated waves are exported as 16kHz `.wav` audio files (400 samples total).

2. **MFCC Feature Extraction**:
   Using `librosa`, we load the `.wav` files and extract 20 Mel-Frequency Cepstral Coefficients (MFCCs) over time. Each spectrogram is padded/truncated to a uniform shape of `(20, 80)` (representing 20 mel-frequency bands across 80 time frames) to prepare them for the 2D CNN.

3. **PyTorch 2D CNN Model**:
   We define a Convolutional Neural Network containing:
   - Alternating Conv2D, BatchNorm2d, and ReLU activations to learn localized patterns from the spectrogram.
   - MaxPool2D layers to downsample feature maps.
   - Dropout layers to prevent overfitting.
   - Fully Connected linear layers to map output features to the 4 emotion classes.

4. **Interactive Prediction CLI**:
   A command-line script (`predict.py`) loads the PyTorch model, lets users choose one of the sample WAV files, extracts MFCCs, draws a visual **ASCII Spectrogram** representation in the console, and runs model inference to display probability confidence bars.

---

## 🚀 How to Run the Project

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```
*(Note: Ensure you have PyTorch installed).*

### 2. Run the Notebook
The notebook generates the audio database, extracts MFCCs, trains the CNN, plots confusion matrices/loss curves, and exports the serialized model:
```bash
jupyter notebook speech_emotion_recognition.ipynb
```
*(Alternatively, you can run all cells using VS Code's interactive notebook window).*

### 3. Run Predictions via the CLI
Use the interactive terminal script to test different audio profiles:
```bash
python predict.py
```

Upon launching, the script lists several representative generated WAV files of each emotion (e.g. `happy_000.wav`, `angry_000.wav`, `sad_000.wav`, `calm_000.wav`) and lets you select one. It will extract MFCCs, output an ASCII heatmap spectrogram, and print the classification results:

```
=======================================================
                   CLASSIFICATION RESULT                 
=======================================================
  Happy : [░░░░░░░░░░░░░░░░░░░░] 0.05%
  Angry : [████████████████████] 99.88%
  Sad   : [░░░░░░░░░░░░░░░░░░░░] 0.01%
  Calm  : [░░░░░░░░░░░░░░░░░░░░] 0.06%
-------------------------------------------------------
 >>> DETECTED EMOTION: [ ANGRY ]
 Description: High energy, high intensity, rapid frequency shifts.
=======================================================
```
